"""Optional vLLM generation engine: an isolated install, the local OpenAI-compatible server and a client with the
interface of runtime.Qwen.

Runs only inside Google Colab. The server loads the same pinned weights as the Transformers engine. It lives in its own
Python environment because vLLM pins its own PyTorch, and the notebook keeps the packages pinned in runtime.PINS.
The claim gate, the retrieval and the prompts do not change with the engine; only the speed and the numerics of
decoding do, so the engine is part of the model identity of every run.
"""
from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.parse
import urllib.request

from colab.runtime import runtime
from colab.runtime.runtime import (GENERATOR, GIB, INPUT_BUDGET, REASONING, Qwen, ResourceWatch, check_resources, hidden_tokens,
                     require_colab, split_reasoning)

# 0.21.0 is the last release before vLLM moved to CUDA 13 wheels (0.22 pulls nvidia-cutlass-dsl[cu13]); its torch pin,
# 2.11.0, is the one of the Colab image, so the driver that runs the notebook runs the server.
VLLM = {'vllm': '0.21.0'}
ENV_DIR = Path('/content/vllm-env')
SERVED_NAME = 'dacntt-generator'
# Prompts up to INPUT_BUDGET tokens plus the largest output budget.
MAX_MODEL_LEN = 24576
MEMORY_FRACTION = 0.80
MAX_SEQUENCES = 8
# Questions a benchmark answers at once on this engine (ResearchSession.workers); below MAX_SEQUENCES so the
# translations and checks of one question can run beside the answers of the others.
WORKERS = 6
ENGINES = ('auto', 'vllm', 'transformers')
# The checkpoint ships one MTP head (15 mtp.* tensors); the recipe of vLLM drafts three tokens per step with it.
MTP = {'method': 'mtp', 'num_speculative_tokens': 3}
TEXT_ONLY = {'image': 0, 'video': 0}
# Server start-up options, most capable first. A server that cannot start with one option set is stopped and the next
# is tried, so an unsupported flag or head costs minutes, not the session.
ATTEMPTS = (('mtp', {'speculative': MTP, 'text_only': True}),
            ('text_only', {'speculative': None, 'text_only': True}),
            ('plain', {'speculative': None, 'text_only': False}))
SERVER_ENV = {'HF_HUB_OFFLINE': '1', 'VLLM_USE_FLASHINFER_SAMPLER': '0', 'VLLM_NO_USAGE_STATS': '1',
              'DO_NOT_TRACK': '1', 'TOKENIZERS_PARALLELISM': 'false'}
# Small processor files vLLM reads for a multimodal checkpoint even when no image is sent.
EXTRA_FILES = ('preprocessor_config.json', 'video_preprocessor_config.json')
START_TIMEOUT = 1800


def environment_commands(
    env_dir: str | Path = ENV_DIR,
    version: str = VLLM['vllm'],
    python: str = sys.executable,
) -> list[list[str]]:
    """Install steps: uv, an environment without ensurepip, then vLLM with the PyTorch build the driver supports."""
    target = Path(env_dir) / 'bin/python'
    return [[python, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', 'uv'],
            [python, '-m', 'uv', 'venv', str(env_dir), '--python', python],
            [python, '-m', 'uv', 'pip', 'install', '-q', '--python', str(target), f'vllm=={version}',
             '--torch-backend=auto']]


def installed_version(env_dir: str | Path = ENV_DIR, run: Callable[..., Any] = subprocess.run) -> str | None:
    python = Path(env_dir) / 'bin/python'
    if not python.is_file():
        return None
    found = run([str(python), '-c', 'import importlib.metadata as m; print(m.version("vllm"))'],
                capture_output=True, text=True)
    return found.stdout.strip() if found.returncode == 0 else None


def install_environment(
    env_dir: str | Path = ENV_DIR,
    version: str = VLLM['vllm'],
    run: Callable[..., Any] = subprocess.run,
) -> str:
    """Create the isolated environment once; a later session on the same machine reuses it."""
    if installed_version(env_dir, run) == version:
        return version
    shutil.rmtree(env_dir, ignore_errors=True)
    for command in environment_commands(env_dir, version):
        done = run(command, capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"vLLM install step failed ({' '.join(command[2:5])}):\n"
                               + (done.stderr or done.stdout or '')[-2000:])
    found = installed_version(env_dir, run)
    if found != version:
        raise RuntimeError(f'vLLM {version} was requested but the environment reports {found}')
    return found


def parse_version(text: str | None) -> tuple[int, int] | None:
    """(major, minor) of 'CUDA Version: 12.8' or '12.8'; None when the text holds no version."""
    found = re.search(r'(\d+)\.(\d+)', text or '')
    return (int(found.group(1)), int(found.group(2))) if found else None


def cuda_compatible(driver: tuple[int, int] | None, torch_cuda: tuple[int, int] | None) -> bool:
    """A CUDA 12 build runs on any driver of CUDA 12 or newer; a build of a newer major version needs a newer driver."""
    return driver is not None and torch_cuda is not None and driver[0] >= torch_cuda[0]


def check_driver(env_dir: str | Path = ENV_DIR, run: Callable[..., Any] = subprocess.run) -> dict[str, str]:
    """Stop before loading 55 GB when the server's PyTorch needs a newer CUDA than the driver offers."""
    smi = run(['nvidia-smi'], capture_output=True, text=True)
    match = re.search(r'CUDA Version:\s*([\d.]+)', smi.stdout or '')
    driver = parse_version(match.group(1)) if match else None
    built = run([str(Path(env_dir) / 'bin/python'), '-c', 'import torch; print(torch.version.cuda)'],
                capture_output=True, text=True)
    torch_cuda = parse_version(built.stdout)
    if not cuda_compatible(driver, torch_cuda):
        have = '%d.%d' % driver if driver else 'unknown'
        raise RuntimeError(f'The vLLM environment uses CUDA {built.stdout.strip() or "unknown"} but the driver offers '
                           f'{have}. Use the Transformers engine on this runtime.')
    return {'driver_cuda': '%d.%d' % driver, 'torch_cuda': '%d.%d' % torch_cuda}


def server_command(
    model_dir: str | Path,
    port: int,
    speculative: dict[str, Any] | None = None,
    text_only: bool = True,
    env_dir: str | Path = ENV_DIR,
    memory_fraction: float = MEMORY_FRACTION,
    dtype: str = 'bfloat16',
    max_model_len: int = MAX_MODEL_LEN,
    max_sequences: int = MAX_SEQUENCES,
    limits: dict[str, int] | None = TEXT_ONLY,
) -> list[str]:
    """The serve command; the defaults are the generator's, a judge (colab/scoring/judges.py) passes its own."""
    command = [str(Path(env_dir) / 'bin/vllm'), 'serve', str(model_dir), '--served-model-name', SERVED_NAME,
               '--dtype', dtype, '--max-model-len', str(max_model_len), '--gpu-memory-utilization',
               str(memory_fraction), '--max-num-seqs', str(max_sequences), '--seed', '0', '--host', '127.0.0.1',
               '--port', str(port)]
    if text_only and limits:
        command += ['--limit-mm-per-prompt', json.dumps(limits)]
    if speculative:
        command += ['--speculative-config', json.dumps(speculative)]
    return command


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


def server_ready(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(base_url + '/v1/models', timeout=3) as reply:
            return reply.status == 200
    except (OSError, urllib.error.URLError, ValueError):
        return False


class VllmServer:
    """One vLLM process, started with the first option set that comes up."""

    def __init__(
        self,
        model_dir: str | Path,
        log_path: str | Path,
        env_dir: str | Path = ENV_DIR,
        popen: Callable[..., Any] = subprocess.Popen,
        ready: Callable[[str], bool] = server_ready,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model_dir, self.log_path, self.env_dir = Path(model_dir), Path(log_path), Path(env_dir)
        self.popen, self.ready, self.clock, self.sleep = popen, ready, clock, sleep
        self.process: Any = None
        self.attempt: str | None = None
        self.base_url: str | None = None
        self.failures: list[dict[str, str]] = []

    def start(
        self,
        attempts: Sequence[tuple[str, dict[str, Any]]] = ATTEMPTS,
        timeout: float = START_TIMEOUT,
    ) -> str:
        """Name of the option set that came up; raises with the end of the log when none did."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        for name, options in attempts:
            port = free_port()
            base_url = f'http://127.0.0.1:{port}'
            command = server_command(self.model_dir, port, env_dir=self.env_dir, **options)
            env = {k: v for k, v in os.environ.items() if k != 'PYTORCH_CUDA_ALLOC_CONF'}
            env.update(SERVER_ENV)
            with self.log_path.open('ab') as log:
                log.write(f'\n== attempt {name}: {" ".join(command)}\n'.encode())
                log.flush()
                process = self.popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            outcome = self._wait(process, base_url, timeout)
            if outcome == 'ready':
                self.process, self.attempt, self.base_url = process, name, base_url
                atexit.register(self.stop)
                return name
            self.failures.append({'attempt': name, 'outcome': outcome})
            self._end(process)
        raise RuntimeError('The vLLM server did not start with any option set: '
                           + ', '.join(f"{f['attempt']} ({f['outcome']})" for f in self.failures)
                           + '\n' + self.tail())

    def _wait(self, process: Any, base_url: str, timeout: float) -> str:
        begin = self.clock()
        while self.clock() - begin < timeout:
            if process.poll() is not None:
                return 'exited'
            if self.ready(base_url):
                return 'ready'
            self.sleep(5)
        return 'timeout'

    def _end(self, process: Any, grace: float = 30) -> None:
        for sig in (signal.SIGTERM, getattr(signal, 'SIGKILL', signal.SIGTERM)):
            try:
                os.killpg(os.getpgid(process.pid), sig)
            except (ProcessLookupError, PermissionError, AttributeError, TypeError, OSError):
                if sig == signal.SIGTERM:
                    process.terminate()
                else:
                    process.kill()
            try:
                process.wait(grace)
                return
            except (subprocess.TimeoutExpired, AttributeError, TypeError):
                continue

    def stop(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self._end(self.process)
        self.process = None

    def tail(self, lines: int = 40) -> str:
        try:
            return '\n'.join(self.log_path.read_text(encoding='utf-8', errors='replace').splitlines()[-lines:])
        except OSError:
            return ''


def parse_response(data: bytes) -> dict[str, Any]:
    """Status and body of one HTTP/1.1 response read until the connection closed."""
    head, _, body = data.partition(b'\r\n\r\n')
    lines = head.decode('latin-1').split('\r\n')
    try:
        status = int(lines[0].split()[1])
    except (IndexError, ValueError):
        return {'error': ValueError(f'Malformed HTTP response: {lines[0][:80]!r}')}
    headers = {k.strip().lower(): v.strip() for k, _, v in (line.partition(':') for line in lines[1:])}
    if headers.get('transfer-encoding', '').lower() == 'chunked':
        decoded = b''
        while body:
            size, _, rest = body.partition(b'\r\n')
            length = int(size.split(b';')[0] or b'0', 16)
            if not length:
                break
            decoded, body = decoded + rest[:length], rest[length + 2:]
        body = decoded
    return {'status': status, 'body': body}


class StreamReader:
    """Reader of a streamed completion (server-sent events, chunked or not) fed with the bytes as they arrive.

    After each event it calls `on_text` with the whole text so far; result() gives the reply the non-streamed endpoint
    gives, so VllmQwen.generate reads both alike. A failing `on_text` is dropped: showing the text must never stop it.
    """

    def __init__(self, on_text: Callable[[str], None]) -> None:
        self.on_text: Callable[[str], None] | None = on_text
        self.status: int | None = None
        self.chunked, self.ended = False, False
        self.pending, self.events, self.error_body = b'', b'', b''
        self.text, self.finish, self.usage = '', None, {}
        self.first_text: float | None = None

    def feed(self, data: bytes) -> None:
        if self.status is None:
            self.pending += data
            head, found, rest = self.pending.partition(b'\r\n\r\n')
            if not found:
                return
            lines = head.decode('latin-1').split('\r\n')
            try:
                self.status = int(lines[0].split()[1])
            except (IndexError, ValueError):
                self.status = -1
            headers = {k.strip().lower(): v.strip() for k, _, v in (line.partition(':') for line in lines[1:])}
            self.chunked = headers.get('transfer-encoding', '').lower() == 'chunked'
            self.pending, data = b'', rest
        if not self.chunked:
            self._body(data)
            return
        self.pending += data
        while not self.ended:
            size, found, rest = self.pending.partition(b'\r\n')
            if not found:
                return
            length = int(size.split(b';')[0].strip() or b'0', 16)
            if not length:
                self.ended, self.pending = True, b''
                return
            if len(rest) < length + 2:
                return
            self._body(rest[:length])
            self.pending = rest[length + 2:]

    def _body(self, data: bytes) -> None:
        if self.status != 200:
            self.error_body += data
            return
        self.events += data.replace(b'\r\n', b'\n')
        changed = False
        while b'\n\n' in self.events:
            event, _, self.events = self.events.partition(b'\n\n')
            for line in event.split(b'\n'):
                if not line.startswith(b'data:') or line[5:].strip() == b'[DONE]':
                    continue
                item = json.loads(line[5:])
                for choice in item.get('choices') or []:
                    self.text += choice.get('text') or ''
                    self.finish = choice.get('finish_reason') or self.finish
                    changed = True
                self.usage = item.get('usage') or self.usage
        if changed and self.text and self.on_text is not None:
            self.first_text = self.first_text or time.perf_counter()
            try:
                self.on_text(self.text)
            except Exception:
                self.on_text = None

    def result(self) -> dict[str, Any]:
        if self.status is None or self.status < 0:
            return {'error': ValueError('Malformed HTTP response')}
        if self.status != 200:
            return {'status': self.status, 'body': self.error_body}
        body = {'choices': [{'text': self.text, 'finish_reason': self.finish}], 'usage': self.usage}
        return {'status': 200, 'body': json.dumps(body).encode('utf-8')}


def sampling(reasoning: str, max_new_tokens: int) -> dict[str, Any]:
    """Request fields equal to Qwen.generate: greedy without thinking, the thinking sampling of the card, seeded."""
    base = {'max_tokens': max_new_tokens, 'skip_special_tokens': True, 'add_special_tokens': False}
    if reasoning == 'off':
        return {**base, 'temperature': 0.0}
    return {**base, 'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, 'seed': runtime.SAMPLING_SEED}


class LockedTokenizer:
    """A tokenizer shared by request threads: the fast tokenizer refuses to be used from two threads at once."""

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer, self._lock = tokenizer, threading.Lock()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return self._tokenizer(*args, **kwargs)

    def apply_chat_template(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return self._tokenizer.apply_chat_template(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tokenizer, name)


class VllmQwen:
    """Client of a running vLLM server with the interface of runtime.Qwen (generate, count_tokens, identity)."""

    prompt = Qwen.prompt
    count_tokens = Qwen.count_tokens
    # generate() takes on_text and passes the text to it while it is written (the demo shows the draft as it grows).
    streams = True

    def __init__(
        self,
        base_url: str,
        tokenizer: Any,
        stop_file: str | Path,
        identity: dict[str, Any],
        load_report: dict[str, Any],
        server: VllmServer | None = None,
        watch: type[ResourceWatch] = ResourceWatch,
    ) -> None:
        parsed = urllib.parse.urlsplit(base_url)
        self.host, self.port = parsed.hostname, parsed.port
        self.tokenizer, self.stop_file, self.server, self.watch = LockedTokenizer(tokenizer), Path(stop_file), server, watch
        self.identity, self.load_report = identity, load_report

    @classmethod
    def launch(
        cls,
        path: str | Path,
        profile: str,
        stop_file: str | Path,
        log_path: str | Path,
        speculative: bool = True,
        env_dir: str | Path = ENV_DIR,
    ) -> VllmQwen:
        """Start the server on the downloaded weights and wrap it; the vLLM environment must be installed."""
        require_colab()
        if profile != 'bf16':
            raise RuntimeError('The vLLM engine runs the BF16 profile only')
        import torch
        from transformers import AutoTokenizer
        resources = check_resources(profile)
        cuda = check_driver(env_dir)
        started = time.perf_counter()
        server = VllmServer(path, log_path, env_dir)
        attempts = ATTEMPTS if speculative else tuple(a for a in ATTEMPTS if a[0] != 'mtp')
        attempt = server.start(attempts)
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        free, total = torch.cuda.mem_get_info(0)
        identity = {**GENERATOR, 'profile': profile, 'precision': 'bf16', 'engine': 'vllm',
                    'engine_version': installed_version(env_dir), 'speculative': MTP if attempt == 'mtp' else None,
                    'text_only': attempt != 'plain', 'max_model_len': MAX_MODEL_LEN}
        report = {'load_seconds': round(time.perf_counter() - started, 1),
                  'gpu_allocated_gib': round((total - free) / GIB, 2), 'server_attempt': attempt, **cuda,
                  'gpu': resources['gpu']['name']}
        return cls(server.base_url, tokenizer, stop_file, identity, report, server)

    def generate(
        self,
        messages: list[dict[str, Any]],
        reasoning: str = 'off',
        max_new_tokens: int | None = None,
        input_budget: int = INPUT_BUDGET,
        on_text: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """One completion. With `on_text` the server streams it and `on_text` gets the whole text so far (hidden
        reasoning included) after each piece; the sampling and the returned record are those of a plain request."""
        if reasoning not in REASONING:
            raise ValueError(f'Unknown reasoning level: {reasoning}')
        max_new_tokens = max_new_tokens or REASONING[reasoning]
        if self.stop_file.exists():
            raise RuntimeError(f'Stop requested; delete {self.stop_file} after review to continue')
        text = self.prompt(messages, reasoning)
        count = len(self.tokenizer(text, add_special_tokens=False)['input_ids'])
        if count > input_budget:
            raise ValueError(f'Prompt has {count} tokens, above the {input_budget} token budget')
        payload = {'model': SERVED_NAME, 'prompt': text, **sampling(reasoning, max_new_tokens)}
        reader = None
        if on_text is not None:
            payload.update(stream=True, stream_options={'include_usage': True})
            reader = StreamReader(on_text)
        start = time.perf_counter()
        with self.watch(self.stop_file, 120 + max_new_tokens / 4) as watch:
            reply = self._post(payload, watch, reader)
        if watch.reason in {'stop_file', 'host_memory', 'gpu_memory'}:
            self.stop_file.parent.mkdir(parents=True, exist_ok=True)
            self.stop_file.touch()
            raise RuntimeError(f'Generation stopped ({watch.reason}); partial output discarded')
        if watch.reason == 'time_budget':
            raise RuntimeError('Generation exceeded its time budget; partial output discarded')
        if 'error' in reply:
            raise RuntimeError(f"vLLM request failed: {type(reply['error']).__name__}: {reply['error']}")
        if reply['status'] != 200:
            raise RuntimeError(f"vLLM returned {reply['status']}: {reply['body'][:300].decode('utf-8', 'replace')}")
        body = json.loads(reply['body'])
        choice, usage = body['choices'][0], body.get('usage') or {}
        hidden, answer, closed = split_reasoning(choice['text'], reasoning != 'off')
        finished = choice['finish_reason'] == 'stop'
        seconds = time.perf_counter() - start
        output = usage.get('completion_tokens', 0)
        first = reader.first_text - start if reader is not None and reader.first_text else None
        return {'raw_answer': answer, 'reasoning_text': hidden, 'reasoning': reasoning,
                'input_tokens': usage.get('prompt_tokens', count), 'output_tokens': output,
                'reasoning_tokens': hidden_tokens(self.tokenizer, hidden),
                'stop_reason': 'eos' if finished else 'output_token_limit', 'complete': finished and closed,
                'seconds': seconds, 'first_token_seconds': first,
                'tokens_per_second': output / seconds if seconds else None, 'peak_gpu_gib': None}

    def _post(self, payload: dict[str, Any], watch: Any, reader: StreamReader | None = None) -> dict[str, Any]:
        """POST with a socket polled every quarter second, so a stop request closes the connection; the server then
        aborts the request instead of finishing a text nobody reads. A `reader` gets the bytes as they arrive."""
        body = json.dumps(payload).encode('utf-8')
        head = (f'POST /v1/completions HTTP/1.1\r\nHost: {self.host}:{self.port}\r\nContent-Type: application/json\r\n'
                f'Content-Length: {len(body)}\r\nConnection: close\r\n\r\n').encode('ascii')
        received = b''
        try:
            with socket.create_connection((self.host, self.port), timeout=30) as connection:
                connection.sendall(head + body)
                while not watch.reason:
                    if not select.select([connection], [], [], 0.25)[0]:
                        continue
                    chunk = connection.recv(65536)
                    if not chunk:
                        return reader.result() if reader is not None else parse_response(received)
                    if reader is not None:
                        reader.feed(chunk)
                    else:
                        received += chunk
        except OSError as error:
            return {'error': error}
        return {'error': RuntimeError('request cut by a stop request')}

    def close(self) -> None:
        if self.server is not None:
            self.server.stop()


def planned_engine(plan_file: str | Path) -> str | None:
    """The engine a run recorded in its plan, so later sessions of the run use it; None before the first session."""
    plan_file = Path(plan_file)
    if not plan_file.is_file():
        return None
    model = json.loads(plan_file.read_text(encoding='utf-8')).get('model') or {}
    return model.get('engine', 'transformers')


def load_generator(
    engine: str,
    path: str | Path,
    profile: str,
    results: str | Path,
    speculative: bool = True,
    install: Callable[[], Any] = install_environment,
    launch: Callable[[], Any] | None = None,
    fallback: Callable[[], Any] | None = None,
) -> tuple[Any, str | None]:
    """The generator of `engine`, and a note when 'auto' fell back from vLLM to Transformers.

    'auto' tries vLLM on the BF16 profile and uses Transformers when vLLM cannot be installed or started, or on any
    other profile. 'vllm' raises instead of falling back. The stop file and the server log go to `results`.
    """
    if engine not in ENGINES:
        raise ValueError(f'ENGINE must be one of {ENGINES}')
    results = Path(results)
    launch = launch or (lambda: VllmQwen.launch(path, profile, results / 'stop.request', results / 'vllm_server.log',
                                                speculative=speculative))
    fallback = fallback or (lambda: Qwen(path, profile, results / 'stop.request'))
    if engine == 'vllm' and profile != 'bf16':
        raise RuntimeError('The vLLM engine runs the BF16 profile only')
    if engine == 'transformers' or profile != 'bf16':
        return fallback(), None
    try:
        install()
        return launch(), None
    except Exception as error:  # noqa: BLE001 - 'auto' falls back on any install or start failure
        if engine == 'vllm':
            raise
        return fallback(), f'vLLM không dùng được ({type(error).__name__}: {str(error)[:160]}); dùng Transformers.'
