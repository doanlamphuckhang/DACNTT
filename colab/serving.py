"""Optional vLLM generation engine: an isolated install, the local OpenAI-compatible server and a client with the
interface of runtime.Qwen.

Runs only inside Google Colab. The server loads the same pinned weights as the Transformers engine. It lives in its own
Python environment because vLLM pins its own PyTorch, and the notebook keeps the packages pinned in runtime.PINS.
The claim gate, the retrieval and the prompts do not change with the engine; only the speed and the numerics of
decoding do, so the engine is part of the model identity of every run.
"""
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
import time
import urllib.error
import urllib.parse
import urllib.request

from runtime import (GENERATOR, GIB, INPUT_BUDGET, REASONING, Qwen, ResourceWatch, check_resources, require_colab,
                     split_reasoning)

# 0.21.0 is the last release before vLLM moved to CUDA 13 wheels (0.22 pulls nvidia-cutlass-dsl[cu13]); its torch pin,
# 2.11.0, is the one of the Colab image, so the driver that runs the notebook runs the server.
VLLM = {'vllm': '0.21.0'}
ENV_DIR = Path('/content/vllm-env')
SERVED_NAME = 'dacntt-generator'
# Prompts up to INPUT_BUDGET tokens plus the largest output budget.
MAX_MODEL_LEN = 24576
MEMORY_FRACTION = 0.80
MAX_SEQUENCES = 4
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


def environment_commands(env_dir=ENV_DIR, version=VLLM['vllm'], python=sys.executable):
    """Install steps: uv, an environment without ensurepip, then vLLM with the PyTorch build the driver supports."""
    target = Path(env_dir) / 'bin/python'
    return [[python, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', 'uv'],
            [python, '-m', 'uv', 'venv', str(env_dir), '--python', python],
            [python, '-m', 'uv', 'pip', 'install', '-q', '--python', str(target), f'vllm=={version}',
             '--torch-backend=auto']]


def installed_version(env_dir=ENV_DIR, run=subprocess.run):
    python = Path(env_dir) / 'bin/python'
    if not python.is_file():
        return None
    found = run([str(python), '-c', 'import importlib.metadata as m; print(m.version("vllm"))'],
                capture_output=True, text=True)
    return found.stdout.strip() if found.returncode == 0 else None


def install_environment(env_dir=ENV_DIR, version=VLLM['vllm'], run=subprocess.run):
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


def parse_version(text):
    """(major, minor) of 'CUDA Version: 12.8' or '12.8'; None when the text holds no version."""
    found = re.search(r'(\d+)\.(\d+)', text or '')
    return (int(found.group(1)), int(found.group(2))) if found else None


def cuda_compatible(driver, torch_cuda):
    """A CUDA 12 build runs on any driver of CUDA 12 or newer; a build of a newer major version needs a newer driver."""
    return driver is not None and torch_cuda is not None and driver[0] >= torch_cuda[0]


def check_driver(env_dir=ENV_DIR, run=subprocess.run):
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


def server_command(model_dir, port, speculative=None, text_only=True, env_dir=ENV_DIR, memory_fraction=MEMORY_FRACTION):
    command = [str(Path(env_dir) / 'bin/vllm'), 'serve', str(model_dir), '--served-model-name', SERVED_NAME,
               '--dtype', 'bfloat16', '--max-model-len', str(MAX_MODEL_LEN), '--gpu-memory-utilization',
               str(memory_fraction), '--max-num-seqs', str(MAX_SEQUENCES), '--seed', '0', '--host', '127.0.0.1',
               '--port', str(port)]
    if text_only:
        command += ['--limit-mm-per-prompt', json.dumps(TEXT_ONLY)]
    if speculative:
        command += ['--speculative-config', json.dumps(speculative)]
    return command


def free_port():
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


def server_ready(base_url):
    try:
        with urllib.request.urlopen(base_url + '/v1/models', timeout=3) as reply:
            return reply.status == 200
    except (OSError, urllib.error.URLError, ValueError):
        return False


class VllmServer:
    """One vLLM process, started with the first option set that comes up."""

    def __init__(self, model_dir, log_path, env_dir=ENV_DIR, popen=subprocess.Popen, ready=server_ready,
                 clock=time.monotonic, sleep=time.sleep):
        self.model_dir, self.log_path, self.env_dir = Path(model_dir), Path(log_path), Path(env_dir)
        self.popen, self.ready, self.clock, self.sleep = popen, ready, clock, sleep
        self.process = self.attempt = self.base_url = None
        self.failures = []

    def start(self, attempts=ATTEMPTS, timeout=START_TIMEOUT):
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

    def _wait(self, process, base_url, timeout):
        begin = self.clock()
        while self.clock() - begin < timeout:
            if process.poll() is not None:
                return 'exited'
            if self.ready(base_url):
                return 'ready'
            self.sleep(5)
        return 'timeout'

    def _end(self, process, grace=30):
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

    def stop(self):
        if self.process is not None and self.process.poll() is None:
            self._end(self.process)
        self.process = None

    def tail(self, lines=40):
        try:
            return '\n'.join(self.log_path.read_text(encoding='utf-8', errors='replace').splitlines()[-lines:])
        except OSError:
            return ''


def parse_response(data):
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


def sampling(reasoning, max_new_tokens):
    """Request fields equal to Qwen.generate: greedy without thinking, the thinking sampling of the card, seeded."""
    base = {'max_tokens': max_new_tokens, 'skip_special_tokens': True, 'add_special_tokens': False}
    if reasoning == 'off':
        return {**base, 'temperature': 0.0}
    return {**base, 'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, 'seed': 0}


class VllmQwen:
    """Client of a running vLLM server with the interface of runtime.Qwen (generate, count_tokens, identity)."""

    prompt = Qwen.prompt
    count_tokens = Qwen.count_tokens

    def __init__(self, base_url, tokenizer, stop_file, identity, load_report, server=None, watch=ResourceWatch):
        parsed = urllib.parse.urlsplit(base_url)
        self.host, self.port = parsed.hostname, parsed.port
        self.tokenizer, self.stop_file, self.server, self.watch = tokenizer, Path(stop_file), server, watch
        self.identity, self.load_report = identity, load_report

    @classmethod
    def launch(cls, path, profile, stop_file, log_path, speculative=True, env_dir=ENV_DIR):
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

    def generate(self, messages, reasoning='off', max_new_tokens=None, input_budget=INPUT_BUDGET):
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
        start = time.perf_counter()
        with self.watch(self.stop_file, 120 + max_new_tokens / 4) as watch:
            reply = self._post(payload, watch)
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
        return {'raw_answer': answer, 'reasoning_text': hidden, 'reasoning': reasoning,
                'input_tokens': usage.get('prompt_tokens', count), 'output_tokens': output,
                'stop_reason': 'eos' if finished else 'output_token_limit', 'complete': finished and closed,
                'seconds': seconds, 'first_token_seconds': None,
                'tokens_per_second': output / seconds if seconds else None, 'peak_gpu_gib': None}

    def _post(self, payload, watch):
        """POST with a socket polled every quarter second, so a stop request closes the connection; the server then
        aborts the request instead of finishing a text nobody reads."""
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
                        return parse_response(received)
                    received += chunk
        except OSError as error:
            return {'error': error}
        return {'error': RuntimeError('request cut by a stop request')}

    def close(self):
        if self.server is not None:
            self.server.stop()
