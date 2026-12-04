"""Colab model runtime: GPU profile, pinned downloads, Qwen3.8-27B generator, E5 encoder and NLI verifier.

Runs only inside a Google Colab runtime; require_colab() refuses any other machine.
"""
from __future__ import annotations

from contextlib import contextmanager, redirect_stdout
import copy
import functools
import hashlib
import importlib.util
import io
import logging
from pathlib import Path
import platform
import re
import shutil
import sys
import threading
import time
from typing import Any, Callable, Iterator, Sequence

from dacntt.config import load_experiment_config
from dacntt.core import atomic_json, digest, read_json
from dacntt.verification import nli
from dacntt.verification import support_checker as checker

_EXPERIMENT = load_experiment_config()
_MODELS = _EXPERIMENT['models']
_GEN = _MODELS['generator']

GIB = 1024**3
MODELS_DIR = Path('/content/dacntt-models')

GENERATOR = {'repo': _GEN['repo'], 'revision': _GEN['revision']}
EMBEDDER = dict(_MODELS['embedder'])
VERIFIER = {'repo': nli.MODEL_ID, 'revision': nli.REVISION}
SUPPORT = {'repo': nli.SUPPORT_MODEL_ID, 'revision': nli.SUPPORT_REVISION}
CHECKER = {'repo': checker.MODEL_ID, 'revision': checker.REVISION}
# Cross-encoder of the hybrid_rerank baseline (B6 only), multilingual, Apache-2.0.
RERANKER = dict(_MODELS['reranker'])
# Pinned checksums of the model files, compared before download.
PINNED_SHA256 = {'verifier': nli.SHA256, 'support': nli.SUPPORT_SHA256, 'checker': checker.SHA256}

# BF16 needs an 80 GB class GPU (A100 80 GB, H100, G4); NF4 fits an A100 40 GB.
PROFILES = {
    'bf16': {'precision': 'bf16', 'min_total_gib': 75, 'min_free_gib': 62, 'reasoning': 'low'},
    'nf4': {'precision': 'nf4', 'min_total_gib': 38, 'min_free_gib': 30, 'reasoning': 'off'},
}
# Output token budget per reasoning level; hidden reasoning tokens count against it.
REASONING = {k: int(v) for k, v in _GEN['reasoning_budgets'].items()}
INPUT_BUDGET = int(_GEN['max_input_budget'])
# Seed of sampled drafts. A repeat of the main run sets another value (evaluate.repeat_runs), so the spread between
# repeats measures what sampling alone changes.
SAMPLING_SEED = 0
# Seconds between two passes of a growing draft to on_text (Qwen.generate).
STREAM_INTERVAL = 0.25

PINS = {'transformers': '5.12.1', 'accelerate': '1.14.0', 'bitsandbytes': '0.50.2',
        'gradio': '6.19.0', 'PyMuPDF': '1.27.2.2'}
KERNELS = {'flash-linear-attention': '0.5.2'}

WEIGHT_SHARD = re.compile(r'model(?:\.safetensors)?-\d{5}-of-\d{5}\.safetensors')
REQUIRED_FILES = {
    'generator': {'config.json', 'generation_config.json', 'chat_template.jinja', 'tokenizer.json',
                  'tokenizer_config.json', 'vocab.json', 'merges.txt', 'model.safetensors.index.json'},
    'embedder': {'config.json', 'model.safetensors', 'sentencepiece.bpe.model', 'special_tokens_map.json',
                 'tokenizer.json', 'tokenizer_config.json'},
    'verifier': {'added_tokens.json', 'config.json', 'model.safetensors', 'special_tokens_map.json', 'spm.model',
                 'tokenizer.json', 'tokenizer_config.json'},
    # The repository also holds an ONNX export; only the PyTorch weights and the tokenizer are read.
    'support': {'config.json', 'model.safetensors', 'sentencepiece.bpe.model', 'special_tokens_map.json',
                'tokenizer.json', 'tokenizer_config.json'},
    # The checker repository also holds an endpoint handler and web scripts; none of them is downloaded or run.
    'checker': {'added_tokens.json', 'config.json', 'generation_config.json', 'pytorch_model.bin',
                'special_tokens_map.json', 'spiece.model', 'tokenizer.json', 'tokenizer_config.json'},
    'reranker': {'config.json', 'model.safetensors', 'sentencepiece.bpe.model', 'special_tokens_map.json',
                 'tokenizer.json', 'tokenizer_config.json'},
    # Independent judges (colab/scoring/judges.py). Only the root shards are read: gpt-oss also ships an original/ copy and a
    # Metal build, which the shard pattern does not match.
    'judge_gemma4': {'config.json', 'generation_config.json', 'chat_template.jinja', 'tokenizer.json',
                     'tokenizer_config.json', 'processor_config.json', 'model.safetensors.index.json'},
    'judge_gpt_oss': {'config.json', 'generation_config.json', 'chat_template.jinja', 'tokenizer.json',
                      'tokenizer_config.json', 'special_tokens_map.json', 'model.safetensors.index.json'},
}
# Kinds whose weights come as numbered safetensors shards.
SHARDED = ('generator', 'judge_gemma4', 'judge_gpt_oss')


# Transformers 5.12.1 prints a docstring check for each undocumented argument when the Qwen3.5 module is imported
# ("[ERROR] `loss` is part of ... but not documented"). It concerns the library's own docstrings, not the run.
DOCSTRING_CHECK = re.compile(r'^\[ERROR\] `[^`]+` is part of .* but not documented\.')
# Logged once per layer type when causal-conv1d is missing; the state is recorded in the model identity instead.
FAST_PATH_NOTICE = 'fast path is not available'


@contextmanager
def library_checks_dropped() -> Iterator[None]:
    """Drop the docstring checks transformers prints while a model module loads; any other output is passed on."""
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        yield
    kept = [line for line in buffer.getvalue().splitlines() if not DOCSTRING_CHECK.match(line)]
    if kept:
        sys.stdout.write('\n'.join(kept) + '\n')


class _FastPathNotice(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return FAST_PATH_NOTICE not in record.getMessage()


@functools.cache
def quiet_loading() -> None:
    """Silence output of model loading that does not concern the run: the weight loading bar Transformers 5 draws for
    every model, the torch.jit deprecation raised when the DeBERTa module is imported (a FutureWarning in torch 2.9),
    and the Hub notice about downloads without a token, which the public pinned models do not need. Download bars
    stay."""
    import warnings
    from transformers.utils import logging as transformers_logging
    transformers_logging.disable_progress_bar()
    warnings.filterwarnings('ignore', message=r'`torch\.jit\.script` is deprecated')
    warnings.filterwarnings('ignore', message=r'.*unauthenticated requests to the HF Hub')
    logging.getLogger('huggingface_hub.utils._http').setLevel(logging.ERROR)


def require_colab() -> None:
    if platform.system() != 'Linux' or not Path('/content').is_dir() or importlib.util.find_spec('google.colab') is None:
        raise RuntimeError('This runtime is for Google Colab only')


def memory_status() -> dict[str, float]:
    import psutil
    m = psutil.virtual_memory()
    return {'total_gib': m.total / GIB, 'available_gib': m.available / GIB, 'used_fraction': 1 - m.available / m.total}


def gpu_status() -> dict[str, Any]:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU. Choose an A100, H100 or G4 runtime.')
    free, total = torch.cuda.mem_get_info(0)
    return {'name': torch.cuda.get_device_name(0), 'capability': '.'.join(map(str, torch.cuda.get_device_capability(0))),
            'total_gib': total / GIB, 'free_gib': free / GIB, 'bf16': torch.cuda.is_bf16_supported()}


def choose_profile(requested: str = 'auto') -> str:
    """Highest precision the GPU holds: BF16 on 80 GB class GPUs, otherwise NF4."""
    require_colab()
    if requested != 'auto':
        if requested not in PROFILES:
            raise ValueError(f'Unknown profile: {requested}')
        return requested
    total = gpu_status()['total_gib']
    for name in ('bf16', 'nf4'):
        if total >= PROFILES[name]['min_total_gib']:
            return name
    raise RuntimeError(f'GPU has {total:.0f} GiB; Qwen3.8-27B needs at least an A100 40 GB')


def check_resources(profile: str, disk_gib: float = 4) -> dict[str, Any]:
    require_colab()
    import torch
    spec, gpu, ram = PROFILES[profile], gpu_status(), memory_status()
    if not gpu['bf16']:
        raise RuntimeError('The GPU does not support BF16')
    if gpu['total_gib'] < spec['min_total_gib'] or gpu['free_gib'] < spec['min_free_gib']:
        raise RuntimeError(f"Profile {profile} needs {spec['min_total_gib']} GiB total and {spec['min_free_gib']} GiB free; "
                           f"{gpu['name']} has {gpu['total_gib']:.1f} GiB total, {gpu['free_gib']:.1f} GiB free")
    if ram['available_gib'] < 12 or ram['used_fraction'] > .8:
        raise RuntimeError(f"Insufficient host memory: {ram['available_gib']:.1f} GiB available")
    disk = shutil.disk_usage('/content').free / GIB
    if disk < disk_gib:
        raise RuntimeError(f'Insufficient local disk: {disk:.1f} GiB free')
    return {'profile': profile, 'gpu': gpu, 'ram': ram, 'disk_free_gib': disk, 'torch': torch.__version__}


def select_files(kind: str, names: Sequence[str] | dict[str, Any], extra: Sequence[str] = ()) -> list[str]:
    """Files of one model; `extra` names more files the caller needs, such as the processor files of the vLLM engine."""
    required = REQUIRED_FILES[kind] | set(extra)
    chosen = sorted(n for n in names if n in required or (kind in SHARDED and WEIGHT_SHARD.fullmatch(n)))
    if required - set(chosen):
        raise ValueError(f'{kind} repository lacks {sorted(required - set(chosen))}')
    if kind in SHARDED and not any(WEIGHT_SHARD.fullmatch(n) for n in chosen):
        raise ValueError(f'{kind} repository has no weight shards')
    return chosen


def plan_resource(kind: str, repo: str, revision: str, extra: Sequence[str] = ()) -> dict[str, Any]:
    """Hub metadata only: exact files, sizes and checksums for one pinned revision."""
    require_colab()
    from huggingface_hub import HfApi
    info = HfApi(token=False).model_info(repo, revision=revision, files_metadata=True)
    if info.sha != revision:
        raise ValueError(f'{repo} resolved to {info.sha}, expected {revision}')
    siblings = {s.rfilename: s for s in info.siblings}
    files = []
    for name in select_files(kind, siblings, extra):
        item = siblings[name]
        if item.size is None:
            raise ValueError(f'Unknown size: {name}')
        sha256 = getattr(item.lfs, 'sha256', None) if item.lfs else None
        files.append({'name': name, 'bytes': item.size, 'sha256': sha256, 'blob_id': None if item.lfs else item.blob_id})
    if kind in PINNED_SHA256:
        pinned = {f['name']: f['sha256'] for f in files}
        if any(pinned.get(name) != value for name, value in PINNED_SHA256[kind].items()):
            raise ValueError(f'{kind.capitalize()} files differ from the checksums used in development')
    return {'kind': kind, 'repo': repo, 'revision': revision, 'files': files, 'bytes': sum(f['bytes'] for f in files)}


def local_folder(plan: dict[str, Any]) -> Path:
    return MODELS_DIR / plan['repo'].replace('/', '--') / plan['revision']


def download_resource(plan: dict[str, Any]) -> Path:
    require_colab()
    from huggingface_hub import snapshot_download
    folder = local_folder(plan)
    folder.mkdir(parents=True, exist_ok=True)
    missing = [f for f in plan['files']
               if not (folder / f['name']).is_file() or (folder / f['name']).stat().st_size != f['bytes']]
    needed = sum(f['bytes'] for f in missing)
    if shutil.disk_usage(folder).free < needed + 8 * GIB:
        raise RuntimeError(f'Need {(needed + 8 * GIB) / GIB:.1f} GiB free local disk')
    if missing:
        snapshot_download(plan['repo'], revision=plan['revision'], allow_patterns=[f['name'] for f in missing],
                          local_dir=folder, token=False, max_workers=8)
    return verify_resource(plan)


def verify_resource(plan: dict[str, Any]) -> Path:
    """Hash every file once; later sessions reuse the receipt while file sizes and times are unchanged."""
    folder = local_folder(plan)
    stamps = {}
    for ref in plan['files']:
        path = folder / ref['name']
        if not path.is_file() or path.stat().st_size != ref['bytes']:
            raise ValueError(f"Missing or incomplete model file: {ref['name']}")
        stamps[ref['name']] = path.stat().st_mtime_ns
    receipt = folder / 'download_receipt.json'
    if receipt.exists() and read_json(receipt) == {'plan': plan, 'mtime_ns': stamps}:
        return folder
    for ref in plan['files']:
        path = folder / ref['name']
        if ref['sha256'] and digest(path) != ref['sha256']:
            raise ValueError(f"Checksum mismatch: {ref['name']}")
        if ref['blob_id']:
            data = path.read_bytes()
            if hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest() != ref['blob_id']:
                raise ValueError(f"Checksum mismatch: {ref['name']}")
    atomic_json(receipt, {'plan': plan, 'mtime_ns': stamps})
    return folder


def split_reasoning(text: str, thinking: bool) -> tuple[str, str, bool]:
    """Separate hidden reasoning from the answer. Reasoning that never closes yields no answer."""
    if '</think>' in text:
        reasoning, _, answer = text.rpartition('</think>')
        return reasoning.replace('<think>', '').strip(), answer.strip(), True
    if thinking or text.lstrip().startswith('<think>'):
        return text.replace('<think>', '').strip(), '', False
    return '', text.strip(), True


def length_order(texts: Sequence[str]) -> list[int]:
    """Indices of `texts` from shortest to longest, so a batch pads to nearly its own longest text."""
    return sorted(range(len(texts)), key=lambda i: len(texts[i]))


def restore_order(values: Any, order: Sequence[int]) -> Any:
    """Values computed in `order` (a list or an array of rows), listed again in the order of the original texts."""
    position = sorted(range(len(order)), key=order.__getitem__)
    return values[position] if hasattr(values, 'shape') else [values[i] for i in position]


class ResourceWatch:
    """Background monitor that asks generation to stop on memory pressure, a stop file or a time budget."""

    def __init__(self, stop_file: str | Path, seconds: float) -> None:
        self.stop_file, self.seconds = Path(stop_file), seconds
        self.reason: str | None = None
        self.done = threading.Event()

    def __enter__(self) -> ResourceWatch:
        import torch
        started = time.monotonic()

        def watch() -> None:
            while not self.done.wait(1):
                ram = memory_status()
                if self.stop_file.exists():
                    self.reason = 'stop_file'
                elif ram['used_fraction'] >= .9 or ram['available_gib'] < 3:
                    self.reason = 'host_memory'
                elif torch.cuda.mem_get_info(0)[0] < GIB // 2:
                    self.reason = 'gpu_memory'
                elif time.monotonic() - started > self.seconds:
                    self.reason = 'time_budget'
                if self.reason:
                    return

        self.thread = threading.Thread(target=watch, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.done.set()
        self.thread.join(timeout=3)


class Qwen:
    # generate() takes on_text and passes the text to it while it is written (the demo shows the draft as it grows).
    streams = True

    def __init__(self, path: str | Path, profile: str, stop_file: str | Path) -> None:
        self.resources = check_resources(profile)
        import torch
        import transformers
        quiet_loading()
        with library_checks_dropped():
            from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration
        from transformers.utils.import_utils import is_causal_conv1d_available, is_flash_linear_attention_available
        logging.getLogger('transformers.models.qwen3_5.modeling_qwen3_5').addFilter(_FastPathNotice())
        if transformers.__version__ != PINS['transformers']:
            raise RuntimeError('Unexpected Transformers version; run the install cell and restart')
        torch.cuda.set_per_process_memory_fraction(.94, 0)
        self.torch, self.profile, self.stop_file = torch, profile, Path(stop_file)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        options = {}
        if PROFILES[profile]['precision'] == 'nf4':
            options['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True)
        started = time.perf_counter()
        with library_checks_dropped():
            self.model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
                path, dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa', local_files_only=True,
                trust_remote_code=False, output_loading_info=True, **options)
        problems = {k: info.get(k) for k in ('missing_keys', 'mismatched_keys', 'error_msgs') if info.get(k)}
        if problems:
            raise RuntimeError(f'Incomplete model load: {str(problems)[:2000]}')
        self.model.eval().requires_grad_(False)
        if any(p.device.type != 'cuda' for p in self.model.parameters()):
            raise RuntimeError('Unexpected CPU or disk offload')
        if options:
            from bitsandbytes.nn import Linear4bit
            if not any(isinstance(m, Linear4bit) for m in self.model.modules()):
                raise RuntimeError('NF4 quantization was not applied')
        torch.cuda.synchronize()
        # identity holds only settings that decide outputs; load facts change per session and stay apart. The
        # gated delta rule runs on flash-linear-attention kernels when present; the short convolution before it needs
        # causal-conv1d, which Colab lacks, and falls back to PyTorch with the same outputs up to rounding.
        self.identity = {**GENERATOR, 'profile': profile, 'precision': PROFILES[profile]['precision'],
                         'transformers': transformers.__version__,
                         'fast_linear_attention': bool(is_flash_linear_attention_available()),
                         'causal_conv1d': bool(is_causal_conv1d_available()),
                         'ignored_checkpoint_tensors': len(info.get('unexpected_keys') or [])}
        self.load_report = {'load_seconds': round(time.perf_counter() - started, 1),
                            'gpu_allocated_gib': round(torch.cuda.memory_allocated() / GIB, 2)}

    def prompt(self, messages: list[dict[str, Any]], reasoning: str = 'off') -> str:
        options: dict[str, Any] = {'enable_thinking': reasoning != 'off'}
        if reasoning != 'off':
            options['reasoning_effort'] = reasoning
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **options)

    def count_tokens(self, messages: list[dict[str, Any]], reasoning: str = 'off') -> int:
        return len(self.tokenizer(self.prompt(messages, reasoning), add_special_tokens=False)['input_ids'])

    def generate(
        self,
        messages: list[dict[str, Any]],
        reasoning: str = 'off',
        max_new_tokens: int | None = None,
        input_budget: int = INPUT_BUDGET,
        on_text: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """One completion. `on_text` gets the whole text so far (hidden reasoning included) about four times a second
        while it is written; decoding is the same with or without it."""
        from transformers import StoppingCriteria, StoppingCriteriaList
        if reasoning not in REASONING:
            raise ValueError(f'Unknown reasoning level: {reasoning}')
        torch = self.torch
        max_new_tokens = max_new_tokens or REASONING[reasoning]
        if self.stop_file.exists():
            raise RuntimeError(f'Stop requested; delete {self.stop_file} after review to continue')
        inputs = self.tokenizer(self.prompt(messages, reasoning), return_tensors='pt', add_special_tokens=False)
        count = inputs['input_ids'].shape[1]
        if count > input_budget:
            raise ValueError(f'Prompt has {count} tokens, above the {input_budget} token budget')
        if torch.cuda.mem_get_info(0)[0] < 2 * GIB:
            raise RuntimeError('Less than 2 GiB free GPU memory')
        config = copy.deepcopy(self.model.generation_config)
        config.max_new_tokens = max_new_tokens
        if reasoning == 'off':
            config.do_sample, config.temperature, config.top_p, config.top_k = False, 1.0, 1.0, 50
        else:
            # Sampling settings recommended for thinking mode. The fixed seed does not make runs repeatable: GPU
            # arithmetic can still change a long draft between runs.
            config.do_sample, config.temperature, config.top_p, config.top_k = True, 1.0, 0.95, 20
            torch.manual_seed(SAMPLING_SEED)
        inputs = {k: v.to('cuda:0') for k, v in inputs.items()}
        torch.cuda.reset_peak_memory_stats()
        start, first, shown = time.perf_counter(), [None], [0.0]
        tokenizer = self.tokenizer
        sink = [on_text]
        with ResourceWatch(self.stop_file, 120 + max_new_tokens / 4) as watch:
            class Stop(StoppingCriteria):
                def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                    now = time.perf_counter()
                    if first[0] is None:
                        first[0] = now - start
                    if sink[0] is not None and now - shown[0] >= STREAM_INTERVAL:
                        shown[0] = now
                        try:
                            sink[0](tokenizer.decode(input_ids[0, count:].tolist(), skip_special_tokens=True))
                        except Exception:
                            # Showing the text must never stop it.
                            sink[0] = None
                    return watch.reason is not None

            with torch.inference_mode():
                output = self.model.generate(**inputs, generation_config=config,
                                             stopping_criteria=StoppingCriteriaList([Stop()]))
            torch.cuda.synchronize()
        tokens = output[0, count:].tolist()
        del output, inputs
        if watch.reason in {'stop_file', 'host_memory', 'gpu_memory'}:
            self.stop_file.parent.mkdir(parents=True, exist_ok=True)
            self.stop_file.touch()
            raise RuntimeError(f'Generation stopped ({watch.reason}); partial output discarded')
        if watch.reason == 'time_budget':
            raise RuntimeError('Generation exceeded its time budget; partial output discarded')
        eos = config.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos or [])
        finished = bool(tokens) and tokens[-1] in eos
        hidden, answer, closed = split_reasoning(self.tokenizer.decode(tokens, skip_special_tokens=True), reasoning != 'off')
        seconds = time.perf_counter() - start
        return {'raw_answer': answer, 'reasoning_text': hidden, 'reasoning': reasoning,
                'input_tokens': count, 'output_tokens': len(tokens), 'reasoning_tokens': hidden_tokens(self.tokenizer, hidden),
                'stop_reason': 'eos' if finished else 'output_token_limit', 'complete': finished and closed,
                'seconds': seconds, 'first_token_seconds': first[0],
                'tokens_per_second': len(tokens) / seconds if seconds else None,
                'peak_gpu_gib': torch.cuda.max_memory_allocated() / GIB}


def hidden_tokens(tokenizer: Any, hidden: str) -> int:
    """Tokens of the hidden reasoning in an output, counted apart so the cost of thinking can be reported."""
    return len(tokenizer(hidden, add_special_tokens=False)['input_ids']) if hidden else 0


def serialized(method: Callable[..., Any]) -> Callable[..., Any]:
    """Run a model method under the instance's lock: several request threads share one model and its tokenizer."""
    @functools.wraps(method)
    def locked(self: Any, *args: Any, **kwargs: Any) -> Any:
        lock = self.__dict__.setdefault('_lock', threading.RLock())
        with lock:
            return method(self, *args, **kwargs)
    return locked


class E5:
    """multilingual-e5-base with mean pooling, matching the frozen passage index. colab=False runs it from a local
    cache, which embeds the windows of a new corpus release (colab/build/build_corpus.py)."""

    def __init__(self, path: str | Path, device: str | None = None, colab: bool = True) -> None:
        if colab:
            require_colab()
        import torch
        from transformers import AutoModel, AutoTokenizer
        quiet_loading()
        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self.model = AutoModel.from_pretrained(path, dtype=torch.float32, local_files_only=True,
                                               trust_remote_code=False).to(self.device).eval()
        self.model.requires_grad_(False)
        if self.model.config.hidden_size != 768:
            raise ValueError('Expected multilingual-e5-base with 768 dimensions')

    def _encode(self, texts: list[str], prefix: str, batch_size: int = 32) -> Any:
        torch, vectors = self.torch, []
        order = length_order(texts)
        for start in range(0, len(order), batch_size):
            batch = self.tokenizer([prefix + texts[i] for i in order[start:start + batch_size]], padding=True,
                                   truncation=False, return_token_type_ids=False, return_tensors='pt')
            if batch['input_ids'].shape[1] > 512:
                raise ValueError('E5 input exceeds 512 tokens; truncation refused')
            batch = {k: v.to(self.device) for k, v in batch.items()}
            with torch.inference_mode():
                hidden = self.model(**batch).last_hidden_state
                mask = batch['attention_mask'][..., None].bool()
                mean = hidden.masked_fill(~mask, 0).sum(1) / mask.sum(1)
                vectors.append(torch.nn.functional.normalize(mean, p=2, dim=1).float().cpu())
        return restore_order(torch.cat(vectors).numpy(), order)

    @serialized
    def query_fits(self, text: str) -> bool:
        """Whether a query fits the 512-token window; queries are refused rather than truncated."""
        return len(self.tokenizer('query: ' + text, return_token_type_ids=False)['input_ids']) <= 512

    @serialized
    def encode_query(self, text: str) -> Any:
        return self._encode([text], 'query: ')[0]

    @serialized
    def encode_passages(self, texts: Sequence[str]) -> Any:
        return self._encode(list(texts), 'passage: ')


class Reranker:
    """bge-reranker-v2-m3 cross-encoder: one relevance logit per (query, passage) pair, in float16 on GPU.

    Pairs longer than RERANK_TOKENS are truncated from the passage end, as the model card does (max_length 512);
    the score only orders passages, it is not evidence.
    """
    RERANK_TOKENS = 512

    def __init__(self, path: str | Path, device: str | None = None, colab: bool = True) -> None:
        if colab:
            require_colab()
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        quiet_loading()
        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        dtype = torch.float16 if self.device == 'cuda' else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, dtype=dtype, local_files_only=True, trust_remote_code=False).to(self.device).eval()
        self.model.requires_grad_(False)
        if self.model.config.num_labels != 1:
            raise ValueError('Expected a cross-encoder with one relevance output')
        self.identity = dict(RERANKER)

    @serialized
    def scores(self, query: str, passages: Sequence[str], batch_size: int = 16) -> list[float]:
        torch, found = self.torch, []
        for start in range(0, len(passages), batch_size):
            pairs = [[query, p] for p in passages[start:start + batch_size]]
            batch = self.tokenizer(pairs, padding=True, truncation='only_second', max_length=self.RERANK_TOKENS,
                                   return_tensors='pt')
            batch = {k: v.to(self.device) for k, v in batch.items()}
            with torch.inference_mode():
                found.extend(self.model(**batch).logits.view(-1).float().cpu().tolist())
        return found


class NLI:
    """The two NLI encoders of dacntt.verification.nli on GPU in float32, with the label order and padding checks of development.

    Each pair is read by the support model (bge-m3-zeroshot, entailment) and the verifier (mDeBERTa XNLI,
    contradiction); probabilities() gives the triple (entailment, neutral, contradiction) the gate reads, with neutral
    the rest of the two. colab=False lets offline replays score from already cached models.
    """

    def __init__(
        self,
        path: str | Path,
        support_path: str | Path,
        device: str | None = None,
        colab: bool = True,
    ) -> None:
        if colab:
            require_colab()
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        quiet_loading()
        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.encoders = []
        for folder, labels in ((path, nli.LABELS), (support_path, nli.SUPPORT_LABELS)):
            tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, use_fast=True,
                                                      trust_remote_code=False)
            model = AutoModelForSequenceClassification.from_pretrained(
                folder, local_files_only=True, trust_remote_code=False, use_safetensors=True,
                dtype=torch.float32).to(self.device).eval()
            model.requires_grad_(False)
            if tuple(model.config.id2label[i].lower() for i in range(len(labels))) != labels:
                raise ValueError('Unexpected NLI label order')
            self.encoders.append((tokenizer, model))

    @serialized
    def count(self, premise: str, hypothesis: str) -> int:
        # verbose=False: counting a pair over 512 tokens is the point here, not an error to warn about. The two
        # tokenizers differ, so a pair fits when it fits both.
        return max(len(tokenizer(premise, hypothesis, truncation=False, verbose=False)['input_ids'])
                   for tokenizer, _ in self.encoders)

    def _softmax(
        self,
        tokenizer: Any,
        model: Any,
        pairs: Sequence[tuple[str, str]],
        batch_size: int,
    ) -> list[list[float]]:
        torch, result = self.torch, []
        # Pairs of similar length share a batch, so padding wastes less compute. The padding contract below keeps
        # each score unchanged, and the scores come back in the order of `pairs`.
        order = length_order([p + h for p, h in pairs])
        for start in range(0, len(order), batch_size):
            batch = [pairs[i] for i in order[start:start + batch_size]]
            encoded = tokenizer([p for p, _ in batch], [h for _, h in batch], padding=True, truncation=False,
                                return_tensors='pt')
            if encoded['input_ids'].shape[1] > nli.MAX_PAIR_TOKENS:
                raise ValueError('NLI pair exceeds 512 tokens; truncation refused')
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            with torch.inference_mode():
                logits = model(**encoded).logits.float()
            if not torch.isfinite(logits).all():
                raise ValueError('Non-finite NLI logits')
            result.extend(torch.softmax(logits, dim=-1).cpu().tolist())
        return restore_order(result, order)

    @serialized
    def probabilities(self, pairs: Sequence[tuple[str, str]], batch_size: int = 32) -> list[list[float]]:
        (verifier, verifier_model), (support, support_model) = self.encoders
        against = self._softmax(verifier, verifier_model, pairs, batch_size)
        entailed = self._softmax(support, support_model, pairs, batch_size)
        # The entailment stays as the support model gives it; the contradiction keeps at most the rest of the mass,
        # so each triple sums to one as the gate's contract checks.
        triples = []
        for e, c in zip(entailed, against):
            contradiction = min(c[2], 1.0 - e[0])
            triples.append([e[0], 1.0 - e[0] - contradiction, contradiction])
        return triples

    def check_padding_contract(self) -> dict[str, Any]:
        short = ('Phòng A mở 8 giờ.', 'Phòng A mở lúc 8 giờ.')
        long = ('Visitors must show a valid membership card to enter reading room B on weekdays and weekends.',
                'Phòng đọc B yêu cầu thẻ thành viên.')
        alone = self.probabilities([short])[0]
        padded = self.probabilities([short, long])[0]
        difference = max(abs(a - b) for a, b in zip(alone, padded))
        return {'padding_invariance': difference <= 1e-4, 'max_abs_difference': difference}


class MiniCheck:
    """MiniCheck-Flan-T5-Large in float32, scored as the reference implementation does (support_checker).

    The input is 'predict: ' + document chunk + end-of-sequence token + claim; the label is read from the first
    decoder step, restricted to the two label tokens. A document scores the highest score of its chunks. Inputs over
    2048 tokens are refused rather than truncated. colab=False runs it from a local cache for offline replays.
    """

    def __init__(self, path: str | Path, device: str | None = None, colab: bool = True) -> None:
        if colab:
            require_colab()
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        quiet_loading()
        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        # The pinned revision ships pytorch_model.bin only; transformers reads it with torch.load(weights_only=True).
        # The checkpoint holds lm_head and the shared embeddings with different values, so they were never tied;
        # stating it in the config keeps that and drops the warning.
        self.model = AutoModelForSeq2SeqLM.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                                           use_safetensors=False, dtype=torch.float32,
                                                           tie_word_embeddings=False).to(self.device).eval()
        self.model.requires_grad_(False)
        self.label_tokens = self.tokenizer.convert_ids_to_tokens(list(checker.LABEL_TOKENS))
        # SentencePiece writes the word boundary as U+2581: the labels are the bare boundary and the digit 1.
        if self.label_tokens != [chr(0x2581), chr(0x2581) + '1'] or self.model.config.decoder_start_token_id != 0:
            raise ValueError('Unexpected MiniCheck vocabulary')

    def _input(self, chunk: str, claim: str) -> str:
        return checker.PREFIX + chunk + self.tokenizer.eos_token + claim

    @serialized
    def support(self, pairs: Sequence[tuple[str, str]], batch_size: int = 16) -> list[float]:
        """Support probability of each (document, claim) pair: the highest over the document's chunks."""
        torch = self.torch
        items = [(k, self._input(chunk, claim)) for k, (document, claim) in enumerate(pairs)
                 for chunk in checker.chunks(document)]
        texts = [text for _, text in items]
        order, scores = length_order(texts), []
        for start in range(0, len(order), batch_size):
            batch = [texts[i] for i in order[start:start + batch_size]]
            encoded = self.tokenizer(batch, padding=True, truncation=False, return_tensors='pt')
            if encoded['input_ids'].shape[1] > checker.MAX_TOKENS:
                raise ValueError('Checker input exceeds 2048 tokens; truncation refused')
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            start_ids = torch.full((len(batch), 1), self.model.config.decoder_start_token_id, device=self.device)
            with torch.inference_mode():
                logits = self.model(**encoded, decoder_input_ids=start_ids).logits[:, 0, list(checker.LABEL_TOKENS)]
            logits = logits.float()
            if not torch.isfinite(logits).all():
                raise ValueError('Non-finite checker logits')
            scores.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
        scores = restore_order(scores, order)
        best = [0.0] * len(pairs)
        for (k, _), score in zip(items, scores):
            best[k] = max(best[k], float(score))
        return best

    def check_padding_contract(self) -> dict[str, Any]:
        short = ('The library opens at 8 a.m.', 'The library opens at 8 in the morning.')
        long = ('Visitors must show a valid membership card to enter reading room B on weekdays and weekends, and '
                'children under twelve must be accompanied by an adult at all times.', 'Reading room B needs a card.')
        alone = self.support([short])[0]
        padded = self.support([short, long])[0]
        difference = abs(alone - padded)
        return {'padding_invariance': difference <= 1e-4, 'max_abs_difference': difference}
