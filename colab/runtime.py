"""Colab model runtime: GPU profile, pinned downloads, Qwen3.8-27B generator, E5 encoder and NLI verifier.

Runs only inside a Google Colab runtime; require_colab() refuses any other machine.
"""
from contextlib import contextmanager, redirect_stdout
import copy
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

from core import atomic_json, digest, read_json
import nli_verifier as nli
import support_checker as checker

GIB = 1024**3
MODELS_DIR = Path('/content/dacntt-models')

GENERATOR = {'repo': 'Qwen/Qwen3.8-27B', 'revision': '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'}
EMBEDDER = {'repo': 'intfloat/multilingual-e5-base', 'revision': 'd128750597153bb5987e10b1c3493a34e5a4502a'}
VERIFIER = {'repo': nli.MODEL_ID, 'revision': nli.REVISION}
CHECKER = {'repo': checker.MODEL_ID, 'revision': checker.REVISION}
# Cross-encoder of the hybrid_rerank baseline (B6 only), multilingual, Apache-2.0.
RERANKER = {'repo': 'BAAI/bge-reranker-v2-m3', 'revision': '953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e'}
# Pinned checksums of the model files, compared before download.
PINNED_SHA256 = {'verifier': nli.SHA256, 'checker': checker.SHA256}

# BF16 needs an 80 GB class GPU (A100 80 GB, H100, G4); NF4 fits an A100 40 GB.
PROFILES = {
    'bf16': {'precision': 'bf16', 'min_total_gib': 75, 'min_free_gib': 62, 'reasoning': 'low'},
    'nf4': {'precision': 'nf4', 'min_total_gib': 38, 'min_free_gib': 30, 'reasoning': 'off'},
}
# Output token budget per reasoning level; hidden reasoning tokens count against it.
REASONING = {'off': 1024, 'low': 4096, 'medium': 8192}
INPUT_BUDGET = 16000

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
    # The checker repository also holds an endpoint handler and web scripts; none of them is downloaded or run.
    'checker': {'added_tokens.json', 'config.json', 'generation_config.json', 'pytorch_model.bin',
                'special_tokens_map.json', 'spiece.model', 'tokenizer.json', 'tokenizer_config.json'},
    'reranker': {'config.json', 'model.safetensors', 'sentencepiece.bpe.model', 'special_tokens_map.json',
                 'tokenizer.json', 'tokenizer_config.json'},
}


# Transformers 5.12.1 prints a docstring check for each undocumented argument when the Qwen3.5 module is imported
# ("[ERROR] `loss` is part of ... but not documented"). It concerns the library's own docstrings, not the run.
DOCSTRING_CHECK = re.compile(r'^\[ERROR\] `[^`]+` is part of .* but not documented\.')
# Logged once per layer type when causal-conv1d is missing; the state is recorded in the model identity instead.
FAST_PATH_NOTICE = 'fast path is not available'


@contextmanager
def library_checks_dropped():
    """Drop the docstring checks transformers prints while a model module loads; any other output is passed on."""
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        yield
    kept = [line for line in buffer.getvalue().splitlines() if not DOCSTRING_CHECK.match(line)]
    if kept:
        sys.stdout.write('\n'.join(kept) + '\n')


class _FastPathNotice(logging.Filter):
    def filter(self, record):
        return FAST_PATH_NOTICE not in record.getMessage()


def require_colab():
    if platform.system() != 'Linux' or not Path('/content').is_dir() or importlib.util.find_spec('google.colab') is None:
        raise RuntimeError('This runtime is for Google Colab only')


def memory_status():
    import psutil
    m = psutil.virtual_memory()
    return {'total_gib': m.total / GIB, 'available_gib': m.available / GIB, 'used_fraction': 1 - m.available / m.total}


def gpu_status():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU. Choose an A100, H100 or G4 runtime.')
    free, total = torch.cuda.mem_get_info(0)
    return {'name': torch.cuda.get_device_name(0), 'capability': '.'.join(map(str, torch.cuda.get_device_capability(0))),
            'total_gib': total / GIB, 'free_gib': free / GIB, 'bf16': torch.cuda.is_bf16_supported()}


def choose_profile(requested='auto'):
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


def check_resources(profile, disk_gib=4):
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


def select_files(kind, names, extra=()):
    """Files of one model; `extra` names more files the caller needs, such as the processor files of the vLLM engine."""
    required = REQUIRED_FILES[kind] | set(extra)
    chosen = sorted(n for n in names if n in required or (kind == 'generator' and WEIGHT_SHARD.fullmatch(n)))
    if required - set(chosen):
        raise ValueError(f'{kind} repository lacks {sorted(required - set(chosen))}')
    if kind == 'generator' and not any(WEIGHT_SHARD.fullmatch(n) for n in chosen):
        raise ValueError('Generator repository has no weight shards')
    return chosen


def plan_resource(kind, repo, revision, extra=()):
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


def local_folder(plan):
    return MODELS_DIR / plan['repo'].replace('/', '--') / plan['revision']


def download_resource(plan):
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


def verify_resource(plan):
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


def split_reasoning(text, thinking):
    """Separate hidden reasoning from the answer. Reasoning that never closes yields no answer."""
    if '</think>' in text:
        reasoning, _, answer = text.rpartition('</think>')
        return reasoning.replace('<think>', '').strip(), answer.strip(), True
    if thinking or text.lstrip().startswith('<think>'):
        return text.replace('<think>', '').strip(), '', False
    return '', text.strip(), True


def length_order(texts):
    """Indices of `texts` from shortest to longest, so a batch pads to nearly its own longest text."""
    return sorted(range(len(texts)), key=lambda i: len(texts[i]))


def restore_order(values, order):
    """Values computed in `order` (a list or an array of rows), listed again in the order of the original texts."""
    position = sorted(range(len(order)), key=order.__getitem__)
    return values[position] if hasattr(values, 'shape') else [values[i] for i in position]


class ResourceWatch:
    """Background monitor that asks generation to stop on memory pressure, a stop file or a time budget."""

    def __init__(self, stop_file, seconds):
        self.stop_file, self.seconds = Path(stop_file), seconds
        self.reason = None
        self.done = threading.Event()

    def __enter__(self):
        import torch
        started = time.monotonic()

        def watch():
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

    def __exit__(self, *args):
        self.done.set()
        self.thread.join(timeout=3)


class Qwen:
    def __init__(self, path, profile, stop_file):
        self.resources = check_resources(profile)
        import torch
        import transformers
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

    def prompt(self, messages, reasoning='off'):
        options = {'enable_thinking': reasoning != 'off'}
        if reasoning != 'off':
            options['reasoning_effort'] = reasoning
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **options)

    def count_tokens(self, messages, reasoning='off'):
        return len(self.tokenizer(self.prompt(messages, reasoning), add_special_tokens=False)['input_ids'])

    def generate(self, messages, reasoning='off', max_new_tokens=None, input_budget=INPUT_BUDGET):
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
            torch.manual_seed(0)
        inputs = {k: v.to('cuda:0') for k, v in inputs.items()}
        torch.cuda.reset_peak_memory_stats()
        start, first = time.perf_counter(), [None]
        with ResourceWatch(self.stop_file, 120 + max_new_tokens / 4) as watch:
            class Stop(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    if first[0] is None:
                        first[0] = time.perf_counter() - start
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
                'input_tokens': count, 'output_tokens': len(tokens),
                'stop_reason': 'eos' if finished else 'output_token_limit', 'complete': finished and closed,
                'seconds': seconds, 'first_token_seconds': first[0],
                'tokens_per_second': len(tokens) / seconds if seconds else None,
                'peak_gpu_gib': torch.cuda.max_memory_allocated() / GIB}


class E5:
    """multilingual-e5-base with mean pooling, matching the frozen passage index. colab=False runs it from a local
    cache, which embeds the windows of a new corpus release (colab/build_corpus.py)."""

    def __init__(self, path, device=None, colab=True):
        if colab:
            require_colab()
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self.model = AutoModel.from_pretrained(path, dtype=torch.float32, local_files_only=True,
                                               trust_remote_code=False).to(self.device).eval()
        self.model.requires_grad_(False)
        if self.model.config.hidden_size != 768:
            raise ValueError('Expected multilingual-e5-base with 768 dimensions')

    def _encode(self, texts, prefix, batch_size=32):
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

    def query_fits(self, text):
        """Whether a query fits the 512-token window; queries are refused rather than truncated."""
        return len(self.tokenizer('query: ' + text, return_token_type_ids=False)['input_ids']) <= 512

    def encode_query(self, text):
        return self._encode([text], 'query: ')[0]

    def encode_passages(self, texts):
        return self._encode(list(texts), 'passage: ')


class Reranker:
    """bge-reranker-v2-m3 cross-encoder: one relevance logit per (query, passage) pair, in float16 on GPU.

    Pairs longer than RERANK_TOKENS are truncated from the passage end, as the model card does (max_length 512);
    the score only orders passages, it is not evidence.
    """
    RERANK_TOKENS = 512

    def __init__(self, path, device=None, colab=True):
        if colab:
            require_colab()
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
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

    def scores(self, query, passages, batch_size=16):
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
    """mDeBERTa XNLI verifier on GPU in float32, with the label order and padding checks of development.

    colab=False lets the offline benchmark (colab/benchmark.py) score on CPU from an already cached model.
    """

    def __init__(self, path, device=None, colab=True):
        if colab:
            require_colab()
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True, trust_remote_code=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=torch.float32).to(self.device).eval()
        self.model.requires_grad_(False)
        if tuple(self.model.config.id2label[i].lower() for i in range(3)) != nli.LABELS:
            raise ValueError('Unexpected NLI label order')

    def count(self, premise, hypothesis):
        # verbose=False: counting a pair over 512 tokens is the point here, not an error to warn about.
        return len(self.tokenizer(premise, hypothesis, truncation=False, verbose=False)['input_ids'])

    def probabilities(self, pairs, batch_size=32):
        torch, result = self.torch, []
        # Pairs of similar length share a batch, so padding wastes less compute. The padding contract below keeps
        # each score unchanged, and the scores come back in the order of `pairs`.
        order = length_order([p + h for p, h in pairs])
        for start in range(0, len(order), batch_size):
            batch = [pairs[i] for i in order[start:start + batch_size]]
            encoded = self.tokenizer([p for p, _ in batch], [h for _, h in batch], padding=True, truncation=False,
                                     return_tensors='pt')
            if encoded['input_ids'].shape[1] > nli.MAX_PAIR_TOKENS:
                raise ValueError('NLI pair exceeds 512 tokens; truncation refused')
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            with torch.inference_mode():
                logits = self.model(**encoded).logits.float()
            if not torch.isfinite(logits).all():
                raise ValueError('Non-finite NLI logits')
            result.extend(torch.softmax(logits, dim=-1).cpu().tolist())
        return restore_order(result, order)

    def check_padding_contract(self):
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

    def __init__(self, path, device=None, colab=True):
        if colab:
            require_colab()
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        # The pinned revision ships pytorch_model.bin only; transformers reads it with torch.load(weights_only=True).
        self.model = AutoModelForSeq2SeqLM.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                                           use_safetensors=False, dtype=torch.float32).to(self.device).eval()
        self.model.requires_grad_(False)
        self.label_tokens = self.tokenizer.convert_ids_to_tokens(list(checker.LABEL_TOKENS))
        # SentencePiece writes the word boundary as U+2581: the labels are the bare boundary and the digit 1.
        if self.label_tokens != [chr(0x2581), chr(0x2581) + '1'] or self.model.config.decoder_start_token_id != 0:
            raise ValueError('Unexpected MiniCheck vocabulary')

    def _input(self, chunk, claim):
        return checker.PREFIX + chunk + self.tokenizer.eos_token + claim

    def support(self, pairs, batch_size=16):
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

    def check_padding_contract(self):
        short = ('The library opens at 8 a.m.', 'The library opens at 8 in the morning.')
        long = ('Visitors must show a valid membership card to enter reading room B on weekdays and weekends, and '
                'children under twelve must be accompanied by an adult at all times.', 'Reading room B needs a card.')
        alone = self.support([short])[0]
        padded = self.support([short, long])[0]
        difference = abs(alone - padded)
        return {'padding_invariance': difference <= 1e-4, 'max_abs_difference': difference}
