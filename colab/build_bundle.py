"""Build the Colab upload ZIP and its two notebooks from an explicit file list. No model weights or credentials."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'src'))
from core import INDEX_DIR, digest, json_bytes, project_relative, read_json, read_rows, safe_relative
from runtime import CHECKER, EMBEDDER, GENERATOR, PINS, VERIFIER
from claim_gate import VERSION

SRC_MODULES = ('answer_checks', 'answer_guard', 'benchmark_metrics', 'bm25_retrieval', 'claim_gate', 'corpus_pipeline',
               'evaluation_metrics', 'evidence_units', 'multilingual_retrieval', 'nli_verifier', 'pdf_ingestion',
               'scoped_retrieval', 'support_checker')
COLAB_MODULES = ('baselines', 'benchmark', 'core', 'data_audit', 'demo', 'evaluate', 'figures', 'new_cases', 'runtime',
                 'safety_eval', 'serving', 'session', 'verify')
MANIFEST_FOLDERS = ('data/derived/vn_moh_guideline_t2dm_2020', INDEX_DIR)
SUITES = ('t2dm_30_v1', 't2dm_heldout30_v1', 't2dm_test_v1', 't2dm_multi_v1', 'cm_test_v1')
MAX_BYTES = 96 * 1024**2
FIXED_TIME = (2026, 1, 1, 0, 0, 0)


def jsonl_bytes(values):
    return ''.join(json.dumps(v, ensure_ascii=False) + '\n' for v in values).encode('utf-8')


def collect(root):
    files = {}

    def add(name, expected=None):
        safe_relative(name)
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Missing regular file: {name}')
        content = path.read_bytes()
        if expected and hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f'Checksum mismatch: {name}')
        files[name] = content

    for module in SRC_MODULES:
        add(f'src/{module}.py')
    for module in COLAB_MODULES:
        add(f'colab/{module}.py')
    corpus = read_json(root / 'data/corpus.json')
    add('data/corpus.json')
    add(f"data/chunks/{corpus['run_id']}/audit.json", corpus['audit_sha256'])
    for ref in corpus['artifacts'].values():
        add(project_relative(ref['path']), ref['sha256'])
    documents = project_relative(corpus['documents']['path'])
    add(documents, corpus['documents']['sha256'])
    for doc in read_rows(root / documents):
        raw = project_relative(doc['raw_path'])
        add(raw, doc['raw_sha256'])
        add(raw + '.receipt.json')
    for folder in MANIFEST_FOLDERS:
        add(f'{folder}/manifest.json')
        for name, ref in read_json(root / folder / 'manifest.json')['files'].items():
            add(f'{folder}/{name}', ref['sha256'])
    for suite in SUITES:
        add(f'data/evaluation/{suite}/gold.jsonl')
        add(f'data/evaluation/{suite}/questions.jsonl')
    from new_cases import create
    cases = create(root)
    files['inputs/new20.gold.jsonl'] = jsonl_bytes(cases)
    files['inputs/new20.questions.jsonl'] = jsonl_bytes({'id': c['id'], 'question': c['question']} for c in cases)
    return files


def build(output, replace=False, source=False):
    output = Path(output).resolve()
    if output.exists() and not replace:
        raise FileExistsError(f'{output} exists; pass --replace to rebuild')
    files = collect(ROOT)
    if source:
        # A runnable source ZIP for the notebook's build step, including offline tests and documentation.
        extras = ['.gitignore', 'configs/ingestion.json', 'colab/build_bundle.py', 'colab/make_notebook.py',
                  'colab/build_corpus.py', 'src/corpus_release.py', 'colab/test_colab.py', 'colab/README.md',
                  'colab/PAPERS.md']
        extras += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / 'tests').glob('*.py'))]
        extras += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / 'data/sources').glob('*.jsonl'))]
        for name in extras:
            path = ROOT / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f'Missing regular source file: {name}')
            files[name] = path.read_bytes()
    embedding_revision = read_json(ROOT / INDEX_DIR / 'index.json')['model_revision']
    if embedding_revision != EMBEDDER['revision']:
        raise ValueError('The frozen index was built with a different E5 revision')
    if sum(len(b) for b in files.values()) > MAX_BYTES:
        raise ValueError('Bundle exceeds the size limit')
    manifest = {'schema': 2, 'gate_version': VERSION, 'built_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                'generator': GENERATOR, 'embedder': EMBEDDER, 'verifier': VERIFIER, 'checker': CHECKER, 'packages': PINS,
                'files': {n: {'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()} for n, b in sorted(files.items())}}
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + '.partial')
    with zipfile.ZipFile(partial, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, content in [*sorted(files.items()), ('bundle_manifest.json', json_bytes(manifest))]:
            info = zipfile.ZipInfo(name, date_time=FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, content)
    partial.replace(output)
    return {'archive': output.name, 'sha256': digest(output), 'bytes': output.stat().st_size, 'files': len(files) + 1}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='keep the ZIP here; by default it is built only as a check, '
                                                    'since the notebooks build their own bundle on Colab')
    parser.add_argument('--notebook', type=Path, default=HERE / 'dist/DACNTT_Colab.ipynb')
    parser.add_argument('--benchmark-notebook', type=Path, default=HERE / 'dist/DACNTT_Benchmark.ipynb')
    parser.add_argument('--baselines-notebook', type=Path, default=HERE / 'dist/DACNTT_Baselines.ipynb')
    parser.add_argument('--source-output', type=Path, help='write the complete runnable DACNTT.zip for My Drive')
    parser.add_argument('--replace', action='store_true')
    args = parser.parse_args()
    if args.source_output:
        source_receipt = build(args.source_output, args.replace, source=True)
    if args.output:
        receipt = build(args.output, args.replace)
    elif not args.source_output:
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            receipt = build(Path(temp) / 'dacntt_colab.zip')
    else:
        receipt = source_receipt
    from make_notebook import make, make_baselines, make_benchmark
    make(args.notebook, args.replace)
    make_benchmark(args.benchmark_notebook, args.replace)
    make_baselines(args.baselines_notebook, args.replace)
    print(json.dumps({**receipt, 'notebooks': [args.notebook.name, args.benchmark_notebook.name,
                                               args.baselines_notebook.name]}, indent=2))
