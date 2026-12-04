"""Build the Colab upload ZIP, the demo notebook and the three benchmark notebooks from an explicit file list. No
model weights or credentials."""
from __future__ import annotations

import argparse
from collections.abc import Iterable
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NOTEBOOKS = HERE.parent / 'notebook'
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
from dacntt.core import INDEX_DIR, digest, json_bytes, project_relative, read_json, read_rows, safe_relative
from colab.runtime.runtime import CHECKER, EMBEDDER, GENERATOR, PINS, SUPPORT, VERIFIER
from dacntt.verification.gate import VERSION

SRC_PACKAGE = 'src/dacntt'
RUNTIME_CONFIGS = ('configs/domain_lexicon.json', 'configs/experiment.json', 'configs/prompts.json',
                   'configs/source_labels.json')
COLAB_FILES = (
    'build/data_audit.py',
    'runtime/demo.py', 'runtime/runtime.py', 'runtime/serving.py',
    'benchmark/benchmark.py', 'benchmark/evaluate.py', 'benchmark/new_cases.py', 'benchmark/safety_eval.py',
    'tier2/disease_coverage.py', 'tier2/scale_suite.py',
    'scoring/figures.py', 'scoring/judges.py',
)
MANIFEST_FOLDERS = ('data/derived/vn_moh_guideline_t2dm_2020', INDEX_DIR)
SUITES = ('diabetes_dev_30', 'diabetes_heldout_30', 'diabetes_test_72', 'diabetes_multi_evidence_old_20', 'multi_evidence_60', 'hypertension_lipid_test_67',
          'reasoning_hard_24')
# Tier 2 exists once its audit has passed (colab/tier2/scale_suite.py freeze); it is packed when present.
OPTIONAL_SUITES = ('scale_tier2_1118',)
MAX_BYTES = 96 * 1024**2
FIXED_TIME = (2026, 1, 1, 0, 0, 0)


def jsonl_bytes(values: Iterable[Any]) -> bytes:
    return ''.join(json.dumps(v, ensure_ascii=False) + '\n' for v in values).encode('utf-8')


def collect(root: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}

    def add(name: str, expected: str | None = None) -> None:
        safe_relative(name)
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Missing regular file: {name}')
        content = path.read_bytes()
        if expected and hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f'Checksum mismatch: {name}')
        files[name] = content

    for path in sorted((root / SRC_PACKAGE).rglob('*.py')):
        if '__pycache__' not in path.parts:
            add(path.relative_to(root).as_posix())
    for cfg in RUNTIME_CONFIGS:
        add(cfg)
    for name in COLAB_FILES:
        add(f'colab/{name}')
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
    for suite in (*SUITES, *(s for s in OPTIONAL_SUITES if (root / 'data/evaluation' / s).is_dir())):
        add(f'data/evaluation/{suite}/gold.jsonl')
        add(f'data/evaluation/{suite}/questions.jsonl')
    from colab.benchmark.new_cases import create
    cases = create(root)
    files['inputs/new20.gold.jsonl'] = jsonl_bytes(cases)
    files['inputs/new20.questions.jsonl'] = jsonl_bytes({'id': c['id'], 'question': c['question']} for c in cases)
    return files


def build(output: str | Path, replace: bool = False, source: bool = False) -> dict[str, Any]:
    output = Path(output).resolve()
    if output.exists() and not replace:
        raise FileExistsError(f'{output} exists; pass --replace to rebuild')
    files = collect(ROOT)
    if source:
        # A runnable source ZIP for the notebook's build step, including offline tests.
        extras = ['pyproject.toml', 'README.md', 'configs/ingestion.json',
                  'colab/build/build_bundle.py', 'colab/build/make_notebook.py', 'colab/build/build_corpus.py']
        if (ROOT / '.gitignore').is_file():
            extras.append('.gitignore')
        extras += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / 'tests').glob('*.py'))]
        extras += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / 'data/sources').glob('*.jsonl'))]
        # Files only the offline tests read: the reviewed base chunks and every file a suite's manifest lists.
        extras.append('data/chunks/review356_v4/chunks.jsonl')
        extras += [p.relative_to(ROOT).as_posix() for suite in (*SUITES, *OPTIONAL_SUITES)
                   for p in sorted((ROOT / 'data/evaluation' / suite).glob('*')) if p.is_file()]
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
                'generator': GENERATOR, 'embedder': EMBEDDER, 'verifier': VERIFIER, 'support': SUPPORT, 'checker': CHECKER,
                'packages': PINS,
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
    parser.add_argument('--notebook', type=Path, default=NOTEBOOKS / '00_DACNTT_Demo.ipynb')
    parser.add_argument('--benchmark-folder', type=Path, default=NOTEBOOKS,
                        help='folder of the three benchmark notebooks 01, 02 and 03')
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
    from colab.build.make_notebook import make, make_batches
    make(args.notebook, args.replace)
    batches = make_batches(args.benchmark_folder, args.replace)
    print(json.dumps({**receipt, 'notebooks': [args.notebook.name, *(p.name for p in batches)]}, indent=2))
