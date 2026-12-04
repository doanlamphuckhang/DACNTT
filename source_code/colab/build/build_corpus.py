"""Build the cardiometabolic corpus release and its E5 index on this machine (dacntt.corpus.release).

    python colab/build/build_corpus.py release   # write the release, audit it against the raw sources, accept it
    python colab/build/build_corpus.py index     # E5 windows of the release: kept windows reused, new ones embedded

`release` writes data/chunks/<release>, data/normalized/<release>, the release audit and data/corpus.json; the
previous manifest is copied to data/recovery first. It stops before accepting anything when a chunk fails the source
audit, a gold evidence chunk of an evaluation suite is missing, or a strict-absence question of a suite finds its
key term in the new corpus. `index` reuses the vectors of every window whose chunk is unchanged and embeds the windows
of new chunks with the cached multilingual-e5-base at the frozen revision.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

from dacntt.core import INDEX_DIR, atomic_json, digest, read_json, read_rows  # noqa: E402
from dacntt.corpus import release as corpus_release  # noqa: E402
from dacntt.corpus.windows import WINDOW_TOKENS, windows_of  # noqa: E402

BASE_INDEX = 'data/index/e5_sentence_windows_v3'
SUITES = ('diabetes_dev_30', 'diabetes_heldout_30', 'diabetes_test_72', 'diabetes_multi_evidence_old_20', 'multi_evidence_60', 'hypertension_lipid_test_67')
OPTIONAL_SUITES = ('scale_tier2_1118',)   # Tier 2, checked when it has been frozen


def gold_checks(
    root: Path,
    chunks: Sequence[Mapping[str, Any]],
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str, int]]]:
    """Evidence chunks every suite cites, and the strict-absence key terms that must still find no chunk."""
    ids = {c['chunk_id'] for c in chunks}
    missing, found = [], []
    text = [c['text'] for c in chunks]
    for suite in (*SUITES, *(s for s in OPTIONAL_SUITES if (root / 'data/evaluation' / s).is_dir())):
        for case in read_rows(root / 'data/evaluation' / suite / 'gold.jsonl'):
            for evidence in case.get('evidence') or []:
                if evidence['chunk_id'] not in ids:
                    missing.append((suite, case['id'], evidence['chunk_id']))
            check = case.get('absence_check')
            if check:
                hits = [t for t in text if re.search(check['pattern'], t, re.I)]
                if hits:
                    found.append((suite, case['id'], check['pattern'], len(hits)))
    return missing, found


def release(root: Path) -> dict[str, Any]:
    from colab.build import data_audit
    config = json.loads((root / 'configs/ingestion.json').read_text(encoding='utf-8-sig'))
    built = corpus_release.build_release(root, config)
    missing, found = gold_checks(root, built['chunks'])
    if missing or found:
        raise SystemExit(json.dumps({'gold_evidence_missing': missing, 'absence_terms_found': found},
                                    ensure_ascii=False, indent=1))
    written = corpus_release.write_release(root, built)
    folder = written['folder']
    source = data_audit.audit(root, root / 'outputs/corpus_release_audit', chunks=built['chunks'], release=folder)
    if source['status'] != 'PASS_SOURCE_INTEGRITY' or source['verified_chunks'] != len(built['chunks']):
        raise SystemExit(json.dumps({'source_audit': source['status'], 'issues': source['issues'][:20]},
                                    ensure_ascii=False, indent=1))
    summary = read_json(folder / 'summary.json')
    report = {'status': 'PASS', 'schema_version': 2, 'run_id': corpus_release.RELEASE,
              'base_release': corpus_release.BASE_RELEASE, 'reviewed_original_chunks': summary['original_quarantine'],
              'output_chunks': len(built['chunks']), 'base_chunks_kept': built['base_chunks_kept'],
              'added_chunks': built['added_chunks'], 'dropped_documents': built['dropped_documents'],
              'decisions': summary['decisions'], 'excluded_new_parts': summary['excluded_new_parts'],
              'source_checks': source['source_checks'], 'html_block_checks': source['html_blocks_checked'],
              'pdf_region_checks': source['pdf_regions_checked'], 'gold_evidence_missing': 0,
              'absence_terms_found': 0, 'clinical_currency_verified': False, 'artifacts': written['artifacts'],
              'built_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    atomic_json(folder / 'audit.json', report)
    manifest = {'schema_version': 2, 'run_id': corpus_release.RELEASE, 'status': 'source_reviewed_local_research',
                'base_manifest': f'data/chunks/{corpus_release.BASE_RELEASE}/manifest.json',
                'summary': f'data/chunks/{corpus_release.RELEASE}/summary.json',
                'audit': f'data/chunks/{corpus_release.RELEASE}/audit.json', 'audit_sha256': digest(folder / 'audit.json'),
                'artifacts': written['artifacts'],
                'documents': corpus_release.artifact(root, written['normalized']), 'clinical_currency_verified': False}
    atomic_json(folder / 'manifest.json', manifest)
    backup = root / 'data/recovery' / f"corpus-{read_json(root / 'data/corpus.json')['run_id']}.json"
    backup.parent.mkdir(parents=True, exist_ok=True)
    if not backup.exists():
        shutil.copyfile(root / 'data/corpus.json', backup)
    atomic_json(root / 'data/corpus.json', manifest)
    return report


def index(root: Path) -> dict[str, Any]:
    import glob
    import os
    import numpy as np
    from colab.runtime.runtime import E5, EMBEDDER
    chunks = {c['chunk_id']: c for c in read_rows(root / 'data/chunks' / read_json(root / 'data/corpus.json')['run_id']
                                                  / 'chunks.jsonl')}
    base = root / BASE_INDEX
    old = read_rows(base / 'sentence_windows.windows.jsonl')
    vectors = np.load(base / 'sentence_windows.vectors.npy', allow_pickle=False)
    keep = [i for i, w in enumerate(old) if w['chunk_id'] in chunks]
    covered = {old[i]['chunk_id'] for i in keep}
    snapshot = glob.glob(os.path.expanduser(
        f"~/.cache/huggingface/hub/models--intfloat--multilingual-e5-base/snapshots/{EMBEDDER['revision']}"))
    if not snapshot:
        raise SystemExit('multilingual-e5-base at the frozen revision is not in the local cache')
    encoder = E5(snapshot[0], device='cpu', colab=False)
    count = lambda text: len(encoder.tokenizer('passage: ' + text, return_token_type_ids=False)['input_ids'])
    added = [w for cid, c in chunks.items() if cid not in covered for w in windows_of(c, count)]
    started = time.perf_counter()
    new_vectors = encoder.encode_passages([w['embedding_text'] for w in added]) if added else np.zeros((0, 768))
    windows = [old[i] for i in keep] + added
    matrix = np.concatenate([vectors[keep], np.asarray(new_vectors, dtype='float32')]).astype('float32')
    if set(w['chunk_id'] for w in windows) != set(chunks):
        raise SystemExit('Some chunk has no window')
    folder = root / INDEX_DIR
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / 'sentence_windows.windows.jsonl').open('x', encoding='utf-8', newline='\n') as stream:
        for window in windows:
            stream.write(json.dumps(window, ensure_ascii=False) + '\n')
    with (folder / 'sentence_windows.vectors.npy').open('xb') as stream:
        np.save(stream, matrix, allow_pickle=False)
    names = ('sentence_windows.windows.jsonl', 'sentence_windows.vectors.npy')
    run = {'status': 'COMPLETE', 'inference_complete': True, 'training': False, 'base_index': BASE_INDEX,
           'reused_windows': len(keep), 'new_embedding_inputs': len(added), 'dropped_windows': len(old) - len(keep),
           'window_tokens': WINDOW_TOKENS, 'seconds': round(time.perf_counter() - started, 1),
           'end_reasons': dict(Counter(w['end_reason'] for w in windows)),
           'artifact_sha256': {name: digest(folder / name) for name in names}}
    atomic_json(folder / 'run.json', run)
    base_index = read_json(base / 'index.json')
    atomic_json(folder / 'index.json', {
        'schema_version': 1, 'status': 'release_extension', 'method': base_index['method'],
        'corpus_manifest': 'data/corpus.json', 'corpus_manifest_sha256': digest(root / 'data/corpus.json'),
        'run': f'{INDEX_DIR}/run.json', 'run_sha256': digest(folder / 'run.json'),
        'model_revision': base_index['model_revision'], 'reader_unit': base_index['reader_unit'], 'heldout': False,
        'generation_run': False})
    files = {name: {'bytes': (folder / name).stat().st_size, 'sha256': digest(folder / name)}
             for name in ('index.json', 'run.json', *names)}
    atomic_json(folder / 'manifest.json', {'embedding_repo': EMBEDDER['repo'], 'embedding_revision': EMBEDDER['revision'],
                                           'files': files})
    return run


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else ''
    if stage not in {'release', 'index'}:
        raise SystemExit(__doc__)
    result = release(ROOT) if stage == 'release' else index(ROOT)
    sys.stdout.write(json.dumps({k: v for k, v in result.items() if k != 'artifacts'}, ensure_ascii=False, indent=1)
                     + '\n')
