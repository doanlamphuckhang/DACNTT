"""Raw data stage: every file of data/raw checked against the source manifest and its download receipt.

The download keeps a receipt next to each file (URL, final URL, time, SHA-256, size, content type). The inventory
recomputes the checks the extraction repeats for one file at a time, for the whole folder at once, and lists what does
not belong: a file no source names, a source without a file, a receipt without a file. No network, no models.

    python -m dacntt.corpus.inventory   # writes a JSON summary to standard output
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import sys
from typing import Any
from urllib.parse import urlsplit

from dacntt.corpus.io import digest, read_jsonl

MANIFEST = 'data/sources/source_candidates.jsonl'
RAW_DIR = 'data/raw'
RECEIPT_SUFFIX = '.receipt.json'


def source_family(document_id: str) -> str:
    """Publisher group of a document ID: nhlbi, niddk or vn_moh."""
    prefix = document_id.split('_', 1)[0]
    return 'vn_moh' if prefix == 'vn' else prefix


def check_source(root: str | Path, source: Mapping[str, Any]) -> dict[str, Any]:
    """Record of one source: its file and receipt, and the first check that fails (None when all pass)."""
    path = Path(root) / source['raw_path']
    receipt_file = Path(str(path) + RECEIPT_SUFFIX)
    record = {'document_id': source['document_id'], 'family': source_family(source['document_id']),
              'language': source['language'], 'kind': path.suffix.lstrip('.'),
              'host': urlsplit(source['content_url']).hostname, 'bytes': None, 'retrieved_at': None, 'problem': None}
    if not path.is_file():
        record['problem'] = 'raw_file_missing'
    elif not receipt_file.is_file():
        record['problem'] = 'receipt_missing'
    else:
        receipt = json.loads(receipt_file.read_text(encoding='utf-8'))
        record.update(bytes=path.stat().st_size, retrieved_at=receipt['retrieved_at'])
        if path.stat().st_size != receipt['size_bytes']:
            record['problem'] = 'size_differs_from_receipt'
        elif digest(path.read_bytes()) != receipt['sha256']:
            record['problem'] = 'hash_differs_from_receipt'
        elif receipt['requested_url'] != source['content_url']:
            record['problem'] = 'url_differs_from_manifest'
    return record


def orphan_files(root: str | Path, sources: Sequence[Mapping[str, Any]]) -> list[str]:
    """Files of data/raw that no source names, receipts included."""
    named = {Path(s['raw_path']).name for s in sources}
    named |= {name + RECEIPT_SUFFIX for name in named}
    folder = Path(root) / RAW_DIR
    return sorted(p.name for p in folder.iterdir() if p.is_file() and p.name not in named and p.name != '.gitkeep')


def inventory(root: str | Path, manifest: str | Path = MANIFEST) -> dict[str, Any]:
    """Records of every source of the manifest, the orphan files, and a summary by publisher, kind and language."""
    sources = read_jsonl(Path(root) / manifest)
    records = [check_source(root, s) for s in sources]
    orphans = orphan_files(root, sources)
    checked = [r for r in records if r['bytes'] is not None]
    dates = sorted(r['retrieved_at'][:10] for r in checked)
    summary = {
        'sources': len(records), 'passed': sum(r['problem'] is None for r in records),
        'problems': dict(Counter(r['problem'] for r in records if r['problem'])), 'orphan_files': len(orphans),
        'bytes': sum(r['bytes'] for r in checked),
        'by_family': dict(Counter(r['family'] for r in records)), 'by_kind': dict(Counter(r['kind'] for r in records)),
        'by_language': dict(Counter(r['language'] for r in records)),
        'by_host': dict(Counter(r['host'] for r in records)),
        'bytes_by_kind': {kind: sum(r['bytes'] for r in checked if r['kind'] == kind)
                          for kind in sorted({r['kind'] for r in checked})},
        'retrieved_first': dates[0] if dates else None, 'retrieved_last': dates[-1] if dates else None}
    return {'summary': summary, 'records': records, 'orphans': orphans}


if __name__ == '__main__':
    result = inventory(Path(__file__).resolve().parents[3])
    sys.stdout.write(json.dumps(result['summary'], ensure_ascii=False, indent=1) + '\n')
    sys.exit(0 if result['summary']['passed'] == result['summary']['sources'] and not result['orphans'] else 1)
