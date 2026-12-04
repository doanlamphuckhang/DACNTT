"""Profile and hygiene audit of the accepted corpus release: documents, chunks, words, exclusions, and index windows.

Reads only the files data/corpus.json names, so the numbers of a report are the numbers of the release on disk.
"""
from collections import Counter
import json
from pathlib import Path
import re
import statistics
import sys

from dacntt.config import load_experiment_config
from dacntt.corpus.inventory import source_family
from dacntt.corpus.io import read_jsonl

# Run record of the frozen index named in configs/experiment.json.
INDEX_RUN = f"{load_experiment_config()['corpus']['index_dir']}/run.json"

# Deterministic HTML CTA / navigation / clinical-trials boilerplate patterns observed in web pages.
BOILERPLATE_CTA = re.compile(
    r'^(?:in this section:?|calculate your bmi with this online tool\.?)$'
    r'|^(?:track your .+? worksheet|learn (?:basic facts about|about the dash)|get (?:heart-healthy )?tips (?:to help|on how to talk))'
    r'|\bconducts and supports clinical trials in many diseases and conditions\b',
    re.I,
)
DANGLING_LEAD_IN = re.compile(r'\b(?:including|such as|follows)\s*$', re.I)


def is_boilerplate_cta(text: str) -> bool:
    """Return True when `text` is a short web navigation/CTA stub, clinical-trials blurb, or dangling lead-in."""
    clean = ' '.join(text.split()).strip()
    if not clean:
        return True
    if BOILERPLATE_CTA.search(clean):
        return True
    return len(clean.split()) <= 12 and bool(DANGLING_LEAD_IN.search(clean))


def find_duplicate_chunks(chunks: list[dict]) -> list[dict]:
    """Identify groups of chunks whose whitespace- and case-normalized text is identical."""
    grouped: dict[str, list[dict]] = {}
    for chunk in chunks:
        key = ' '.join(chunk['text'].split()).casefold()
        grouped.setdefault(key, []).append(chunk)
    return [
        {
            'count': len(items),
            'chunk_ids': [c['chunk_id'] for c in items],
            'document_ids': [c['document_id'] for c in items],
            'word_count': items[0]['word_count'],
            'preview': items[0]['text'][:100],
        }
        for items in grouped.values()
        if len(items) > 1
    ]


def audit_chunk_hygiene(chunks: list[dict], short_threshold: int = 40) -> dict:
    """Run deterministic data-quality hygiene checks on a corpus chunk list."""
    duplicates = find_duplicate_chunks(chunks)
    boilerplate = [
        {'chunk_id': c['chunk_id'], 'document_id': c['document_id'], 'word_count': c['word_count'], 'text': c['text']}
        for c in chunks
        if is_boilerplate_cta(c['text'])
    ]
    short_chunks = [c['chunk_id'] for c in chunks if c['word_count'] < short_threshold]
    replacement_chars = [c['chunk_id'] for c in chunks if '\ufffd' in c['text']]
    pua_glyphs = [c['chunk_id'] for c in chunks if any(0xE000 <= ord(ch) <= 0xF8FF for ch in c['text'])]
    return {
        'total_chunks': len(chunks),
        'exact_duplicate_groups': len(duplicates),
        'duplicates': duplicates,
        'boilerplate_cta_count': len(boilerplate),
        'boilerplate_cta': boilerplate,
        'short_chunks_under_threshold': len(short_chunks),
        'unicode_replacement_chars': len(replacement_chars),
        'pua_glyph_chunks': len(pua_glyphs),
    }


def words_summary(counts: list[int]) -> dict[str, float | int]:
    """Mean, median, extremes and total of a list of word counts."""
    return {
        'mean': round(statistics.mean(counts), 1),
        'median': statistics.median(counts),
        'min': min(counts),
        'max': max(counts),
        'total': sum(counts),
    }


def profile(root: str | Path, index_run: str = INDEX_RUN) -> dict:
    """Counts of the release `data/corpus.json` names: by publisher and language, chunk length, how each chunk was
    built, which source parts were left out and why, and the windows of the index."""
    root = Path(root)
    manifest = json.loads((root / 'data/corpus.json').read_text(encoding='utf-8'))
    release = root / 'data/chunks' / manifest['run_id']
    chunks = read_jsonl(release / 'chunks.jsonl')
    documents = read_jsonl(root / manifest['documents']['path'])
    excluded = read_jsonl(release / 'excluded_source_parts.jsonl')
    family = {d['document_id']: source_family(d['document_id']) for d in documents}
    run = json.loads((root / index_run).read_text(encoding='utf-8'))
    return {
        'release': manifest['run_id'], 'documents': len(documents), 'chunks': len(chunks),
        'documents_by_family': dict(Counter(family.values())),
        'documents_by_extraction': dict(Counter(d['extraction']['method'] for d in documents)),
        'chunks_by_family': dict(Counter(family[c['document_id']] for c in chunks)),
        'chunks_by_language': dict(Counter(c['language'] for c in chunks)),
        'chunks_by_method': dict(Counter(c['review_method'] for c in chunks)),
        'words': words_summary([c['word_count'] for c in chunks]),
        'excluded_parts': len(excluded), 'excluded_by_reason': dict(Counter(p['reason'] for p in excluded)),
        'windows': {'reused': run['reused_windows'], 'new': run['new_embedding_inputs'],
                    'end_reasons': run['end_reasons'], 'tokens': run['window_tokens']},
    }


if __name__ == '__main__':
    sys.stdout.write(json.dumps(profile(Path(__file__).resolve().parents[3]), ensure_ascii=False, indent=1) + '\n')
