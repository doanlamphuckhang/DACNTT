"""Recheck the existing reviewed release against source bytes; never auto-invent repairs."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
import hashlib
import json
import re
import sys
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from dacntt.core import atomic_json, digest, load_corpus, project_relative, read_json, read_rows
from dacntt.corpus.pipeline import DOM, Node, normalize

DERIVED_DIR = 'data/derived/vn_moh_guideline_t2dm_2020'


def portable_path(root: str | Path, historical: str | Path) -> Path:
    path = Path(root) / project_relative(historical)
    if not path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError('Source path outside bundle')
    return path


def resolve_selector(root: Node, selector: str) -> Node:
    node = root
    for part in selector.split(' > '):
        m = re.fullmatch(r'([\w-]+):nth-of-type\((\d+)\)', part)
        if not m:
            raise ValueError('Invalid recorded CSS selector')
        tag, index = m.group(1), int(m.group(2))
        node = [c for c in node.children if isinstance(c, Node) and c.tag == tag][index - 1]
    return node


def release_folder(root: str | Path) -> Path:
    """Folder of the corpus release that data/corpus.json names."""
    return Path(root) / 'data/chunks' / read_json(Path(root) / 'data/corpus.json')['run_id']


def _audit_source_documents(
    root: Path,
    docs: Mapping[str, Mapping[str, Any]],
    pymupdf: Any,
) -> tuple[dict[str, Node], int, int]:
    """Verify raw source digests, normalized assembly, HTML selectors, and PDF text regions."""
    doms, html_checks, region_checks = {}, 0, 0
    for key, doc in docs.items():
        raw = portable_path(root, doc['raw_path'])
        if digest(raw) != doc['raw_sha256']:
            raise ValueError(f'Raw source changed: {key}')
        if doc['text'] != '\n\n'.join(b['text'] for b in doc['blocks']):
            raise ValueError('Normalized document assembly mismatch')
        if raw.suffix == '.html':
            receipt = read_json(str(raw) + '.receipt.json')
            dom = DOM()
            dom.feed(raw.read_bytes().decode(receipt['encoding']))
            doms[key] = dom.root
            for block in doc['blocks']:
                node = resolve_selector(dom.root, block['locator']['css_selector'])
                if block['kind'] != 'table' and block['text'] not in normalize(node.text()):
                    raise ValueError(f'HTML source locator mismatch: {key}')
                html_checks += 1
        elif doc['extraction'].get('method') == 'pdf_text_regions':
            # Every region of a PDF source is read again from its page and box.
            with pymupdf.open(raw) as source_pdf:
                for block in doc['blocks']:
                    region = source_pdf[block['locator']['page'] - 1].get_text(
                        clip=pymupdf.Rect(block['locator']['bbox']), sort=True)
                    if normalize(region) != block['text']:
                        raise ValueError(f'PDF region text mismatch: {key}')
                    region_checks += 1
    return doms, html_checks, region_checks


def _reextract_used_tables(
    pdf: Any,
    chunks: Sequence[Mapping[str, Any]],
    tables: Mapping[str, Mapping[str, Any]],
    issues: list[dict[str, Any]],
    counts: Counter[str],
) -> None:
    """Re-extract every PDF table referenced by any chunk and flag mismatches."""
    used_tables = {p['table_id'] for c in chunks for p in c['assembly'] if p['kind'] == 'pdf_cell'}
    for tid in sorted(used_tables):
        table = tables[tid]
        page = pdf[table['page'] - 1]
        candidates = page.find_tables(strategy='lines_strict').tables
        found = [t for t in candidates if max(abs(a - b) for a, b in zip(t.bbox, table['bbox'])) < .02]
        if len(found) != 1 or found[0].extract() != table['rows']:
            issues.append({'kind': 'pdf_table_reextraction_mismatch', 'table_id': tid,
                           'page': table['page'], 'action': 'needs_visual_review'})
        counts['tables_reextracted'] += 1


def _reconstruct_assembly_part(
    p: Mapping[str, Any],
    evidence: Mapping[str, Any],
    docs: Mapping[str, Mapping[str, Any]],
    tables: Mapping[str, Mapping[str, Any]],
    table_path: Path,
    doms: Mapping[str, Node],
    pdf: Any,
    source_pdf: Callable[[str, Any], Any],
    pymupdf: Any,
) -> str:
    """Reconstruct and validate one non-separator assembly part from its raw source."""
    if not all(evidence.get(k) == v for k, v in p.items()):
        raise ValueError('Citation source span differs from assembly')
    source = docs[p['document_id']]
    if evidence['raw_sha256'] != source['raw_sha256']:
        raise ValueError('Citation raw checksum mismatch')
    kind = p['kind']
    if kind == 'document_span':
        a, b = p['start_char'], p['end_char']
        value = source['text'][a:b]
        locators = [block['locator'] for block in source['blocks'] if block['start_char'] < b and block['end_char'] > a]
        if not locators or evidence['locators'] != locators:
            raise ValueError('Recorded source locator mismatch')
    elif kind == 'pdf_cell':
        table = tables[p['table_id']]
        value = normalize(table['rows'][p['row']][p['column']])
        if 'slice_start' in p:
            value = value[p['slice_start']:p['slice_end']]
        if evidence['table_artifact_sha256'] != digest(table_path):
            raise ValueError('Table artifact changed')
        expected = {'page': table['page'], 'bbox': table['bbox'], 'table_id': p['table_id'],
                    'row': p['row'], 'column': p['column']}
        if evidence['locator'] != expected:
            raise ValueError('Wrong table citation row/column')
    elif kind == 'pdf_region':
        value = source_pdf(p['document_id'], pdf)[p['page'] - 1].get_text(
            clip=pymupdf.Rect(p['bbox']), sort=True)
    elif kind == 'html_node':
        value = resolve_selector(doms[p['document_id']], p['css_selector']).text()
    else:
        raise ValueError(f'Unknown assembly type: {kind}')
    value = '\n'.join(normalize(line) for line in value.splitlines()) if p.get('preserve_lines') else normalize(value)
    for old, new in p.get('corrections', {}).items():
        if old not in value:
            raise ValueError('Recorded correction no longer matches source')
        value = value.replace(old, new)
    return value


def _audit_single_chunk(
    c: Mapping[str, Any],
    docs: Mapping[str, Mapping[str, Any]],
    tables: Mapping[str, Mapping[str, Any]],
    table_path: Path,
    doms: Mapping[str, Node],
    pdf: Any,
    source_pdf: Callable[[str, Any], Any],
    pymupdf: Any,
    counts: Counter[str],
    issues: list[dict[str, Any]],
    verified_ids: list[str],
) -> None:
    """Verify source provenance, exact text assembly, checksum, and flags for one chunk."""
    parts, failed = [], False
    doc = docs[c['document_id']]
    if c['raw_sha256'] != doc['raw_sha256'] or urlparse(c['source_url']).scheme not in {'http', 'https'}:
        raise ValueError('Citation source metadata mismatch')
    spans = iter(c['source_spans'])
    for p in c['assembly']:
        counts[p['kind']] += 1
        if p['kind'] == 'separator':
            if p['text'].strip() not in {'', ':', '|', ';', '(', ')'}:
                raise ValueError('Unreviewed separator content')
            parts.append(p['text'])
            continue
        evidence = next(spans)
        parts.append(_reconstruct_assembly_part(p, evidence, docs, tables, table_path, doms, pdf, source_pdf, pymupdf))
    if next(spans, None) is not None:
        raise ValueError('Extra unattached source span')
    if ''.join(parts) != c['text'] or re.search(r'[\uE000-\uF8FF\ufffd]', c['text']):
        issues.append({'kind': 'chunk_assembly_or_glyph_mismatch', 'chunk_id': c['chunk_id'],
                       'action': 'exclude_from_demo_until_reviewed'})
        failed = True
    expected_id = hashlib.sha256(json.dumps({'doc': c['document_id'], 'text': c['text'],
        'assembly': c['assembly']}, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if expected_id != c['chunk_id']:
        raise ValueError('Chunk ID no longer matches its source assembly')
    if c['review_flags']:
        issues.append({'kind': 'unresolved_flags', 'chunk_id': c['chunk_id'], 'flags': c['review_flags']})
        failed = True
    if not failed:
        verified_ids.append(c['chunk_id'])


def audit(
    root: str | Path,
    output: str | Path,
    chunks: Sequence[Mapping[str, Any]] | None = None,
    release: str | Path | None = None,
) -> dict[str, Any]:
    """Check every chunk of a release against the raw sources. The release defaults to the one data/corpus.json
    names, with its accepted chunks; a release being built passes its folder and chunks before it is accepted."""
    import pymupdf
    root, output = Path(root), Path(output)
    release = Path(release) if release is not None else release_folder(root)
    chunks = load_corpus(root) if chunks is None else chunks
    summary = read_json(release / 'summary.json')
    docs = {d['document_id']: d for d in read_rows(portable_path(root, summary['normalized_path']))}
    derived = root / DERIVED_DIR
    table_path = derived / 'tables.jsonl'
    if digest(table_path) != read_json(release / 'review_policy.json')['table_sha256']:
        raise ValueError('Table extraction changed')
    tables = {t['table_id']: t for t in read_rows(table_path)}
    pdf_meta = docs['vn_moh_guideline_t2dm_2020']['extraction']
    pdf_path = derived / 'unicode_repaired.pdf'
    if digest(pdf_path) != pdf_meta['derived_sha256']:
        raise ValueError('Derived PDF changed')
    doms, html_checks, region_checks = _audit_source_documents(root, docs, pymupdf)
    sources = {}

    def source_pdf(document_id: str, default: Any) -> Any:
        """The reviewed guideline is read from its repaired copy; other PDF sources from their raw file."""
        if document_id == 'vn_moh_guideline_t2dm_2020':
            return default
        if document_id not in sources:
            sources[document_id] = pymupdf.open(portable_path(root, docs[document_id]['raw_path']))
        return sources[document_id]
    issues, counts, verified_ids = [], Counter(), []
    with pymupdf.open(pdf_path) as pdf:
        _reextract_used_tables(pdf, chunks, tables, issues, counts)
        for c in chunks:
            _audit_single_chunk(c, docs, tables, table_path, doms, pdf, source_pdf, pymupdf, counts, issues,
                                verified_ids)
        # Images for source inspection, including tables/qualifiers and the previous glyph repairs.
        output.mkdir(parents=True, exist_ok=True)
        preview_pages = sorted({11, 68, 69, 72} & set(range(1, len(pdf) + 1)))
        for number in preview_pages:
            pdf[number - 1].get_pixmap(matrix=pymupdf.Matrix(1.3, 1.3)).save(output / f'pdf-page-{number}.png')
        page_stats = [{'page': i + 1, 'text_chars': len(page.get_text()),
                       'replacement_chars': page.get_text().count('\ufffd')} for i, page in enumerate(pdf)]
    for opened in sources.values():
        opened.close()
    decisions = read_rows(release / 'decisions.jsonl')
    if len(decisions) != sum(summary['decisions'].values()) or any(not d.get('reason') for d in decisions):
        raise ValueError('Incomplete historical review decisions')
    report = {'status': 'PASS_SOURCE_INTEGRITY' if not issues else 'NEEDS_REVIEW',
              'chunks': len(chunks), 'verified_chunks': len(verified_ids), 'html_blocks_checked': html_checks,
              'pdf_regions_checked': region_checks,
              'source_checks': dict(counts), 'by_language': dict(Counter(c['language'] for c in chunks)),
              'historical_review': summary['decisions'], 'historical_unresolved': summary['unresolved_quarantine'],
              'issues': issues, 'pdf_pages': page_stats, 'preview_pages': preview_pages,
              'clinical_currency_verified': False,
              'limitations': 'Exact source reconstruction and table extraction checks do not prove every semantic qualifier is complete. Preview pages require visual review; historical exclusions remain excluded.'}
    atomic_json(output / 'audit.json', report)
    return report


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(audit(a.root, a.output), ensure_ascii=False, indent=2))
