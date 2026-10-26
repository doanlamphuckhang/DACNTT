"""Cardiometabolic corpus release: the reviewed diabetes release plus the hypertension and lipid sources.

A release adds sources without touching reviewed chunks. Every chunk of the base release keeps its text, assembly and
ID, except the chunks of documents the source list excludes, which are removed with their documents. New sources are
cut into chunks of exact source spans that colab/data_audit.py derives again from the raw files: HTML text from the
DOM node of each block (table rows from their cells), PDF text from page regions. Nothing is paraphrased. Recorded
corrections only map glyphs a font damaged ("ƣ" for "ư"), private-use symbols with a known meaning, and the glossary
pop-ups that NHLBI pages splice into sentences.

Parts of a source that cannot be cited without guessing are excluded with a reason (excluded_source_parts.jsonl), as
the base release excluded them: PDF tables whose cells stack several values, table-like text without cells, blocks
holding a symbol of unknown meaning, page furniture, and blocks naming pregnancy, children or type 1 diabetes (the
system answers for non-pregnant adults).
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from corpus_pipeline import DOM, Node, extract_html, filter_blocks, normalize, read_jsonl

RELEASE = 'cardiometabolic_v1'
BASE_RELEASE = 'review356_v4'
BUILDER_VERSION = 'corpus_release_v1'
CHUNK_WORDS = 320
# Glyphs a font maps to the wrong code point, and private-use symbols whose meaning the page makes plain.
GLYPHS = {'\u01a3': '\u01b0', '\u01a2': '\u01af', '\uf0b7': '\u2022', '\uf02d': '-', '\uf02b': '+',
          '\uf0ae': '\u2192'}
PRIVATE_USE = re.compile('[\ue000-\uf8ff\ufffd]')
PDF_HEADING = re.compile(r'^(?:[IVX]+\.|\d+(?:\.\d+)*\.?|[A-ZĐ]\.|BƯỚC\s+\d+\.?|Bước\s+\d+\.|PHẦN\s|CHƯƠNG\s|Chương\s)\s*\S')
OUT_OF_SCOPE = 'out_of_scope_population_mention'
SENTENCE_END = re.compile(r'[.!?:;]["\')\]]?$')
CAPTION = re.compile(r'^(?:Bảng|Sơ đồ|Hình|Biểu đồ)\s*\d+[.:]?\s*[^.]*$')


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def chunk_id(document_id, text, assembly):
    """The ID the audit recomputes: a hash of the document, the text and the assembly."""
    return sha256(json.dumps({'doc': document_id, 'text': text, 'assembly': assembly}, ensure_ascii=False,
                             sort_keys=True).encode())


def glyph_corrections(text):
    return {old: new for old, new in GLYPHS.items() if old in text}


def corrected(text, corrections):
    for old, new in corrections.items():
        text = text.replace(old, new)
    return text


def page_ranges(source, page_count):
    """1-based pages of a PDF source: `include_pages` ranges in source order, or every page."""
    ranges = source.get('include_pages') or [[1, page_count]]
    pages = []
    for start, end in ranges:
        if not 1 <= start <= end <= page_count:
            raise ValueError(f"include_pages outside the PDF: {source['document_id']}")
        pages += [p for p in range(start, end + 1) if p not in pages]
    return pages


# PDF sources


def data_tables(page):
    """Bounding boxes of ruled tables with data in several columns; their cells often stack several values (a drug
    list beside a dose list), which cannot be split into rows without guessing."""
    boxes = []
    for table in page.find_tables(strategy='lines_strict').tables:
        rows = table.extract()
        if len(rows) < 2 or max(len(r) for r in rows) < 3:
            continue
        if sum(sum(bool((cell or '').strip()) for cell in row) >= 2 for row in rows) >= 2:
            boxes.append(tuple(table.bbox))
    return boxes


def inside(bbox, box, margin=2.0):
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return box[0] - margin <= cx <= box[2] + margin and box[1] - margin <= cy <= box[3] + margin


def table_like(text):
    """Table text extracted line by line without its cells: several short lines, many of them numbers."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 4:
        return False
    short = sum(len(line) < 30 for line in lines)
    numeric = sum(bool(re.fullmatch(r'[\d\s,.%<>\u2265\u2264\u2013\-/()mgdLmmolHg]+', line)) for line in lines)
    return short >= .7 * len(lines) and numeric >= .3 * len(lines)


def overlay_artifact(text):
    """Lettering drawn twice or with a shadow leaves bare letters ("g g", "Đ ố á t ờ"). Two bare consonants, or three
    single letters other than the words y, ở, à and ạ, never occur in Vietnamese prose."""
    consonants = re.findall(r'(?<!\S)[bcdđghklmnpqrstvx](?!\S)', text)
    letters = [w for w in re.findall(r'(?<!\S)[^\W\d_](?![\w).:,;])', text) if w.lower() not in 'yởàạ']
    return len(consonants) >= 2 or len(letters) >= 3


def reading_order(blocks, width):
    """Blocks of a page in reading order; a two-column page is read column by column between full-width blocks."""
    middle = width / 2
    left = [b for b in blocks if b[2] <= middle + 20]
    right = [b for b in blocks if b[0] >= middle - 20]
    if len(left) < 2 or len(right) < 2:
        return sorted(blocks, key=lambda b: (round(b[1], 1), b[0]))
    ordered, segment = [], []
    for block in sorted(blocks, key=lambda b: b[1]):
        if block in left or block in right:
            segment.append(block)
            continue
        ordered += sorted(segment, key=lambda b: (b not in left, b[1]))
        ordered.append(block)
        segment = []
    return ordered + sorted(segment, key=lambda b: (b not in left, b[1]))


def layout_cells(page, data_boxes):
    """Cells of the ruled boxes a page uses for its layout (columns, framed steps), in reading order. A data table is
    not a layout box; its region is excluded instead (data_tables)."""
    cells = []
    for table in page.find_tables(strategy='lines_strict').tables:
        if any(inside(table.bbox, box) for box in data_boxes):
            continue
        for row in table.rows:
            cells += [list(cell) for cell in row.cells if cell is not None]
    return cells


def visual_review(root):
    """Regions excluded after looking at the page: tables without rulings and figures, by document and page."""
    path = Path(root) / 'data/sources/visual_review.jsonl'
    return read_jsonl(path) if path.exists() else []


def heading_of(first_line):
    """The section a block opens, from its first line: a numbered or lettered heading, a step, an appendix title or a
    title in capitals; None for running text."""
    line = first_line.strip()
    if not line or len(line) > 160 or line.endswith('.') and not re.match(r'^[IVX]+\.\s|^[A-ZĐ]\.\s', line):
        return None
    letters = [c for c in line if c.isalpha()]
    capitals = len(letters) >= 8 and all(c.isupper() for c in letters)
    if PDF_HEADING.match(line) or line.startswith(('PHỤ LỤC', 'Phụ lục')) or capitals:
        return re.split(r'\s*\(Ban hành', line)[0].strip()
    return None


def pdf_document(root, source):
    """Normalized record of a PDF source and the regions excluded from it.

    Text comes from layout cells where the page is drawn as ruled boxes, so that two columns are never interleaved,
    and from text blocks elsewhere. Each region keeps its page and box; the audit reads the same box again.
    """
    import pymupdf
    path = Path(root) / source['raw_path']
    raw = path.read_bytes()
    reviewed = [r for r in visual_review(root) if r['document_id'] == source['document_id']]
    regions, excluded = [], []
    with pymupdf.open(path) as pdf:
        pages = page_ranges(source, len(pdf))
        found = []
        for number in pages:
            page = pdf[number - 1]
            tables = data_tables(page)
            cells = layout_cells(page, tables)
            blocks = [list(b[:4]) for b in page.get_text('blocks') if b[6] == 0
                      and not any(inside(b[:4], cell) for cell in cells)]
            boxes = [b for b in reading_order([tuple(b) for b in blocks + cells], page.rect.width)]
            for bbox in boxes:
                bbox = [float(x) for x in bbox]
                lines = page.get_text(clip=pymupdf.Rect(bbox), sort=True)
                found.append((number, bbox, normalize(lines), lines, tables))
        repeated = Counter(text for _, _, text, _, _ in found if len(text) < 80)
        # A callout printed twice on one page lands inside the running text; neither copy has a place in it.
        doubled = Counter((number, text) for number, _, text, _, _ in found if len(text) >= 80)
        section, title, previous, skipping = None, source['title'], None, False
        for number, bbox, text, lines, tables in found:
            if previous is not None and number != previous and number != previous + 1:
                section, skipping = None, False
            previous = number
            fixes = glyph_corrections(text)
            fixed = corrected(text, fixes)
            first = corrected(next((line for line in lines.splitlines() if line.strip()), ''), fixes)
            heading = heading_of(first)
            if heading and heading.upper() == heading and not heading.startswith('TÀI LIỆU THAM KHẢO'):
                skipping = False
            if first.strip().upper().startswith('TÀI LIỆU THAM KHẢO'):
                skipping = True
            note = next((r for r in reviewed if r['page'] == number and inside(bbox, r['bbox'], 0)), None)
            reason = None
            if not text or not re.search(r'[^\W\d_]', text):
                reason = 'page_number_or_nontext'
            elif skipping:
                reason = 'bibliography'
            elif note:
                reason = note['reason']
            elif doubled[(number, text)] >= 2:
                reason = 'duplicated_callout'
            elif repeated[text] >= 3:
                reason = 'running_header_or_table_fragment'
            elif any(inside(bbox, box) for box in tables):
                reason = 'table_cells_not_separable'
            elif table_like(lines):
                reason = 'table_like_text_without_cells'
            elif overlay_artifact(fixed):
                reason = 'overlaid_text_artifact'
            elif PRIVATE_USE.search(fixed):
                reason = 'unmapped_symbol_glyph'
            elif OUT_OF_SCOPE_TEXT.search(fixed):
                reason = OUT_OF_SCOPE
            if reason:
                excluded.append({'document_id': source['document_id'], 'kind': 'pdf_region', 'page': number,
                                 'bbox': bbox, 'reason': reason, 'text': text[:300]})
                continue
            if heading:
                section = heading
            regions.append({'text': text, 'kind': 'pdf_region', 'section_path': [title] + ([section] if section else []),
                            'locator': {'page': number, 'bbox': bbox}, 'corrections': fixes,
                            'heading_only': bool(heading) and normalize(fixed) == normalize(first),
                            'block_id': f'p{number:03d}_r{len(regions):04d}'})
    return document_record(source, raw, regions, {'method': 'pdf_text_regions', 'pages': pages}), excluded


# HTML sources

GLOSSARY_CLASS = 'usa-modal'
LANGUAGE_NAMES = {'English', 'Español'}
OUT_OF_SCOPE_TEXT = re.compile(r'(?:pregnan|gestational|preeclampsia|children|\bchild\b|teens?\b|adolescen|typ?e?\s*1\b|'
                               r'thai kỳ|thai nghén|có thai|mang thai|trẻ em|típ\s*1\b)', re.I)


def resolve_selector(root, selector):
    node = root
    for part in selector.split(' > '):
        tag, index = re.fullmatch(r'([\w-]+):nth-of-type\((\d+)\)', part).groups()
        node = [c for c in node.children if isinstance(c, Node) and c.tag == tag][int(index) - 1]
    return node


def glossary_corrections(node, value):
    """Removals of the glossary pop-ups inside an HTML block, as they read in its normalized text."""
    removals = {}
    for found in node.walk():
        if GLOSSARY_CLASS in (found.attrs.get('class') or '').split():
            text = normalize(found.text())
            if text and (' ' + text) in value:
                removals[' ' + text] = ''
            elif text and text in value:
                removals[text] = ''
    return removals


def html_table_rows(table):
    """Header and data cells of a simple HTML table, or None when a cell spans rows or columns or a header is empty."""
    rows = [[c for c in tr.children if isinstance(c, Node) and c.tag in {'th', 'td'}]
            for tr in table.walk() if tr.tag == 'tr']
    rows = [r for r in rows if r]
    if len(rows) < 2 or any(c.attrs.get('rowspan', '1') != '1' or c.attrs.get('colspan', '1') != '1'
                            for r in rows for c in r):
        return None
    header, body = rows[0], rows[1:]
    if any(not normalize(c.text()) for c in header) or any(len(r) != len(header) for r in body):
        return None
    return header, body


def html_document(root, source, config):
    path = Path(root) / source['raw_path']
    raw = path.read_bytes()
    receipt = json.loads(Path(str(path) + '.receipt.json').read_text(encoding='utf-8'))
    if sha256(raw) != receipt['sha256'] or len(raw) != receipt['size_bytes']:
        raise ValueError(f"Raw integrity/receipt mismatch: {source['document_id']}")
    kept, rejected = filter_blocks(extract_html(raw, source, receipt['encoding']), source, config)
    excluded = [{'document_id': source['document_id'], 'kind': 'html_block', 'block_id': b['block_id'],
                 'reason': b['reason'], 'text': b['text'][:300]} for b in rejected]
    record = document_record(source, raw, kept, {'method': 'html_dom'}, receipt)
    return record, excluded, receipt


def document_record(source, raw, blocks, extraction, receipt=None):
    offset = 0
    for block in blocks:
        block['start_char'], block['end_char'] = offset, offset + len(block['text'])
        offset += len(block['text']) + 2
    raw_hash = sha256(raw)
    return {'document_id': source['document_id'], 'title': source['title'], 'language': source['language'],
            'jurisdiction': source['jurisdiction'], 'audience': source['audience'],
            'version_id': sha256(f'{raw_hash}:{BUILDER_VERSION}'.encode()), 'extraction': extraction,
            'raw_sha256': raw_hash, 'raw_path': source['raw_path'],
            'source_url': (receipt or {}).get('final_url') or source['content_url'],
            'retrieved_at': (receipt or {}).get('retrieved_at'), 'source_metadata_as_supplied': source,
            'rights_status': source['rights_status'], 'currency_status': 'unverified', 'blocks': blocks,
            'text': '\n\n'.join(b['text'] for b in blocks)}


# Chunks


def chunk_record(document, text, assembly, spans, section_path, method):
    return {'document_id': document['document_id'], 'version_id': document['version_id'],
            'source_url': document['source_url'], 'rights_status': document['rights_status'],
            'extraction': document['extraction'], 'usage_scope': 'local_research', 'rights_verified': False,
            'raw_sha256': document['raw_sha256'], 'language': document['language'],
            'jurisdiction': document['jurisdiction'], 'audience': document['audience'], 'currency_status': 'unverified',
            'review_flags': [], 'index_eligible': True, 'schema_version': 2, 'text': text,
            'word_count': len(text.split()), 'assembly': assembly, 'source_spans': spans, 'parent_chunk_ids': [],
            'section_path': section_path, 'review_method': method, 'review_note': '',
            'clinical_currency_verified': False, 'chunk_id': chunk_id(document['document_id'], text, assembly)}


def packed(items, words=lambda item: item['words']):
    """Consecutive items in groups of at most CHUNK_WORDS words; an item longer than the budget stands alone."""
    groups, current, count = [], [], 0
    for item in items:
        size = words(item)
        if current and count + size > CHUNK_WORDS:
            groups.append(current)
            current, count = [], 0
        current.append(item)
        count += size
    return groups + ([current] if current else [])


def title_only(text):
    """Text that is only a title in capitals, an appendix number and the note of the decision it belongs to: what
    remains of a page whose table or figure was excluded."""
    rest = re.sub(r'\([^)]*\)?', ' ', text)
    rest = re.sub(r'^\s*(?:Phụ lục|PHỤ LỤC)(?:\s+số)?\s*[\d.]*:?', ' ', rest)
    letters = [c for c in rest if c.isalpha()]
    return len(letters) >= 8 and all(c.isupper() for c in letters)


def pdf_chunks(document, excluded):
    """Chunks of consecutive regions under one heading. A region continuing the sentence of the one before (no closing
    mark) is joined by a space; others start a new line."""
    sections = []
    for block in document['blocks']:
        if not sections or sections[-1][0] != block['section_path']:
            sections.append((block['section_path'], []))
        sections[-1][1].append({**block, 'words': len(block['text'].split())})
    chunks = []
    for section_path, blocks in sections:
        # Regions continuing a sentence stay in one chunk, so that a sentence cut by a page or a box is never split.
        runs = []
        for block in blocks:
            text = corrected(block['text'], block['corrections'])
            if runs and not SENTENCE_END.search(runs[-1][-1]['fixed']):
                runs[-1].append({**block, 'fixed': text})
            else:
                runs.append([{**block, 'fixed': text}])
        grouped = packed(runs, lambda run: sum(b['words'] for b in run))
        for group in ([b for run in runs_group for b in run] for runs_group in grouped):
            # A heading or caption whose content was excluded (a table, a figure) says nothing on its own.
            if all(b['heading_only'] or CAPTION.match(corrected(b['text'], b['corrections'])) for b in group):
                continue
            assembly, spans, text = [], [], ''
            for block in group:
                part = {'kind': 'pdf_region', 'document_id': document['document_id'],
                        'page': block['locator']['page'], 'bbox': block['locator']['bbox']}
                if block['corrections']:
                    part['corrections'] = block['corrections']
                if assembly:
                    separator = '\n' if SENTENCE_END.search(text) else ' '
                    assembly.append({'kind': 'separator', 'text': separator})
                    text += separator
                assembly.append(part)
                spans.append({**part, 'raw_sha256': document['raw_sha256']})
                text += corrected(block['text'], block['corrections'])
            if title_only(text):
                excluded.append({'document_id': document['document_id'], 'kind': 'pdf_chunk',
                                 'pages': sorted({p['page'] for p in assembly if 'page' in p}),
                                 'reason': 'title_without_content', 'text': text[:300]})
                continue
            chunks.append(chunk_record(document, text, assembly, spans, section_path, 'pdf_region_build'))
    return chunks


def html_chunks(document, dom, excluded):
    """Chunks of an HTML source: prose blocks of one section packed by the word budget, and each simple table as rows
    of 'header: cell' parts. Blocks outside the article (no section) and blocks naming an excluded population are
    left out and recorded in `excluded`."""
    usable, chunks = [], []
    for block in document['blocks']:
        fixes = {}
        if block['kind'] != 'table' and block['section_path']:
            fixes = glossary_corrections(resolve_selector(dom.root, block['locator']['css_selector']),
                                         normalize(block['text']))
        # The scope is read without the glossary, whose definitions name children and pregnancy for any term.
        reason = None
        if not block['section_path'] or block['text'] in LANGUAGE_NAMES:
            reason = 'page_chrome_outside_article'
        elif OUT_OF_SCOPE_TEXT.search(corrected(normalize(block['text']), fixes)):
            reason = OUT_OF_SCOPE
        if reason:
            excluded.append({'document_id': document['document_id'], 'kind': 'html_block', 'block_id': block['block_id'],
                             'reason': reason, 'text': block['text'][:300]})
            continue
        # NHLBI pages put their opening text under the heading of the language widget, which names no section.
        usable.append({**block, 'corrections': fixes,
                       'section_path': [s for s in block['section_path'] if s != 'Language switcher']})
    prose, tables = [], []
    for block in usable:
        if block['kind'] == 'table':
            tables.append(block)
        else:
            if not prose or prose[-1][0] != block['section_path']:
                prose.append((block['section_path'], []))
            prose[-1][1].append({**block, 'words': len(block['text'].split())})
    for section_path, blocks in prose:
        for group in packed(blocks, lambda b: len(corrected(b['text'], b['corrections']).split())):
            assembly, spans, parts = [], [], []
            for block in group:
                part = {'kind': 'document_span', 'document_id': document['document_id'], 'start_char': block['start_char'],
                        'end_char': block['end_char'], 'corrections': block['corrections']}
                if assembly:
                    assembly.append({'kind': 'separator', 'text': '\n\n'})
                assembly.append(part)
                spans.append({**part, 'raw_sha256': document['raw_sha256'], 'locators': [block['locator']]})
                parts.append(corrected(normalize(block['text']), block['corrections']))
            chunks.append(chunk_record(document, '\n\n'.join(parts), assembly, spans, section_path, 'html_block_build'))
    for block in tables:
        node = resolve_selector(dom.root, block['locator']['css_selector'])
        table = node if node.tag == 'table' else next((n for n in node.walk() if n.tag == 'table'), None)
        cells = html_table_rows(table) if table is not None else None
        if cells is None:
            excluded.append({'document_id': document['document_id'], 'kind': 'html_table', 'block_id': block['block_id'],
                             'reason': 'table_cells_not_separable', 'text': block['text'][:300]})
            continue
        header, body = cells
        assembly, spans, lines = [], [], []

        def add(node_part):
            part = {'kind': 'html_node', 'document_id': document['document_id'], 'css_selector': selector_of(node_part)}
            assembly.append(part)
            spans.append({**part, 'raw_sha256': document['raw_sha256']})

        for r, row in enumerate(body):
            if r:
                assembly.append({'kind': 'separator', 'text': '\n'})
            for j, (head, cell) in enumerate(zip(header, row)):
                if j:
                    assembly.append({'kind': 'separator', 'text': ' | '})
                add(head)
                assembly.append({'kind': 'separator', 'text': ': '})
                add(cell)
            lines.append(' | '.join(f'{normalize(h.text())}: {normalize(c.text())}' for h, c in zip(header, row)))
        chunks.append(chunk_record(document, '\n'.join(lines), assembly, spans, block['section_path'], 'html_table_build'))
    return chunks


def selector_of(node):
    parts = []
    while node.parent:
        peers = [c for c in node.parent.children if isinstance(c, Node) and c.tag == node.tag]
        parts.append(f'{node.tag}:nth-of-type({peers.index(node) + 1})')
        node = node.parent
    return ' > '.join(reversed(parts))


def html_dom(root, document, receipt):
    dom = DOM()
    dom.feed((Path(root) / document['raw_path']).read_bytes().decode(receipt['encoding']))
    return dom


# Release


def build_release(root, config, output_root=None):
    """Documents, chunks and exclusions of the release; nothing is written. `output_root` is unused here and kept
    for symmetry with write_release."""
    root = Path(root)
    sources = read_jsonl(root / config['source_manifest'])
    base = root / 'data/chunks' / BASE_RELEASE
    base_summary = json.loads((base / 'summary.json').read_text(encoding='utf-8'))
    base_documents = read_jsonl(root / project_relative(base_summary['normalized_path']))
    base_chunks = read_jsonl(base / 'chunks.jsonl')
    listed = {s['document_id'] for s in sources}
    dropped = sorted({d['document_id'] for d in base_documents} - listed)
    documents = [d for d in base_documents if d['document_id'] in listed]
    chunks = [c for c in base_chunks if c['document_id'] in listed]
    present = {d['document_id'] for d in documents}
    excluded, added = [], Counter()
    for source in sources:
        if source['document_id'] in present:
            continue
        if source['raw_path'].endswith('.pdf'):
            document, parts = pdf_document(root, source)
            new_chunks = pdf_chunks(document, parts)
        else:
            document, parts, receipt = html_document(root, source, config)
            new_chunks = html_chunks(document, html_dom(root, document, receipt), parts)
        documents.append(document)
        chunks += new_chunks
        excluded += parts
        added[source['document_id']] = len(new_chunks)
    ids = [c['chunk_id'] for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate chunk IDs in the release')
    return {'documents': documents, 'chunks': chunks, 'excluded': excluded, 'dropped_documents': dropped,
            'added_chunks': dict(added), 'base_chunks_kept': sum(c['document_id'] in present for c in chunks)}


def project_relative(path):
    """A path recorded by an earlier run (absolute, Windows) as a path relative to the project."""
    text = str(path).replace('\\', '/')
    marker = '/DACNTT/'
    return text.split(marker, 1)[1] if marker in text else text


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def json_file(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def artifact(root, path):
    data = path.read_bytes()
    return {'path': path.relative_to(root).as_posix(), 'sha256': sha256(data), 'bytes': len(data)}


def write_release(root, release):
    """Write the release folders; existing files are never replaced. Returns the paths of the written artifacts.

    The base release's review decisions and recheck stay with the release, since its reviewed chunks are part of it;
    the source parts this build left out are added to the base release's list of excluded parts.
    """
    root = Path(root)
    folder, normalized = root / 'data/chunks' / RELEASE, root / 'data/normalized' / RELEASE / 'documents.jsonl'
    base = root / 'data/chunks' / BASE_RELEASE
    if folder.exists() or normalized.exists():
        raise FileExistsError(f'{RELEASE} already exists; move it away to rebuild')
    jsonl(normalized, release['documents'])
    jsonl(folder / 'chunks.jsonl', release['chunks'])
    jsonl(folder / 'quarantine.jsonl', [])
    for name in ('decisions.jsonl', 'accepted_recheck.jsonl'):
        (folder / name).write_bytes((base / name).read_bytes())
    jsonl(folder / 'excluded_source_parts.jsonl',
          read_jsonl(base / 'excluded_source_parts.jsonl') + [{**part, 'release': RELEASE} for part in release['excluded']])
    base_policy = json.loads((base / 'review_policy.json').read_text(encoding='utf-8'))
    visual = root / 'data/sources/visual_review.jsonl'
    json_file(folder / 'review_policy.json', {
        **base_policy, 'release': RELEASE, 'base_release': BASE_RELEASE, 'builder': BUILDER_VERSION,
        'builder_sha256': sha256(Path(__file__).read_bytes()), 'chunk_budget_words': CHUNK_WORDS,
        'visual_review_sha256': sha256(visual.read_bytes()) if visual.exists() else None,
        'added_sources_policy': [
            'Base release chunks are kept unchanged; documents absent from the source list are removed.',
            'New chunks are exact source spans: HTML DOM blocks and cells, PDF page regions.',
            'Recorded corrections only map damaged glyphs, known private-use symbols and NHLBI glossary pop-ups.',
            'Tables whose cells cannot be separated, table-like text, figures, page furniture, overlaid lettering, '
            'bibliographies and blocks naming pregnancy, children or type 1 diabetes are excluded with a reason.'],
        'limits': base_policy['limits'] + [
            'Added sources were checked by rule and by the recorded visual review, not chunk by chunk by a person.',
            'Source errors are kept as written (for example "HDL-c < 40 mmol/L" in the 2014 endocrine guideline).',
            'A symbol drawn as a graphic is lost: the 2019 commune guide reads "kèm 1 yếu tố" where the page shows \u2265.']})
    base_summary = json.loads((base / 'summary.json').read_text(encoding='utf-8'))
    json_file(folder / 'summary.json', {
        'schema_version': 2, 'run_id': RELEASE, 'base_run_id': BASE_RELEASE,
        'original_quarantine': base_summary['original_quarantine'], 'decisions': base_summary['decisions'],
        'usable_chunks': len(release['chunks']), 'base_chunks_kept': release['base_chunks_kept'],
        'added_chunks': release['added_chunks'], 'dropped_documents': release['dropped_documents'],
        'excluded_new_parts': dict(Counter(part['reason'] for part in release['excluded'])),
        'by_language': dict(Counter(c['language'] for c in release['chunks'])), 'unresolved_quarantine': 0,
        'normalized_path': normalized.relative_to(root).as_posix(),
        'chunks_path': (folder / 'chunks.jsonl').relative_to(root).as_posix(),
        'quarantine_path': (folder / 'quarantine.jsonl').relative_to(root).as_posix(),
        'clinical_currency_verified': False})
    names = ('chunks.jsonl', 'quarantine.jsonl', 'decisions.jsonl', 'accepted_recheck.jsonl',
             'excluded_source_parts.jsonl', 'review_policy.json', 'summary.json')
    return {'folder': folder, 'normalized': normalized,
            'artifacts': {name.split('.')[0]: artifact(root, folder / name) for name in names}}
