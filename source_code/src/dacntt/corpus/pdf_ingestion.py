"""Recover Unicode from embedded fonts and preserve PDF table/image provenance."""
from __future__ import annotations

from collections.abc import Mapping
import io
import json
from pathlib import Path
import re
from typing import Any


def parse_cmap(text: str) -> dict[int, str]:
    mapping = {}
    for block in re.findall(r"beginbfchar(.*?)endbfchar", text, re.S):
        for cid, value in re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block):
            mapping[int(cid, 16)] = bytes.fromhex(value).decode('utf-16-be')
    for block in re.findall(r"beginbfrange(.*?)endbfrange", text, re.S):
        for first, last, target in re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*(\[.*?\]|<[0-9A-Fa-f]+>)", block, re.S):
            start, end = int(first, 16), int(last, 16)
            values = re.findall(r"<([0-9A-Fa-f]+)>", target)
            if target.startswith('['):
                if len(values) != end - start + 1:
                    raise ValueError('CMap array length mismatch')
                for cid, value in zip(range(start, end + 1), values):
                    mapping[cid] = bytes.fromhex(value).decode('utf-16-be')
            else:
                value = int(values[0], 16)
                for cid in range(start, end + 1):
                    mapping[cid] = (value + cid - start).to_bytes(len(values[0]) // 2, 'big').decode('utf-16-be')
    return mapping


def serialize_cmap(mapping: Mapping[int, str]) -> bytes:
    lines = ['/CIDInit /ProcSet findresource begin', '12 dict begin', 'begincmap',
             '/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def',
             '/CMapName /Adobe-Identity-UCS def', '/CMapType 2 def',
             '1 begincodespacerange', '<0000> <FFFF>', 'endcodespacerange']
    items = sorted(mapping.items())
    for start in range(0, len(items), 100):
        group = items[start:start + 100]
        lines += [f'{len(group)} beginbfchar']
        lines += [f'<{cid:04X}> <{value.encode("utf-16-be").hex().upper()}>' for cid, value in group]
        lines += ['endbfchar']
    lines += ['endcmap', 'CMapName currentdict /CMap defineresource pop', 'end', 'end']
    return '\n'.join(lines).encode('ascii')


def repair_unicode(raw_path: Path, output: Path) -> tuple[Path, dict[str, Any]]:
    import pymupdf
    from fontTools.ttLib import TTFont
    from dacntt.corpus.io import digest, stop_check, write_json
    raw_hash = digest(raw_path.read_bytes())
    output.mkdir(parents=True, exist_ok=True)
    repaired = output / 'unicode_repaired.pdf'
    changes = []
    with pymupdf.open(raw_path) as pdf:
        fonts = {font[0]: font for page in pdf for font in page.get_fonts(full=True)}
        for xref, font in fonts.items():
            stop_check()
            if font[2] != 'Type0' or font[5] != 'Identity-H':
                continue
            kind, value = pdf.xref_get_key(xref, 'ToUnicode')
            if kind != 'xref':
                continue
            cmap_xref = int(value.split()[0])
            _, desc = pdf.xref_get_key(xref, 'DescendantFonts')
            descendant = int(re.search(r'(\d+)\s+0\s+R', desc).group(1))
            gid_kind, gid_value = pdf.xref_get_key(descendant, 'CIDToGIDMap')
            gid_bytes = pdf.xref_stream(int(gid_value.split()[0])) if gid_kind == 'xref' else None
            if gid_kind not in ('null', 'xref') and gid_value != '/Identity':
                continue
            name, ext, _, data = pdf.extract_font(xref)
            if ext not in ('ttf', 'otf'):
                continue
            ft = TTFont(io.BytesIO(data))
            order = ft.getGlyphOrder()
            reverse = {}
            for code, glyph in (ft.getBestCmap() or {}).items():
                if not chr(code).isspace():
                    reverse.setdefault(glyph, set()).add(code)
            mapping = parse_cmap(pdf.xref_stream(cmap_xref).decode('latin1'))
            original = dict(mapping)
            for cid, current in original.items():
                if current not in (' ', '�', '\x00'):
                    continue
                gid = int.from_bytes(gid_bytes[2 * cid:2 * cid + 2], 'big') if gid_bytes is not None else cid
                if gid >= len(order):
                    continue
                candidates = reverse.get(order[gid], set())
                if len(candidates) == 1:
                    replacement = chr(next(iter(candidates)))
                    mapping[cid] = replacement
                    changes.append({'font_xref': xref, 'font': name, 'cid': cid, 'glyph_id': gid,
                                    'glyph_name': order[gid], 'before': current, 'after': replacement})
            if mapping != original:
                updated = serialize_cmap(mapping)
                assert parse_cmap(updated.decode()) == mapping
                assert all(mapping[cid] == value for cid, value in original.items() if value not in (' ', '�', '\x00'))
                pdf.update_stream(cmap_xref, updated)
        pdf.save(repaired)
    # A Unicode-only repair must not alter visual appearance, including tables.
    render_checks = []
    with pymupdf.open(raw_path) as old, pymupdf.open(repaired) as new:
        assert len(old) == len(new)
        for number in range(len(old)):
            stop_check()
            a = old[number].get_pixmap(matrix=pymupdf.Matrix(.5, .5), alpha=False)
            b = new[number].get_pixmap(matrix=pymupdf.Matrix(.5, .5), alpha=False)
            assert a.samples == b.samples, f'Visual content changed on page {number + 1}'
            render_checks.append(number + 1)
    report = {'raw_sha256': raw_hash, 'derived_sha256': digest(repaired.read_bytes()), 'repaired_path': str(repaired),
              'method': 'embedded TrueType cmap, only erroneous whitespace mappings', 'changes': changes,
              'pixel_identical_pages': render_checks, 'medical_text_invented': False}
    write_json(output / 'unicode_repair.json', report)
    return repaired, report


def extract_layout(raw_path: Path, output: Path) -> list[dict[str, Any]]:
    import pymupdf
    from dacntt.corpus.io import normalize, stop_check, write_json, write_jsonl
    output.mkdir(parents=True)
    repaired, repair_report = repair_unicode(raw_path, output)
    blocks, tables, images, stats = [], [], [], []
    section = []
    with pymupdf.open(repaired) as pdf:
        for page_index, page in enumerate(pdf):
            stop_check()
            number = page_index + 1
            page_blocks = [b for b in page.get_text('blocks', sort=True) if b[6] == 0]
            boxes = []
            page_tables = []
            if len(page.get_drawings()) >= 4 and number >= 10:
                # Filled header backgrounds must not create spurious narrow columns.
                finder = page.find_tables(strategy='lines_strict')
                for ti, table in enumerate(finder.tables):
                    rows = table.extract()
                    if len(rows) < 2 or table.col_count < 2:
                        continue
                    table_id = f'p{number:03d}_t{ti}'
                    boxes.append(pymupdf.Rect(table.bbox))
                    headers = [normalize(v or '') for v in table.header.names]
                    record = {'table_id': table_id, 'page': number, 'bbox': list(table.bbox),
                              'headers': headers, 'rows': rows, 'cells': [list(c) if c else None for c in table.cells]}
                    tables.append(record)
                    page_tables.append(record)
            content = []
            for block in page_blocks:
                text = normalize(block[4])
                box = pymupdf.Rect(block[:4])
                if not text or re.fullmatch(r'[\d\s\-–]+', text):
                    continue
                if any((box & region).get_area() / max(1, box.get_area()) > .3 for region in boxes):
                    continue
                # Known front matter and pregnancy chapter in this exact source.
                excluded = 'front_matter' if number < 10 else 'out_of_scope_pregnancy' if 54 <= number <= 57 else None
                if re.match(r'^(PHẦN\s+\d+|PHỤ LỤC\s*\d+)', text):
                    section = [text]
                elif re.match(r'^\d+(?:\.\d+)*\.\s+\D', text) and len(text) < 150:
                    section = section[:1] + [text]
                content.append({'text': text, 'kind': 'pdf_paragraph', 'section_path': list(section),
                                'locator': {'page': number, 'bbox': list(box), 'pdf_block': block[5]},
                                'exclude_reason': excluded, 'layout_review_required': False})
            for table in page_tables:
                for ri, row in enumerate(table['rows']):
                    values = [normalize(value or '') for value in row]
                    if not any(values):
                        continue
                    labels = [table['headers'][i] if i < len(table['headers']) and table['headers'][i] else f'Column {i + 1}'
                              for i in range(len(values))]
                    text = ' | '.join(f'{label}: {value}' for label, value in zip(labels, values))
                    content.append({'text': text, 'kind': 'table_row', 'section_path': list(section) + [table['table_id']],
                                    'locator': {'page': number, 'bbox': table['bbox'], 'table_id': table['table_id'],
                                                'row': ri},
                                    'table_review_required': True,
                                    'exclude_reason': 'out_of_scope_pregnancy' if 54 <= number <= 57 else None})
            for ii, info in enumerate(page.get_image_info(xrefs=True)):
                box = pymupdf.Rect(info['bbox'])
                if box.get_area() / page.rect.get_area() < .1:
                    continue
                path = output / f'image_page_{number:03d}_{ii}.png'
                page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), clip=box, alpha=False).save(path)
                images.append({'page': number, 'bbox': list(box), 'image_path': str(path),
                               'status': 'image_preserved_not_transcribed', 'retrieval_eligible': False})
                # Explicit source gap instead of pretending that a caption is the figure.
                content.append({'text': f'[Image-only source content on PDF page {number}; see preserved image.]',
                                'kind': 'image_only', 'section_path': list(section),
                                'locator': {'page': number, 'bbox': list(box), 'image_path': str(path)},
                                'exclude_reason': 'image_requires_transcription'})
            content.sort(key=lambda b: (b['locator']['bbox'][1], b['locator']['bbox'][0]))
            blocks.extend(content)
            stats.append({'page': number, 'blocks': len(content), 'tables': len(page_tables)})
            if number % 10 == 0:
                print(json.dumps({'pdf_pages_processed': number, 'total_pages': len(pdf)}), flush=True)
    write_jsonl(output / 'tables.jsonl', tables)
    write_jsonl(output / 'images.jsonl', images)
    write_jsonl(output / 'blocks.jsonl', blocks)
    write_json(output / 'report.json', {'pages': stats, 'tables': len(tables), 'images': images,
                                        'unicode_mapping_repairs': len(repair_report['changes']),
                                        'derived_pdf': str(repaired),
                                        'indexing_policy': 'tables require review; image-only regions excluded'})
    return blocks
