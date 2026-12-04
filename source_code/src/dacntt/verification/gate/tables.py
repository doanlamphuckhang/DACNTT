"""Table row/column binding, value-to-column alignment, table cell negation invariants, and per-cell premises."""
from __future__ import annotations

from collections.abc import Mapping, Sequence, Set as AbstractSet
import re
from typing import Any

from dacntt.guardrails.checks import numbers, squash
from .numeric import _clean, _unit_after, number_unit_pairs, number_units
from .polarity import FUNCTION_WORDS, NEGATORS, negation_words, outside_title
from .text import CLAUSE_BREAK, GENERIC, NUMBER, RESPECTIVELY, heading, tokens, unit_language

CELL_PIECE_BREAK = re.compile(r'[;.](?!\d)')


def labeled_cells(text: str) -> list[tuple[str, str]]:
    return [tuple(cell.split(': ', 1)) for cell in (c.strip() for c in text.split(' | ')) if ': ' in cell]  # type: ignore[misc]


def cell_values(text: str) -> list[str]:
    return [cell.split(': ', 1)[1] if ': ' in cell else cell for cell in (c.strip() for c in text.split(' | '))]


def label_unit(label: str) -> str | None:
    """Canonical unit written in a column header, in parentheses ('Glucose (mg/dL)') or trailing ('Huyết áp mmHg')."""
    for part in re.findall(r'\(([^)]*)\)', label):
        unit = _unit_after(_clean(part), 0)
        if unit:
            return unit
    stripped = _clean(re.sub(r'\([^)]*\)', ' ', label)).strip()
    last = re.search(r'([^\W\d_]+(?:/[^\W\d_]+)*)\s*$', stripped)
    return _unit_after(last.group(1), 0) if last else None


def row_pairs(text: str) -> set[tuple[str, str]]:
    """Canonical (number, unit) pairs in a table row, inheriting units stated in column headers."""
    pairs = number_unit_pairs(text)
    for label, value in labeled_cells(text):
        unit = label_unit(label)
        if unit:
            pairs |= {(n, unit) for n in numbers(value)}
    return pairs


def columns_named(claim_words: AbstractSet[str], row_text: str, used_numbers: AbstractSet[str]) -> bool:
    """Each claimed number must lie in a cell whose distinctive column label the claim names (if any)."""
    cells = [(tokens(label) - GENERIC, numbers(value)) for label, value in labeled_cells(row_text)]
    numeric = [i for i, (_, nums) in enumerate(cells) if nums]
    if len(numeric) <= 1:
        return True
    distinct = {i: cells[i][0] - set().union(*(cells[j][0] for j in range(len(cells)) if j != i)) for i in numeric}
    for number in used_numbers:
        holders = [i for i in numeric if number in cells[i][1]]
        if holders and not any(not distinct[i] or claim_words & distinct[i] for i in holders):
            return False
    return True


def mentioned_cells(claim: str, row_text: str, used_numbers: AbstractSet[str]) -> list[tuple[str, str]]:
    """Cells of a bound row referenced by the claim's numbers, unique column label words, or text cell words."""
    cells = labeled_cells(row_text)
    words = tokens(claim)
    label_words = [tokens(label) - GENERIC for label, _ in cells]
    picked = []
    for i, (label, value) in enumerate(cells):
        distinct = label_words[i] - set().union(*(w for j, w in enumerate(label_words) if j != i))
        numeric = numbers(value)
        if numeric & used_numbers or words & distinct or (not numeric and words & (tokens(value) - GENERIC)):
            picked.append((label, value))
    return picked


def alignment_flags(
    claim: str,
    cells: Sequence[tuple[str, str]],
    used_numbers: AbstractSet[str],
) -> list[str]:
    """Flag 'value_in_wrong_column' when a claimed number sits under a column header or unique unit that does not hold it."""
    numeric = [i for i, (_, value) in enumerate(cells) if numbers(value)]
    if len(numeric) <= 1 or not used_numbers:
        return []
    text = _clean(claim)
    if RESPECTIVELY.search(text):
        return []
    words = [tokens(label) - GENERIC for label, _ in cells]
    distinct = {i: words[i] - set().union(*(w for j, w in enumerate(words) if j != i)) for i in numeric}
    units = {i: label_unit(cells[i][0]) for i in numeric}

    def holders_of(number: str) -> set[int]:
        return {i for i in numeric if number in numbers(cells[i][1])}

    def named_in(span: str) -> set[int]:
        return {i for i in numeric if distinct[i] & tokens(span)}

    for clause in CLAUSE_BREAK.split(text):
        matches = list(NUMBER.finditer(clause))
        for k, (match, (number, unit)) in enumerate(zip(matches, number_units(clause))):
            holders = holders_of(number)
            if number not in used_numbers or not holders:
                continue
            before = named_in(clause[matches[k - 1].end() if k else 0:match.start()])
            same_unit = {i for i in numeric if unit and units[i] == unit}
            after = named_in(clause[match.end():]) if k == len(matches) - 1 else set()
            chosen = before or (same_unit if len(same_unit) == 1 else set()) or after
            if chosen and not chosen & holders:
                return ['value_in_wrong_column']
    return []


def cell_pieces(value: str) -> list[str]:
    """Split a cell value into statements at punctuation or lost PDF line breaks before capitalized words."""
    pieces = []
    for part in CELL_PIECE_BREAK.split(value):
        start = 0
        for match in re.finditer(r'\s+(\S+)', part):
            word = match.group(1)
            if word[0].isupper() and word[1:].isalpha() and word[1:].islower() and part[start:match.start()].strip():
                pieces.append(part[start:match.start()])
                start = match.start(1)
        pieces.append(part[start:])
    return [piece.strip() for piece in pieces if piece.strip()]


def used_pieces(claim: str, cells: Sequence[tuple[str, str]], used: AbstractSet[str]) -> list[str]:
    """Statements inside mentioned cells that share a number or content word with `claim`."""
    words = {w for w in tokens(claim) if len(w) > 1} - FUNCTION_WORDS - GENERIC - NEGATORS
    pieces = [piece for _, value in cells for piece in cell_pieces(value)]
    return [piece for piece in pieces if numbers(piece) & used or tokens(piece) & words]


def row_flags(claim: str, premise: Mapping[str, Any]) -> list[str]:
    """Deterministic blocking invariants for a claim bound to one table row: negation preservation and column alignment."""
    from .text import stated_values

    row, title = premise['row_text'], premise['row_title']
    said = negation_words(outside_title(claim, title))
    cells = labeled_cells(row)
    if not cells:
        return ['negation_not_in_row'] if said - negation_words(row) else []
    values = stated_values(claim, premise.get('heading') or title)
    used = numbers(values)
    mentioned = mentioned_cells(claim, row, used)
    cell_text = ' '.join(f'{label}: {value}' for label, value in mentioned)
    stated = negation_words(cell_text)
    flags = []
    if said - stated:
        flags.append('negation_not_in_row')
    if stated and not said and negation_words(' '.join(used_pieces(claim, mentioned, used))):
        flags.append('negation_dropped')
    flags += alignment_flags(values, cells, used)
    return flags


def row_key_words(text: str, title: str, labels: AbstractSet[str]) -> set[str]:
    """Row-identifying words taken only from leading key cells (first cell and any non-numeric descriptor cells
    before the first numeric column), so prose notes in value columns never falsely identify another row."""
    segments = [seg.strip() for seg in text.split(' | ') if seg.strip()]
    key_parts: list[str] = []
    for idx, seg in enumerate(segments):
        value = seg.split(': ', 1)[1] if ': ' in seg else seg
        if idx > 0 and numbers(value):
            break
        if any(c.isalpha() for c in value):
            key_parts.append(value)
    return tokens(' '.join(key_parts)) - GENERIC - tokens(title) - labels


def table_rows(selection: Sequence[Mapping[str, Any]], lang: str | None = None) -> list[dict[str, Any]]:
    rows = []
    for doc in selection:
        for unit in doc['units']:
            if unit['kind'] == 'table_row' and numbers(unit['text']) and lang in (None, unit_language(doc, unit)):
                labels = tokens(' '.join(label for label, _ in labeled_cells(unit['text'])))
                rows.append({
                    'citation_id': doc['citation_id'],
                    'title': doc['title'],
                    'unit_index': unit['index'],
                    'text': unit['text'],
                    'numbers': numbers(unit['text']),
                    'values': row_key_words(unit['text'], doc['title'], labels),
                })
    for row in rows:
        siblings = [r for r in rows if r['title'] == row['title']]
        common = set.intersection(*(r['values'] for r in siblings)) if len(siblings) > 1 else set()
        row['distinct'] = row['values'] - common
    return rows


def named_row(
    words: AbstractSet[str],
    rows: Sequence[Mapping[str, Any]],
    table_numbers: AbstractSet[str],
) -> dict[str, Any]:
    """The single row an unbound table claim names, for display beside the claim."""
    tables = {r['title'] for r in rows if table_numbers & r['numbers']}
    named = {}
    for row in rows:
        if row['title'] in tables and words & row['distinct']:
            named.setdefault(squash(row['text']), row)
    if len(named) != 1:
        return {}
    row = next(iter(named.values()))
    return {'named_row': {'citation_id': row['citation_id'], 'unit_index': row['unit_index'],
                          'holds_numbers': table_numbers <= row['numbers']}}


def row_cell_premises(doc: Mapping[str, Any], unit: Mapping[str, Any], passage: str) -> list[dict[str, Any]]:
    """Per-column premises ('Key: Row | Col: Value') for multi-column table rows, keeping long rows inside the NLI
    window so neural verifiers check row+column attribution directly without brittle cell-copy rules."""
    cells = labeled_cells(unit['text'])
    if len(cells) < 3:
        return []
    head = heading(doc)
    key_label, key_value = cells[0]
    found = []
    for label, value in cells[1:]:
        body = squash(f'{key_label}: {key_value} | {label}: {value}')
        found.append({
            'citation_id': doc['citation_id'],
            'kind': 'cell',
            'unit_index': unit['index'],
            'unit_kind': 'table_row',
            'text': f'{head}: {body}',
            'heading': head,
            'source_text': body,
            'doc_text': passage,
        })
    return found
