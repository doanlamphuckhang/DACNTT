"""Exact sentence and table-row spans inside retrieved parents.

Units are exact substrings of the parent text, so evidence can be shown verbatim. Sentence splitting
is a punctuation heuristic, not a trained segmenter.
"""
from __future__ import annotations

from collections.abc import Iterator
import re

from dacntt.schemas import EvidenceUnit

# Abbreviations whose full stop does not end a sentence ("U.S. Food and Drug Administration").
ABBREVIATIONS = {'dr.', 'mr.', 'mrs.', 'ms.', 'vs.', 'e.g.', 'i.e.', 'fig.', 'no.', 'pgs.', 'ts.', 'bs.', 'u.s.',
                 'u.k.'}
MAX_SENTENCE_CHARS = 500
MAX_ROW_CHARS = 900
# A lettered list item ("c) Tất cả BN ...") is a statement of its own, even when the PDF runs items together;
# one unit per item keeps claims from being checked against their neighbours or cut at the length cap.
LIST_ITEM = re.compile(r'[a-zđ]\)\s')
# Blanks before an item of a list the PDF ran into one line (" - Khi phối hợp ...", " + Giảm huyết áp ..."). A dash
# after a digit is a range ("20 - 25%"). Only a line over the length cap is cut here, so that no item is split from
# its value ("+ Giảm huyết áp | khoảng 2-4 mmHg").
INLINE_ITEM = re.compile(r'(?<![\d\s])\s+(?=[-+•]\s+\w)')
CLAUSE_MARK = re.compile(r'[;,]\s+')
# A bullet the PDF ran into one line starts an item of its own, whatever the length of the line; unlike "-" and "+",
# it is never a range or a sign.
BULLET = '•'
# A numbered section heading ("3. Bảo quản", "1.1. Chẩn đoán đái tháo đường"). The PDF runs it into the first sentence
# of its section: "3. Bảo quản Tốt nhất để ở 2–8°C ...". No mark ends it, so only the known heading can cut it.
NUMBERED_HEADING = re.compile(r'\d+(?:\.\d+)*\.\s+\S')
# A section number standing alone ("6.1.1.") states nothing; as a unit it only lent its digits to number checks.
SECTION_NUMBER = re.compile(r'\d+(?:\.\d+)*\.')


def _starts_item(text: str, position: int, capital: bool) -> bool:
    """A list item starts at `position`; after a word, the item must open with a capital letter or a digit."""
    match = LIST_ITEM.match(text, position)
    if not match:
        return False
    opening = text[match.end():match.end() + 1]
    return not capital or bool(opening) and (opening.isupper() or opening.isdigit())


def _sentences(text: str, start: int, end: int) -> list[tuple[int, int]]:
    spans, cursor = [], start
    for match in re.finditer(r'\s+', text[start:end]):
        a, b = start + match.start(), start + match.end()
        before, following = text[a - 1], text[b:b + 1]
        previous = text[cursor:a].split()
        if not previous:
            continue
        if following == BULLET:
            split = True
        elif before in ':)':
            split = _starts_item(text, b, capital=False)
        elif before in '.!?;':
            if previous[-1].casefold() in ABBREVIATIONS:
                continue
            split = _starts_item(text, b, capital=False) or bool(following) and (
                following.isupper() or following.isdigit() or following in '“"(-•*‡†')
        else:
            split = _starts_item(text, b, capital=True)
        if split:
            spans.append((cursor, a))
            cursor = b
    spans.append((cursor, end))
    return spans


def _cut(text: str, start: int, limit: int) -> int:
    """Where to cut a span longer than `limit`: after its last clause mark in the second half, else at a blank."""
    marks = [m.end() for m in CLAUSE_MARK.finditer(text, start + limit // 2, start + limit)]
    cut = marks[-1] if marks else text.rfind(' ', start + 1, start + limit)
    return cut if cut > start else start + limit


def _capped(text: str, start: int, end: int, limit: int, items: bool = True) -> Iterator[tuple[int, int]]:
    """Spans of at most `limit` characters; a shorter span is returned whole.

    A longer sentence is first cut before each inline list item (`items`), so no item is split from its value, and
    only a piece still too long is cut at a clause mark or a blank.
    """
    if end - start <= limit:
        yield start, end
        return
    bounds = [start, *(m.end() for m in INLINE_ITEM.finditer(text, start, end) if items), end]
    for a, b in zip(bounds, bounds[1:]):
        while b - a > limit:
            cut = _cut(text, a, limit)
            yield a, cut
            a = cut
            while a < b and text[a].isspace():
                a += 1
        yield a, b


def heading_span(text: str, heading: str | None) -> tuple[int, int] | None:
    """(start, end) of the numbered section heading that opens `text`, or None.

    `heading` is the section label the document was filed under. It counts only when it carries a section number and
    the text opens with it word for word, so a sentence that merely starts with the words of its heading stays whole.
    A label followed by a lowercase word is the first line of a numbered sentence ("2. Nếu lần tầm soát đầu tiên ...
    võng" before "mạc do ĐTĐ), ..."), which must not be cut; a lettered list item may follow a heading.
    """
    if not heading or not NUMBERED_HEADING.match(heading):
        return None
    start = len(text) - len(text.lstrip())
    end = start + len(heading)
    if not text.startswith(heading, start) or not text[end:end + 1].isspace():
        return None
    rest = text[end:].lstrip()
    if not rest or rest[0].islower() and not LIST_ITEM.match(rest):
        return None
    return start, end


def split_units(text: str, heading: str | None = None) -> list[EvidenceUnit]:
    """Units of `text`; `heading` names the section label that may open it and becomes a unit of kind 'heading'."""
    opening = heading_span(text, heading)
    body = opening[1] if opening else 0
    lines = [[m.start(), m.end()] for m in re.compile(r'[^\n]+').finditer(text, body) if m.group().strip()]
    merged = []
    for a, b in lines:
        if merged:
            previous = text[merged[-1][0]:merged[-1][1]].rstrip()
            current = text[a:b].lstrip()
            # PDF extraction breaks sentences across lines; rejoin lowercase continuations.
            if (previous[-1] not in '.!?:;' and ' | ' not in previous and ' | ' not in current
                    and current[:1].islower()):
                merged[-1][1] = b
                continue
        merged.append([a, b])
    table_doc = any(' | ' in text[a:b] for a, b in merged)
    units = []
    if opening:
        units.append({'index': 0, 'start': opening[0], 'end': opening[1], 'text': text[opening[0]:opening[1]],
                      'kind': 'heading'})
    for a, b in merged:
        row = ' | ' in text[a:b]
        for sa, sb in ([(a, b)] if row else _sentences(text, a, b)):
            for ca, cb in _capped(text, sa, sb, MAX_ROW_CHARS if row else MAX_SENTENCE_CHARS, items=not row):
                while ca < cb and text[ca].isspace():
                    ca += 1
                while cb > ca and text[cb - 1].isspace():
                    cb -= 1
                piece = text[ca:cb]
                if cb - ca < 3 or SECTION_NUMBER.fullmatch(piece):
                    continue
                kind = ('table_row' if row else 'caption' if re.match(r'(?:Bảng|Table)\s*\d', piece)
                        else 'note' if table_doc and piece[0] in '*‡†-' else 'sentence')
                units.append({'index': len(units), 'start': ca, 'end': cb, 'text': piece, 'kind': kind})
    return units
