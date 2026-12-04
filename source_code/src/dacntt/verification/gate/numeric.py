"""Bilingual numeric value, canonical unit, comparison operator extraction, and numeric conflict invariants."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import re
import unicodedata

from dacntt.config import load_domain_lexicon
from dacntt.guardrails.checks import canonical
from .text import NUMBER

_LEXICON = load_domain_lexicon()

OCLOCK = re.compile(r"(?<=\d)\s*o['\u2019]clock\b")
MM_HG = re.compile(r'(?<![^\W\d_])mm\s+hg(?![^\W\d_])')
SLASH = re.compile(r'\s*/\s*')
UNIT_WORD = re.compile(r'\s*(?:%|[^\W\d_]+(?:/[^\W\d_]+)*)')

# Bilingual comparison operators matched longest-first before or after a number.
LEADING = {
    '<=': 'le', '=<': 'le', '\u2264': 'le', '>=': 'ge', '=>': 'ge', '\u2265': 'ge', '<': 'lt', '>': 'gt',
    'không vượt quá': 'le', 'không quá': 'le', 'nhỏ hơn hoặc bằng': 'le', 'lớn hơn hoặc bằng': 'ge',
    'ít nhất': 'ge', 'tối thiểu': 'ge', 'không dưới': 'ge', 'không thấp hơn': 'ge', 'không ít hơn': 'ge',
    'tối đa': 'le', 'không cao hơn': 'le', 'không lớn hơn': 'le', 'không vượt': 'le',
    'nhỏ hơn': 'lt', 'thấp hơn': 'lt', 'ít hơn': 'lt', 'dưới': 'lt',
    'lớn hơn': 'gt', 'cao hơn': 'gt', 'nhiều hơn': 'gt', 'vượt quá': 'gt', 'trên': 'gt',
    'less than or equal to': 'le', 'no more than': 'le', 'not more than': 'le', 'not exceeding': 'le',
    'at most': 'le', 'up to': 'le', 'greater than or equal to': 'ge', 'no less than': 'ge', 'not less than': 'ge',
    'at least': 'ge', 'less than': 'lt', 'lower than': 'lt', 'fewer than': 'lt', 'younger than': 'lt',
    'below': 'lt', 'under': 'lt', 'more than': 'gt', 'greater than': 'gt', 'higher than': 'gt', 'older than': 'gt',
    'exceeding': 'gt', 'above': 'gt', 'over': 'gt',
}

TRAILING = {
    'trở lên': 'ge', 'trở đi': 'ge', 'trở xuống': 'le',
    'or above': 'ge', 'or more': 'ge', 'or higher': 'ge', 'or greater': 'ge', 'or older': 'ge', 'or over': 'ge',
    'and above': 'ge', 'and older': 'ge', 'and over': 'ge', 'and up': 'ge',
    'or below': 'le', 'or less': 'le', 'or lower': 'le', 'or fewer': 'le', 'or younger': 'le', 'or under': 'le',
    'and below': 'le', 'and under': 'le',
    'hoặc cao hơn': 'ge', 'hoặc lớn hơn': 'ge', 'hoặc nhiều hơn': 'ge', 'hoặc hơn': 'ge',
    'hoặc thấp hơn': 'le', 'hoặc nhỏ hơn': 'le', 'hoặc ít hơn': 'le',
    'of age or older': 'ge', 'of age and older': 'ge', 'of age or over': 'ge',
    'of age or younger': 'le', 'of age and younger': 'le', 'of age or under': 'le',
}

# Bound adverbs that may precede a short verb phrase ("tối thiểu cần ăn 130g").
FLOATING = {'tối thiểu': 'ge', 'ít nhất': 'ge', 'tối đa': 'le', 'at least': 'ge', 'at most': 'le'}
FLOATING_GAP = re.compile(r'(?<![^\W\d_])(' + '|'.join(map(re.escape, FLOATING)) + r')((?:\s+[^\W\d_]+){1,2})$')

# English "over 6 months" is a duration span, not a lower bound (unlike "over 40 years old").
OVER_AT_END = re.compile(r'(?<![^\W\d_])over$', re.I)
DURATION_AFTER = re.compile(r'\s*(?:months?|weeks?|days?)(?![^\W\d_])', re.I)

RANGE_AFTER = re.compile(r'\s*(?:-|\u2013|\u2014|đến|tới|to)\s*\d', re.I)
RANGE_BEFORE = re.compile(
    r'(?<![^\W\d_])\d+(?:[.,]\d+)?(?:\s*(?:%|[^\W\d_]+(?:/[^\W\d_]+)*))?\s*(?:-|\u2013|\u2014|đến|tới|to)\s*$',
    re.I,
)

# Canonical bilingual unit map from configs/domain_lexicon.json.
UNIT_NAMES = dict(_LEXICON['unit_names'])
UNIT_HEAD = re.compile(r'\s*(?:-\s*)?(%|đơn vị|[^\W\d_]+)')
UNIT_TAIL = re.compile(
    r'(?:\s*/\s*|\s+(?:per|a|an|each|every|mỗi|một|trên|hàng|hằng)\s+'
    r'|\s+(?=(?:daily|weekly|monthly|yearly)(?![^\W\d_])))(đơn vị|[^\W\d_]+)'
)
AGE_BEFORE = re.compile(r'(?<![^\W\d_])(?:aged|age of|ages|age)\s*$')
WEIGHT_WORDS = re.compile(r'\s+(?:cân nặng|thể trọng|trọng lượng cơ thể|(?:of\s+)?body\s+weight)(?![^\W\d_])')

# Dual-unit clinical restatements: "<3,9 mmol/L hay 70 mg/dL", "<7,0 mmol/L (126 mg/dL)".
EQUIVALENT_GAP = re.compile(r'\s*(?:%|[^\W\d_]+)(?:\s*/\s*[^\W\d_]+)*\s*(?:\(|hay|hoặc|tức là|tức|or|i\.e\.|=)\s*\(?\s*')

# Implicit singular "1 <unit>" phrasings ("within an hour", "trong vòng một giờ", "one tablet"), excluding rate
# denominators like "10 minutes a day".
SINGULAR_ONE = re.compile(
    r'(?<![^\W\d_])(?:(?:within|in|after|before|for|about|around|trong\s+vòng|sau|trước|khoảng|mất)\s+(?:an?|one|một)'
    r'|(?:one|một))\s+(hour|day|week|month|year|giờ|ngày|tuần|tháng|năm|lần|time|viên|tablet|mũi|injection)(?![^\W\d_])',
    re.I,
)

COMPARISON_WORDS = frozenset(w for phrase in (*LEADING, *TRAILING) for w in phrase.split() if w.isalpha())
DIRECTION = {'lt': 'below', 'le': 'below', 'gt': 'above', 'ge': 'above'}


def _clean(text: str) -> str:
    """Normalize whitespace, case, clock hours, and 'mm Hg' -> 'mmhg'."""
    text = OCLOCK.sub(' hours', re.sub(r'\s+', ' ', unicodedata.normalize('NFC', text)).casefold())
    return MM_HG.sub('mmhg', text)


def _phrase_at_end(text: str, phrases: Mapping[str, str]) -> str | None:
    for phrase in sorted(phrases, key=len, reverse=True):
        if text.endswith(phrase) and (not phrase[0].isalpha() or not text[:-len(phrase)][-1:].isalpha()):
            return phrases[phrase]
    return None


def _phrase_at_start(text: str, phrases: Mapping[str, str]) -> str | None:
    for phrase in sorted(phrases, key=len, reverse=True):
        if text.startswith(phrase) and not text[len(phrase):len(phrase) + 1].isalpha():
            return phrases[phrase]
    return None


def _unit_after(text: str, position: int) -> str | None:
    head = UNIT_HEAD.match(text, position)
    if not head or head.group(1) not in UNIT_NAMES:
        return None
    names, position = [UNIT_NAMES[head.group(1)]], head.end()
    while True:
        weight = WEIGHT_WORDS.match(text, position) if names[-1] == 'kg' else None
        if weight:
            position = weight.end()
        tail = UNIT_TAIL.match(text, position)
        if not tail or tail.group(1) not in UNIT_NAMES:
            return '/'.join(names)
        names.append(UNIT_NAMES[tail.group(1)])
        position = tail.end()


def number_units(text: str) -> list[tuple[str, str | None]]:
    """(canonical_number, canonical_unit_or_None) for each number in cleaned text, propagating range units."""
    matches = list(NUMBER.finditer(text))
    units = [_unit_after(text, m.end()) or ('year' if AGE_BEFORE.search(text[:m.start()]) else None) for m in matches]
    for i in range(len(matches) - 2, -1, -1):
        if units[i] is None and RANGE_AFTER.match(text, matches[i].end()):
            units[i] = units[i + 1]
    return [(canonical(m.group()), unit) for m, unit in zip(matches, units)]


def quantities(text: str) -> dict[str, frozenset[str]]:
    """Map each canonical number to the set of canonical units attached to it."""
    found: dict[str, set[str]] = {}
    for number, unit in number_units(_clean(text)):
        found.setdefault(number, set()).update({unit} if unit else set())
    return {number: frozenset(values) for number, values in found.items()}


def number_unit_pairs(text: str) -> set[tuple[str, str]]:
    """Canonical (number, unit) pairs present in `text`."""
    return {(n, u) for n, units in quantities(text).items() for u in units}


def implicit_one_units(text: str) -> frozenset[str]:
    """Canonical units stated implicitly with singular 'a/an/one/một' (e.g. 'within an hour' -> {'hour'})."""
    return frozenset(UNIT_NAMES[m.group(1).casefold()] for m in SINGULAR_ONE.finditer(_clean(text))
                     if m.group(1).casefold() in UNIT_NAMES)


def relations(text: str) -> dict[str, frozenset[str]]:
    """Comparison class of every number: lt, le, gt, ge, range, or eq."""
    text = _clean(text)
    found: dict[str, set[str]] = {}
    previous: tuple[int, str | None, str | None] | None = None
    units = [unit for _, unit in number_units(text)]
    for k, match in enumerate(NUMBER.finditer(text)):
        before, after = text[:match.start()].rstrip(), text[match.end():]
        classes: set[str] = set()
        leading = _phrase_at_end(before, LEADING)
        if not leading and before.endswith(':') and before[:-1].rstrip()[-1:].isalpha():
            leading = _phrase_at_end(before[:-1].rstrip(), LEADING)
        if not leading:
            gap = FLOATING_GAP.search(before)
            leading = FLOATING[gap.group(1)] if gap else None
        if not leading and previous and SLASH.fullmatch(text[previous[0]:match.start()]):
            leading = previous[1]
        if (not leading and previous and previous[1] and units[k] and previous[2] and units[k] != previous[2]
                and EQUIVALENT_GAP.fullmatch(text[previous[0]:match.start()])):
            leading = previous[1]
        if leading == 'gt' and OVER_AT_END.search(before) and DURATION_AFTER.match(after):
            leading = None
        previous = (match.end(), leading, units[k])
        if leading:
            classes.add(leading)
        offsets, position = [0], 0
        for _ in range(2):
            word = UNIT_WORD.match(after, position)
            if not word:
                break
            position = word.end()
            offsets.append(position)
        for offset in offsets:
            trailing = _phrase_at_start(after[offset:].lstrip(), TRAILING)
            if trailing:
                classes.add(trailing)
                break
        if not classes and (RANGE_BEFORE.search(text[:match.start()])
                            or any(RANGE_AFTER.match(after, offset) for offset in offsets[:2])):
            classes.add('range')
        found.setdefault(canonical(match.group()), set()).update(classes or {'eq'})
    return {number: frozenset(classes) for number, classes in found.items()}


def unit_conflicts(claim: str, source: str) -> list[str]:
    """Numbers both texts state with units, where the claim's unit is not among the source's."""
    stated = dict(quantities(source))
    implicit = implicit_one_units(source)
    if implicit and '1' not in stated:
        stated['1'] = implicit
    return sorted(n for n, units in quantities(claim).items() if units and stated.get(n) and not units <= stated[n])


def relation_conflicts(claim: str, source: str) -> list[str]:
    """Numbers bounded in opposite directions ('< 7%' vs '>= 7%')."""
    stated = relations(source)

    def directions(classes: Iterable[str]) -> set[str]:
        return {DIRECTION[c] for c in classes if c in DIRECTION}

    return sorted(
        n for n, classes in relations(claim).items()
        if n in stated and directions(classes) and directions(stated[n])
        and not directions(classes) & directions(stated[n])
    )


def relation_differs(claim: str, source: str) -> list[str]:
    """Numbers whose comparison class in the claim is not contained in the source's."""
    stated = relations(source)
    return sorted(n for n, classes in relations(claim).items() if n in stated and not classes <= stated[n])


def relation_gaps(claim: str, source: str) -> list[str]:
    """Non-opposite comparison mismatches (dropped/added bound or range vs bound): unconfirmed, not conflict."""
    opposite = set(relation_conflicts(claim, source))
    return [n for n in relation_differs(claim, source) if n not in opposite]
