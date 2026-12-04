"""Drug entity matching, negation/polarity invariants, and lexical topicality overlap."""
from __future__ import annotations

from collections.abc import Mapping
import re
from typing import Any
import unicodedata

from dacntt.config import load_domain_lexicon
from dacntt.guardrails.checks import canonical, numbers, squash
from .numeric import COMPARISON_WORDS, LEADING
from .text import GENERIC, RESPECTIVELY, SENTENCE_BREAK, WORD, expanded, spelled_out, stated_values, tokens, whole_terms

_LEXICON = load_domain_lexicon()

# Grammatical stop words excluded from content-word overlap and attribution checks.
FUNCTION_WORDS = COMPARISON_WORDS | {
    'là', 'có', 'được', 'bị', 'và', 'hoặc', 'hay', 'của', 'các', 'những', 'mọi', 'cho', 'trong', 'khi', 'từ',
    'đến', 'tới', 'với', 'ở', 'tại', 'theo', 'thì', 'mà', 'này', 'đó', 'nào', 'cần', 'nên', 'phải', 'đạt', 'giữ',
    'mức', 'khoảng', 'bảng', 'tài', 'liệu', 'hướng', 'dẫn', 'bộ', 'tế', 'người', 'bệnh', 'nhân', 'nhóm', 'đối',
    'tượng', 'trường', 'hợp', 'tương', 'ứng', 'như', 'gồm', 'vào', 'lúc', 'thuộc', 'ghi', 'nêu', 'cột', 'hàng',
    'giá', 'trị', 'mục', 'tiêu', 'đái', 'tháo', 'đường', 'đtđ', 'típ', 'cũng', 'đều', 'về',
    'the', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'of', 'for', 'in', 'on', 'at', 'to', 'with', 'and',
    'or', 'as', 'by', 'from', 'per', 'that', 'this', 'these', 'those', 'should', 'must', 'can', 'may', 'will',
    'has', 'have', 'it', 'its', 'their', 'which', 'who', 'when', 'than', 'level', 'levels', 'value', 'values',
    'table', 'according', 'people', 'person', 'patients', 'patient', 'adults', 'adult', 'diabetes', 'type',
}

NEGATED_COMPARISON = re.compile(
    '|'.join(re.escape(p) for p in sorted(LEADING, key=len, reverse=True) if re.search(r'\b(?:không|no|not)\b', p)),
    re.I,
)
NEGATION = re.compile(
    r"(?<![^\W_])(?:không|chưa|chẳng|chả|đừng|cấm|tránh|not|no|never|without|none|cannot|"
    r"avoid|neither|nor)(?![^\W_])|n't"
    r"|(?<![^\W_])bất(?=\s+dung\s+nạp(?![^\W_]))",
    re.I,
)
# Non-negating idiomatic uses ("chẳng hạn", yes-no "... hay không", "whether or not", "... không?").
NOT_NEGATION = re.compile(
    r'(?<![^\W_])chẳng\s+hạn(?![^\W_])|(?<![^\W_])whether\s+or\s+not(?![^\W_])'
    r'|(?<![^\W_])(?:hay|hoặc|or)\s+(?:không|not)'
    r'(?=\s*(?:[,.;:?!)]|$|(?:và|còn|nhưng|and|but)(?![^\W_])))'
    r'|(?<![^\W_])không(?=\s*\?)',
    re.I,
)
SAME_NEGATION = {"n't": 'not', 'bất': 'không'}
ASKED_CLAUSE = re.compile(r'((?<![^\W_])liệu(?![^\W_])[^,.;:?!]*?)\s+không(?=\s*(?:[,.;:?!)]|$))', re.I)
NEGATED_PHRASE = re.compile(r'(?<![^\W_])(?:không|chưa|not|no|without)\s+[^\W\d_]+\s+[^\W\d_]+(?![^\W_])', re.I)

DRUG_NAMES = frozenset(_LEXICON['drug_names'])
DRUG_ALIASES = dict(_LEXICON['drug_aliases'])
OPPOSITE = dict(_LEXICON['opposite_words'])

MIN_SHARED_WORDS = 0.5
CONFLICT_SHARED_WORDS = 0.7
UNRELATED = {'few_shared_words'}
OTHER_SUBJECT = {'names_other_drug'}

NEGATORS = frozenset({'không', 'chưa', 'chẳng', 'chả', 'đừng', 'tránh', 'cấm', 'not', 'no', 'never', 'without'})
SCOPE_BREAK = re.compile(r'[,;:()\[\]!?]|\.(?!\d)|\s-\s')


def without_false_negations(text: str) -> str:
    return NOT_NEGATION.sub(' ', ASKED_CLAUSE.sub(r'\1', expanded(text)))


def negation_words(text: str) -> set[str]:
    text = NEGATED_COMPARISON.sub(' ', without_false_negations(text))
    return {SAME_NEGATION.get(w.casefold(), w.casefold()) for w in NEGATION.findall(text)}


def outside_title(claim: str, title: str) -> str:
    """Remove negated scope phrases stated in the table title (e.g. 'không có thai' / 'không mang thai')."""
    scope = squash(whole_terms(title)).casefold()

    def keep(match: re.Match[str]) -> str:
        phrase = re.escape(squash(match.group()).casefold())
        return ' ' if re.search(rf'(?<![^\W_]){phrase}(?![^\W_])', scope) else match.group()

    return NEGATED_PHRASE.sub(keep, whole_terms(unicodedata.normalize('NFC', claim)))


def uncovered_words(claim: str, source: str) -> list[str]:
    words = {w for w in tokens(claim) if len(w) > 1} - FUNCTION_WORDS - NEGATORS - negation_words(claim)
    return sorted(words - tokens(source))


def drug_names(text: str) -> set[str]:
    """Canonical drug and drug-class names mentioned in `text`."""
    words = tokens(text)
    words |= {w[:-1] for w in words if w.endswith('s')}
    return {DRUG_ALIASES.get(w, w) for w in words} & DRUG_NAMES


def shared_words(claim: str, source: str) -> float:
    """Share of `claim`'s content words present in `source`, with abbreviations and compound terms normalized."""
    claim, source = whole_terms(spelled_out(claim)), whole_terms(spelled_out(source))
    words = {w for w in tokens(claim) if len(w) > 1} - FUNCTION_WORDS - NEGATORS - negation_words(claim)
    if not words:
        return 1.0
    return 1 - len(uncovered_words(claim, source)) / len(words)


def phrase_marks(text: str) -> dict[tuple[str, ...], set[tuple[bool, str | None]]]:
    """Adjacent content-word bigrams paired with the negation and direction modifier immediately preceding them."""
    marks: dict[tuple[str, ...], set[tuple[bool, str | None]]] = {}
    for clause in SCOPE_BREAK.split(whole_terms(spelled_out(without_false_negations(text)))):
        words = [w.casefold() for w in WORD.findall(clause)]
        for i in range(len(words) - 1):
            pair = words[i:i + 2]
            if any(len(w) < 2 or w in FUNCTION_WORDS or w in NEGATORS or w in OPPOSITE for w in pair):
                continue
            before = [w for w in words[:i] if w not in FUNCTION_WORDS or w in NEGATORS or w in OPPOSITE][-2:]
            direction = next((w for w in reversed(before) if w in OPPOSITE), None)
            marks.setdefault(tuple(pair), set()).add((any(w in NEGATORS for w in before), direction))
    return marks


def content_count(text: str) -> int:
    return len({w for w in tokens(text) if len(w) > 1} - FUNCTION_WORDS - NEGATORS - negation_words(text))


def same_statement(claim: str, source: str) -> bool:
    """Whether one text covers at least CONFLICT_SHARED_WORDS of the other's content words."""
    return max(shared_words(claim, source), shared_words(source, claim)) >= CONFLICT_SHARED_WORDS


def polarity_flipped(claim: str, source: str) -> bool:
    """Whether `source` states the claim's content with an opposite direction word or opposite clause negation."""
    stated = phrase_marks(source)
    for pair, uses in phrase_marks(claim).items():
        found = stated.get(pair)
        if found and any(d and all(other == OPPOSITE[d] for _, other in found) for _, d in uses):
            return True
    sentences = [part for part in SENTENCE_BREAK.split(source) if part.strip()] or [source]
    nearest = max(sentences, key=lambda part: shared_words(claim, part))
    if negation_words(claim) == negation_words(nearest):
        return False

    def clauses(text: str) -> list[str]:
        return [part for part in SCOPE_BREAK.split(text) if content_count(part) >= 2]

    def unnegated_elsewhere(first: str, second: str) -> bool:
        for part in clauses(first):
            if not negation_words(part):
                continue
            holding = [other for other in clauses(second) if shared_words(part, other) >= CONFLICT_SHARED_WORDS]
            if holding and not any(negation_words(other) for other in holding):
                return True
        return False

    return unnegated_elsewhere(claim, source) or unnegated_elsewhere(source, claim)


def related_flip(claim: str, source: str) -> bool:
    """Whether a sentence inside `source` both flips `claim`'s polarity and is about the same statement."""
    return any(polarity_flipped(claim, part) and same_statement(claim, part)
               for part in SENTENCE_BREAK.split(source) if part.strip())


PROSE_CLAUSE_BREAK = re.compile(
    r'[;:]|(?<!\d)[,.]|[,.](?!\d)|(?<![^\W\d_])(?:và(?:\s*/\s*(?:hoặc|hay))?|hoặc|còn|nhưng|trong khi|and|or|but|while|whereas)(?![^\W\d_])',
    re.I,
)
_VALUE_STOP = FUNCTION_WORDS | GENERIC | NEGATORS
_WORD_OR_NUM = re.compile(r'\d+(?:[.,]\d+)?|[^\W\d_]+')


def _clause_words(text: str) -> set[str]:
    """Content words of a clause, abbreviations and compound terms normalized."""
    return {w for w in tokens(whole_terms(spelled_out(text))) if len(w) > 1} - _VALUE_STOP


def _local_words(clause: str, target: str, radius: int = 4) -> set[str]:
    """Content words within `radius` tokens of each occurrence of the number `target` in `clause`."""
    words = _WORD_OR_NUM.findall(whole_terms(spelled_out(clause)).casefold())
    found: set[str] = set()
    for i, word in enumerate(words):
        if word[0].isdigit() and canonical(word) == target:
            window = words[max(0, i - radius):min(len(words), i + radius + 1)]
            found |= {w for w in window if not w[0].isdigit() and len(w) > 1 and w not in _VALUE_STOP}
    return found


def _misbound_numbers(
    claim_values: str,
    segments: list[tuple[set[str], set[str], str]],
) -> set[str]:
    """Numbers of the claim that sit, in the source, in a segment other than the one whose distinctive words the
    claim gives them. `segments` are (numbers, content words, text) of the source's units or clauses."""
    if len(segments) < 2:
        return set()
    bad: set[str] = set()
    for claim_clause in PROSE_CLAUSE_BREAK.split(claim_values):
        clause_numbers = numbers(claim_clause)
        if not clause_numbers:
            continue
        claim_words = _clause_words(claim_clause)
        if not claim_words:
            continue
        for number in sorted(clause_numbers):
            holders = [(words, text) for found, words, text in segments if number in found]
            others = [(words, text) for found, words, text in segments if number not in found]
            if not holders or not others:
                continue
            holder_words = set().union(*(words for words, _ in holders))
            other_words = set().union(*(words for words, _ in others))
            holder_only, other_only = holder_words - other_words, other_words - holder_words
            if holder_only and other_only and claim_words & other_only and not claim_words & holder_only:
                bad.add(number)
                continue
            near_claim = _local_words(claim_clause, number)
            if near_claim:
                near_holders = set().union(*(_local_words(text, number) for _, text in holders))
                near_others = set().union(*(_local_words(text, other) for _, text in others for other in numbers(text)))
                # Words found anywhere in the holder or other segments are left out, so shared sentence nouns never
                # decide.
                near_holder_only, near_other_only = near_holders - other_words, near_others - holder_words
                if (near_holder_only and near_other_only and near_claim & near_other_only
                        and not near_claim & near_holder_only):
                    bad.add(number)
    return bad


def value_binding_conflicts(claim: str, premise: Mapping[str, Any]) -> list[str]:
    """Prose counterpart of table column alignment: flag numbers paired with another numeric unit/clause's distinctive
    attribute (e.g. swapped systolic/diastolic BP thresholds, swapped male/female cutoffs, or mixed list criteria)."""
    if premise.get('kind') == 'bound_row' or ' | ' in premise.get('source_text', ''):
        return []
    head = premise.get('heading', '')
    claim_values = stated_values(claim, head)
    if RESPECTIVELY.search(claim_values) or not numbers(claim_values):
        return []
    units = premise.get('unit_texts') or [premise.get('source_text', premise['text'])]
    bad: set[str] = set()
    # 1. Cross-unit binding (keeps each unit intact across parenthetical commas, catching mixed list criteria).
    unit_segments = [(numbers(values), _clause_words(values), values)
                     for unit in units if numbers(values := stated_values(unit, head))]
    bad |= _misbound_numbers(claim_values, unit_segments)
    # 2. Clause-level binding across the whole premise (catches swapped paired thresholds inside one sentence,
    #    e.g. systolic vs diastolic, without hiding numbers that also appear in sibling units of a window).
    clause_segments = [
        (found, _clause_words(clause), clause)
        for unit_text in units
        for sentence in SENTENCE_BREAK.split(stated_values(unit_text, head))
        for clause in PROSE_CLAUSE_BREAK.split(sentence)
        if (found := numbers(clause))
    ]
    bad |= _misbound_numbers(claim_values, clause_segments)
    return sorted(bad)
