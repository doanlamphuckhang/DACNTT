"""Text normalization, contraction expansion, source abbreviations, language, and identifier helpers."""
from __future__ import annotations

from collections.abc import Mapping
import re
from typing import Any
import unicodedata

from dacntt.config import load_domain_lexicon
from dacntt.guardrails.checks import ENGLISH_MARKERS, VI_LETTERS, canonical, numbers
from dacntt.verification import nli

_LEXICON = load_domain_lexicon()

ANAPHOR = re.compile(
    r'^(?:(?:riêng|còn|với|đối với)\s+)?(?:điều này|việc này|xét nghiệm này|thuốc này|loại này|'
    r'các thời gian này|những thời gian này|nó|chúng)\b',
    re.I,
)
VERDICT = re.compile(r'^(?:(đúng|có|phải)|(sai|không|không phải))\s*[.!,]?$', re.I)
PROPOSITION = 'Theo tài liệu, mệnh đề sau đúng hay sai: '

WORD = re.compile(r'[^\W\d_]+')
NUMBER = re.compile(r'(?<![^\W\d_])\d+(?:[.,]\d+)?')

# Generic grammatical and measurement words excluded when distinguishing table column headers.
GENERIC = frozenset({
    '%', 'mg', 'mcg', 'g', 'gram', 'grams', 'gam', 'mmol', 'mol', 'dl', 'ml', 'l', 'lít', 'kg',
    'mm', 'mmhg', 'hg', 'cm', 'kcal', 'calo', 'calories', 'giờ', 'phút', 'ph', 'ngày', 'tuần',
    'tháng', 'năm', 'tuổi', 'lần', 'bữa', 'mũi', 'viên', 'đơn', 'vị', 'ui', 'iu', 'inch', 'inches',
    'ounce', 'ounces', 'oz', 'hours', 'hour', 'minutes', 'minute', 'days', 'day', 'weeks', 'week',
    'months', 'month', 'years', 'year', 'times', 'time', 'percent',
    'và', 'hoặc', 'hay', 'có', 'không', 'của', 'các', 'cho', 'trong', 'khi', 'từ', 'đến', 'là',
    'to', 'or', 'and', 'of', 'the', 'in', 'below', 'above', 'n', 'a',
})

# English contractions ("don't", "don’t", "can't", "cannot") normalized to explicit "not" for negation checks.
CONTRACTION = re.compile(r"(?<![^\W\d_])([^\W\d_]+?)n['’]t(?![^\W\d_])", re.I)
CONTRACTION_STEMS = {'ca': 'can', 'wo': 'will', 'sha': 'shall'}
CANNOT = re.compile(r'(?<![^\W\d_])(can)not(?![^\W\d_])', re.I)

# Medical abbreviations and multi-word terms externalized in configs/domain_lexicon.json.
SOURCE_ABBREVIATIONS = dict(_LEXICON['source_abbreviations'])
ABBREVIATION = re.compile(r'(?<![^\W\d_])(' + '|'.join(SOURCE_ABBREVIATIONS) + r')(?![^\W\d_])')
TERMS = tuple((re.compile(pat, re.I), repl) for pat, repl in _LEXICON['compound_terms'])

LIST_MARKER = re.compile(r'^\s*[a-zđ]\)\s*')

# Type 2 diabetes is the corpus scope; "típ 2" names the subject rather than a clinical measurement.
DIABETES_TYPE = re.compile(r'(?<![^\W\d_])(?:típ|týp|tuýp|typ|type)\s*\d(?!\d)', re.I)
SCOPE_TYPE_TEXT = re.compile(r'\s*(?<![^\W\d_])(?:típ|týp|tuýp|typ|type)\s*2(?![\d.,]\d|\d)', re.I)
TYPE_WORDS = {'type': 'típ', 'typ': 'típ', 'týp': 'típ', 'tuýp': 'típ'}
SCOPE_TYPE = ('típ', '2')

WORD_BEFORE = re.compile(r'([^\W\d_]+)\s*$')
# Hyphenated name digits ("SGLT-2", "GLP-1", "DPP-4") are part of the identifier, not measurements.
NAME_HYPHEN = re.compile(r'(?:^|\W)[^\W\d_]+[-\u2010\u2011]$')

# Sentences talking about the sources ("Tài liệu không đề cập ...") are meta-remarks, not medical claims.
ABOUT_SOURCES = re.compile(
    r'(?<![^\W\d_])(?:bằng chứng|tài liệu|dữ liệu)(?:\s+[^\W\d_]+){0,4}?\s+(?:không|chưa)\s+'
    r'(?:nêu|đề cập|ghi|nói|cung cấp|xác nhận|có (?:thông tin|dữ liệu|bằng chứng|nội dung))(?![^\W\d_])'
    r'|(?<![^\W\d_])không (?:có|thấy|tìm thấy) (?:thông tin|dữ liệu|bằng chứng)(?![^\W\d_])',
    re.I,
)

# Qualifying or concluding openers that cannot be silently omitted in strict display mode.
QUALIFIER = re.compile(
    r'^(?:tuy nhiên|tuy vậy|dù vậy|mặc dù|nhưng|song|ngoại trừ|trừ khi|trừ trường hợp|do đó|'
    r'vì vậy|vì thế|bởi vậy|như vậy|however|but|except|unless|therefore|thus)(?![^\W\d_])',
    re.I,
)

SENTENCE_BREAK = re.compile(r'(?<=[.;:!?])\s+|\s+-\s+')
CLAUSE_BREAK = re.compile(
    r';|(?<!\d)[,.]|[,.](?!\d)|(?<![^\W\d_])(?:và|hoặc|còn|nhưng|trong khi|and|or|but|while|whereas)(?![^\W\d_])'
)
RESPECTIVELY = re.compile(r'lần lượt|respectively')


def spelled_out(text: str) -> str:
    return ABBREVIATION.sub(lambda m: SOURCE_ABBREVIATIONS[m.group(1)], unicodedata.normalize('NFC', text))


def nli_pair(premise: str, hypothesis: str) -> tuple[str, str]:
    """Premise and hypothesis as scored by neural verifiers: expand source abbreviations and drop corpus-scope
    'típ 2' from the hypothesis only when the premise names no diabetes type."""
    premise, hypothesis = spelled_out(premise), spelled_out(hypothesis)
    if not DIABETES_TYPE.search(premise):
        hypothesis = re.sub(r'^\s+', '', SCOPE_TYPE_TEXT.sub('', hypothesis))
    return premise, hypothesis


def expanded(text: str) -> str:
    """NFC text with English negative contractions expanded ('don’t' -> 'do not')."""
    def write_out(match: re.Match[str]) -> str:
        stem = match.group(1)
        return f"{CONTRACTION_STEMS.get(stem.casefold(), stem)} not"
    return CANNOT.sub(lambda m: m.group(1) + ' not', CONTRACTION.sub(write_out, unicodedata.normalize('NFC', text)))


def tokens(text: str) -> set[str]:
    return {w.casefold() for w in WORD.findall(expanded(text))}


def whole_terms(text: str) -> str:
    text = unicodedata.normalize('NFC', text)
    for pattern, term in TERMS:
        text = pattern.sub(term, text)
    return text


def language(text: str, default: str | None = None) -> str:
    """'vi' or 'en', decided by Vietnamese diacritic words vs English function words.

    A text without a majority either way ("Statin, ezetimibe, PCSK9 inhibitor.") takes `default`, the language of
    the draft it belongs to; without a default the share of Vietnamese letters decides.
    """
    text = unicodedata.normalize('NFC', text).casefold()
    words = WORD.findall(text)
    vietnamese = sum(any(c in VI_LETTERS for c in w) for w in words)
    english = sum(w in ENGLISH_MARKERS for w in words)
    if vietnamese != english:
        return 'vi' if vietnamese > english else 'en'
    if default in ('vi', 'en'):
        return default
    letters = [c for c in text if c.isalpha()]
    return 'vi' if letters and sum(c in VI_LETTERS for c in letters) / len(letters) >= 0.05 else 'en'


def heading(doc: Mapping[str, Any]) -> str:
    """Source label and section title shown to the generator."""
    return f"{doc['source']} / {doc['title']}" if doc.get('source') else doc['title']


def number_names(text: str) -> set[tuple[str, str]]:
    """(preceding_word, canonical_number) pairs such as ('bảng', '15') or ('típ', '2')."""
    text = unicodedata.normalize('NFC', text).casefold()
    found = set()
    for match in NUMBER.finditer(text):
        word = WORD_BEFORE.search(text[:match.start()])
        if word:
            found.add((TYPE_WORDS.get(word.group(1), word.group(1)), canonical(match.group())))
    return found


def stated_values(text: str, heading_text: str) -> str:
    """Case-folded text with non-value identifier numbers blanked out (heading citations like 'Bảng 15',
    'Bộ Y tế 2020', hyphenated names like 'SGLT-2', and corpus-scope 'típ 2')."""
    names, held = number_names(heading_text), numbers(heading_text)
    text = unicodedata.normalize('NFC', text).casefold()

    def value(match: re.Match[str]) -> str:
        blank = ' ' * len(match.group())
        if NAME_HYPHEN.search(text[:match.start()]):
            return blank
        number = canonical(match.group())
        before, after = text[:match.start()].rstrip(), text[match.end():].lstrip()
        word = WORD_BEFORE.search(before)
        if word and (TYPE_WORDS.get(word.group(1), word.group(1)), number) == SCOPE_TYPE:
            return blank
        if number not in held:
            return match.group()
        named = word and (TYPE_WORDS.get(word.group(1), word.group(1)), number) in names
        bracketed = before.endswith('(') and after.startswith(')')
        year = len(number) == 4 and (bool(word) and word.group(1) == 'năm' or bracketed)
        return blank if named or year else match.group()

    return NUMBER.sub(value, text)


def premise_body(premise: Mapping[str, Any]) -> str:
    """Premise text without its leading heading prefix."""
    head = premise.get('heading')
    return premise['text'][len(head) + 2:] if head and premise['text'].startswith(head + ': ') else premise['text']


def unit_language(doc: Mapping[str, Any], unit: Mapping[str, Any]) -> str:
    if doc.get('language'):
        return doc['language']
    return language(f"{doc['title']} {unit['text']}" if unit['kind'] == 'table_row' else unit['text'])


def source_remarks(answer: str) -> int:
    """Count of sentences when every sentence of a draft is a meta-remark about missing sources, else 0."""
    bodies = [body for _, body in nli.claim_parts(answer)]
    return len(bodies) if bodies and all(ABOUT_SOURCES.search(body) for body in bodies) else 0
