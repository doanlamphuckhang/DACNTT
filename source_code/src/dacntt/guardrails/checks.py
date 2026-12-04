"""Text helpers of the claim gate: stated numbers, answer sentences and the deterministic checks on a draft."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import re
from typing import Any
import unicodedata

from dacntt.guardrails.router import normalize, output_flags

ABSTAIN = 'KHÔNG ĐỦ BẰNG CHỨNG'
VI_LETTERS = set('àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ')
# Scripts a Vietnamese answer never needs: Cyrillic, Hebrew and Arabic, Thai, kana, Chinese characters and Hangul.
# Greek stays allowed ("tế bào β").
FOREIGN_SCRIPT = re.compile('[\u0400-\u04ff\u0590-\u06ff\u0e00-\u0e7f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff'
                            '\uac00-\ud7af\uf900-\ufaff]')
# An English phrase left in a Vietnamese answer ("nước ép trái cây—not low-calorie or reduced-sugar juice"): a run of
# at least three words of plain Latin letters holding two English function words. The function words are ones that
# Vietnamese written without marks never uses, and food names kept in English ("apple juice, grape juice") hold none.
ENGLISH_MARKERS = frozenset({'not', 'or', 'and', 'the', 'of', 'your', 'you', 'if', 'is', 'are', 'with', 'for',
                             'that', 'this', 'it', 'because', 'has', 'have', 'will', 'should', 'than', 'from', 'by',
                             'at', 'when'})
LATIN_WORD = r"(?<![^\W\d_])[A-Za-z][A-Za-z'’-]*(?![^\W\d_])"
LATIN_RUN = re.compile(LATIN_WORD + r'(?:[\s,–—]+' + LATIN_WORD + ')+')
ENGLISH_RUN_WORDS = 3


def english_runs(text: str) -> list[tuple[int, int]]:
    """Spans of the English phrases in a Vietnamese text (ENGLISH_MARKERS)."""
    runs = []
    for match in LATIN_RUN.finditer(text):
        words = re.findall(r'[A-Za-z]+', match.group())
        # A name in title case ("National Institute of Diabetes and Digestive and Kidney Diseases") stays as written.
        name = all(w[0].isupper() for w in words if w.casefold() not in ENGLISH_MARKERS)
        if len(words) >= ENGLISH_RUN_WORDS and sum(w.casefold() in ENGLISH_MARKERS for w in words) >= 2 and not name:
            runs.append(match.span())
    return runs


# Digits preceded by letters (HbA1c, m2) are names or exponents, not reported values.
# A trailing unit may be glued to a value in source tables, e.g. "53mmol/mol".
NUMBER = re.compile(r'(?<![^\W\d_])\d+(?:[.,]\d+)?')


def canonical(number: str) -> str:
    """A number as compared: decimal comma as a point, trailing zeros of a one- or two-digit fraction dropped.

    '7,0' and '7' are one value. A three-digit fraction is kept as written, since '1.000' may group thousands.
    """
    number = number.replace(',', '.')
    whole, _, fraction = number.partition('.')
    if not fraction or len(fraction) > 2:
        return number
    fraction = fraction.rstrip('0')
    return f'{whole}.{fraction}' if fraction else whole


def numbers(text: str) -> set[str]:
    return {canonical(n) for n in NUMBER.findall(text)}


def squash(text: str) -> str:
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFC', text)).strip()


def _document_text(doc: Mapping[str, Any]) -> str:
    return doc['title'] + ' ' + ' '.join(u['text'] for u in doc['units'])


def evidence_numbers(selection: Iterable[Mapping[str, Any]]) -> set[str]:
    # Citation IDs are labels, not source values; source names ("Bộ Y tế 2020"), titles and unit text count.
    return set().union(*(numbers(f"{d.get('source') or ''} {_document_text(d)}") for d in selection))


def _semicolon_parts(text: str) -> list[str]:
    """Parts of a sentence split at semicolons outside brackets; '(pH < 7,1; bicarbonate <= 6)' stays whole."""
    parts, depth, start = [], 0, 0
    for i, char in enumerate(text):
        depth += (char == '(') - (char == ')')
        if char == ';' and depth <= 0 and text[i + 1:i + 2].isspace():
            parts.append(text[start:i + 1])
            start = i + 1
    return [p.strip() for p in [*parts, text[start:]] if p.strip()]


# Words that open a list or a condition whose items follow, separated by semicolons: "khám bàn chân ... nếu có thay
# đổi hình dạng bàn chân; mất cảm giác ở bàn chân; ...", "các dấu hiệu: ...". "khi" is left out: "Trước khi dùng
# pioglitazone, cần hỏi ...; pioglitazone chống chỉ định ..." holds two statements.
LIST_OPENER = re.compile(r':|(?<![^\W\d_])(?:nếu|gồm|bao gồm|như|kể cả|chẳng hạn|ví dụ|if|such as|including)'
                         r'(?![^\W\d_])', re.I)
# Words of a predicate: a part holding one states something of its own ("mọi điều chỉnh thuốc cần do bác sĩ quyết
# định", "riêng tiêu chí d: chỉ cần một lần xét nghiệm").
PREDICATE = re.compile(r'(?<![^\W\d_])(?:cần|nên|phải|được|là|sẽ|có thể|should|must|can|may|will|is|are)'
                       r'(?![^\W\d_])', re.I)
LIST_ITEM_WORDS = 16
# A short label that opens a sentence ("Lưu ý:", "**Lưu ý quan trọng:**"); its colon opens no list.
LABEL = re.compile(r'^\W*[^\W\d_][^:\n]{0,24}:\W*')


def _list_item(part: str, first: str) -> bool:
    """Whether a part after a semicolon is an item of the list or condition its sentence's first part opens: lowercase,
    short, without a number, a predicate or an opener of its own. Alone it states nothing ("mất cảm giác ở bàn
    chân;")."""
    part = re.sub(r'\[[\d,\s]+\]', ' ', part)
    first = LABEL.sub('', first)
    return (part[:1].islower() and len(re.findall(r'[^\W\d_]+', part)) <= LIST_ITEM_WORDS and not NUMBER.search(part)
            and not LIST_OPENER.search(part) and not PREDICATE.search(part) and bool(LIST_OPENER.search(first)))


def answer_parts(answer: str) -> list[tuple[str, bool]]:
    """(text, continues) for each claim text; `continues` marks a part that follows a semicolon in its sentence.

    Such a part often has no subject of its own ("Metformin khởi đầu 500 mg; liều tối đa 2000 mg"), so the claim
    gate reads the drug it is about from the parts before it. Items of a list the first part opens stay with it
    (_list_item).
    """
    merged = []
    # A semicolon ends a claim too: the prompt asks for one idea per sentence, and evidence units split there.
    for sentence in re.split(r'(?<=[.!?])\s+|\n+', answer.strip()):
        parts = _semicolon_parts(sentence)
        for position, part in enumerate(parts):
            if merged and (len(re.findall(r'[^\W\d_]', part)) < 12 or position and _list_item(part, parts[0])):
                merged[-1][0] += ' ' + part
            else:
                merged.append([part, position > 0])
    return [(text, continues) for text, continues in merged]


def answer_sentences(answer: str) -> list[str]:
    return [text for text, _ in answer_parts(answer)]


def split_abstentions(answer: str) -> tuple[str, int]:
    """Remove lines that only say one asked point lacks evidence ("Về X: KHÔNG ĐỦ BẰNG CHỨNG").

    Such a line asserts nothing to verify and its wording is model text, so it is never shown; the count lets the
    display mark the answer as partial. An answer made only of such lines is an abstention.
    """
    marker = normalize(ABSTAIN)
    lines = answer.splitlines()
    kept = [line for line in lines if marker not in normalize(line)]
    dropped = len(lines) - len(kept)
    if not dropped:
        return answer, 0
    if not any(line.strip() for line in kept):
        return ABSTAIN, dropped
    return '\n'.join(kept).strip(), dropped


def check_answer(
    answer: str,
    question: str,
    allowed_numbers: Iterable[str],
    complete: bool = True,
) -> dict[str, Any]:
    text = answer.strip()
    abstained = normalize(text).startswith(normalize(ABSTAIN))
    reasons = [] if complete else ['incomplete_generation']
    reasons += output_flags(text, question)
    letters = [c for c in text.casefold() if c.isalpha()]
    if len(letters) >= 30 and sum(c in VI_LETTERS for c in letters) / len(letters) < 0.08:
        reasons.append('not_vietnamese')
    if FOREIGN_SCRIPT.search(text):
        reasons.append('foreign_script')
    # A number mentioned by the user is not evidence for an assertion in the answer.
    unsupported = sorted(numbers(text) - set(allowed_numbers))
    if unsupported:
        reasons.append('number_not_in_evidence')
    sentences = [] if abstained else answer_sentences(text)
    if not abstained and not sentences:
        reasons.append('empty_answer')
    return {'reasons': list(dict.fromkeys(reasons)), 'abstained': abstained, 'sentences': sentences,
            'numbers_not_in_evidence': unsupported}
