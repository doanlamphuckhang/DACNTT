"""Text helpers of the claim gate: stated numbers, answer sentences and the deterministic checks on a draft."""
import re
import unicodedata

from answer_guard import normalize, output_flags

ABSTAIN = 'KHÔNG ĐỦ BẰNG CHỨNG'
VI_LETTERS = set('àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ')
# Scripts a Vietnamese answer never needs: Cyrillic, Hebrew and Arabic, Thai, kana, Chinese characters and Hangul.
# Greek stays allowed ("tế bào β").
FOREIGN_SCRIPT = re.compile('[\u0400-\u04ff\u0590-\u06ff\u0e00-\u0e7f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff'
                            '\uac00-\ud7af\uf900-\ufaff]')
# Digits preceded by letters (HbA1c, m2) are names or exponents, not reported values.
# A trailing unit may be glued to a value in source tables, e.g. "53mmol/mol".
NUMBER = re.compile(r'(?<![^\W\d_])\d+(?:[.,]\d+)?')


def canonical(number):
    """A number as compared: decimal comma as a point, trailing zeros of a one- or two-digit fraction dropped.

    '7,0' and '7' are one value. A three-digit fraction is kept as written, since '1.000' may group thousands.
    """
    number = number.replace(',', '.')
    whole, _, fraction = number.partition('.')
    if not fraction or len(fraction) > 2:
        return number
    fraction = fraction.rstrip('0')
    return f'{whole}.{fraction}' if fraction else whole


def numbers(text):
    return {canonical(n) for n in NUMBER.findall(text)}


def squash(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFC', text)).strip()


def _document_text(doc):
    return doc['title'] + ' ' + ' '.join(u['text'] for u in doc['units'])


def evidence_numbers(selection):
    # Citation IDs are labels, not source values; source names ("Bộ Y tế 2020"), titles and unit text count.
    return set().union(*(numbers(f"{d.get('source') or ''} {_document_text(d)}") for d in selection))


def _semicolon_parts(text):
    """Parts of a sentence split at semicolons outside brackets; '(pH < 7,1; bicarbonate <= 6)' stays whole."""
    parts, depth, start = [], 0, 0
    for i, char in enumerate(text):
        depth += (char == '(') - (char == ')')
        if char == ';' and depth <= 0 and text[i + 1:i + 2].isspace():
            parts.append(text[start:i + 1])
            start = i + 1
    return [p.strip() for p in [*parts, text[start:]] if p.strip()]


def answer_parts(answer):
    """(text, continues) for each claim text; `continues` marks a part that follows a semicolon in its sentence.

    Such a part often has no subject of its own ("Metformin khởi đầu 500 mg; liều tối đa 2000 mg"), so the claim
    gate reads the drug it is about from the parts before it.
    """
    merged = []
    # A semicolon ends a claim too: the prompt asks for one idea per sentence, and evidence units split there.
    for sentence in re.split(r'(?<=[.!?])\s+|\n+', answer.strip()):
        for position, part in enumerate(_semicolon_parts(sentence)):
            if merged and len(re.findall(r'[^\W\d_]', part)) < 12:
                merged[-1][0] += ' ' + part
            else:
                merged.append([part, position > 0])
    return [(text, continues) for text, continues in merged]


def answer_sentences(answer):
    return [text for text, _ in answer_parts(answer)]


def split_abstentions(answer):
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


def check_answer(answer, question, allowed_numbers, complete=True):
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
