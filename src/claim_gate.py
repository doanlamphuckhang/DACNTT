"""Claim gate: each claim of a draft is checked against the retrieved source units and labelled.

A claim is supported by a premise in its own language when every check passes and NLI ranks entailment first:
- numbers: every number the claim asserts occurs in the premise with the same comparison, unit and negation; numbers
  that only name the source or table ("Bảng 15", "típ 2") are not values;
- tables: a claim using a table's numbers must name its row and the columns of its values (bind_claim); it is judged
  on that row and the table notes only, and a row it restates value by value is supported once NLI ranks entailment
  first. A claim whose numbers a prose unit states the same way, or that copies consecutive prose units, is prose;
- words: a premise must hold at least half of the claim's content words, name the drug the claim names, and state no
  phrase of the claim with the opposite negation or direction;
- copies: a claim that is one source unit word for word, or two or three consecutive units, possibly opened by an
  attribution to that source ("Theo Bộ Y tế 2020, ..."), is the source's own statement and needs no NLI; a restatement
  with the unit's content words and no others needs NLI to rank entailment first;
- contradiction: once a claim is entailed, only premises of the entailing document that name its drug and hold half
  of its words can contradict it; other rows of the same table are other entries.
English evidence is reached through a round-trip translation (colab/verify.py): numbers, units, comparisons and
negation must survive both directions. The English side is read by the support checker (support_checker.py) when it
passes its start-up probes, with runs of consecutive sentences (window_premises) as extra premises; judge() then takes
the checker's decision rule in place of the NLI entailment rule.

Each claim gets a label (review_status): supported; conflict, when a related passage contradicts it or states its
numbers with another comparison, unit, negation or column; unconfirmed, when no passage confirms it. decide() gives the
strict display state of the whole draft.
"""
from collections import Counter
import hashlib
from pathlib import Path
import re
import unicodedata

from answer_checks import VI_LETTERS, canonical, numbers, squash
import nli_verifier as nli

GATE_FILES = ('claim_gate.py', 'answer_checks.py', 'evidence_units.py', 'nli_verifier.py', 'support_checker.py')


def code_fingerprint(folder=Path(__file__).resolve().parent, names=GATE_FILES):
    """Identity of the gate, computed from its source files, so a change to the code needs no version number."""
    checksum = hashlib.sha256()
    for name in names:
        path = Path(folder) / name
        if path.is_file():
            checksum.update(name.encode() + b'\0' + path.read_bytes().replace(b'\r\n', b'\n') + b'\0')
    return checksum.hexdigest()[:12]


VERSION = code_fingerprint()
ANAPHOR = re.compile(r'^(?:(?:riêng|còn|với|đối với)\s+)?(?:điều này|việc này|xét nghiệm này|thuốc này|loại này|các thời gian này|'
                     r'những thời gian này|nó|chúng)\b', re.I)
VERDICT = re.compile(r'^(?:(đúng|có|phải)|(sai|không|không phải))\s*[.!,]?$', re.I)
PROPOSITION = 'Theo tài liệu, mệnh đề sau đúng hay sai: '
WORD = re.compile(r'[^\W\d_]+')
PAIR = re.compile(r'(?<![^\W\d_])(\d+(?:[.,]\d+)?)\s*(%|[^\W\d_]+)')
UNITS = {'%', 'mg', 'g', 'gram', 'grams', 'mmol', 'mol', 'dl', 'ml', 'l', 'kg', 'giờ', 'phút', 'ngày', 'tuần',
         'tháng', 'năm', 'lần', 'bữa', 'mũi', 'viên', 'đơn', 'ui', 'iu', 'inch', 'inches', 'hours', 'minutes',
         'days', 'weeks', 'months', 'years', 'times', 'percent', 'mm', 'mmhg', 'hg'}
GENERIC = UNITS | {'và', 'hoặc', 'hay', 'có', 'không', 'của', 'các', 'cho', 'trong', 'khi', 'từ', 'đến', 'là',
                   'to', 'or', 'and', 'of', 'the', 'in', 'below', 'above', 'n', 'a'}

NUMBER = re.compile(r'(?<![^\W\d_])\d+(?:[.,]\d+)?')
OCLOCK = re.compile(r"(?<=\d)\s*o['\u2019]clock\b")
# NIDDK writes "mm Hg", the guideline "mmHg"; both are the unit mmHg.
MM_HG = re.compile(r'(?<![^\W\d_])mm\s+hg(?![^\W\d_])')
SLASH = re.compile(r'\s*/\s*')
UNIT_WORD = re.compile(r'\s*(?:%|[^\W\d_]+(?:/[^\W\d_]+)*)')
# Comparison phrases, matched longest first, immediately before or after a number.
LEADING = {
    '<=': 'le', '=<': 'le', '\u2264': 'le', '>=': 'ge', '=>': 'ge', '\u2265': 'ge', '<': 'lt', '>': 'gt',
    'không vượt quá': 'le', 'không quá': 'le', 'nhỏ hơn hoặc bằng': 'le', 'lớn hơn hoặc bằng': 'ge',
    'ít nhất': 'ge', 'nhỏ hơn': 'lt', 'thấp hơn': 'lt', 'ít hơn': 'lt', 'dưới': 'lt', 'lớn hơn': 'gt',
    'cao hơn': 'gt', 'nhiều hơn': 'gt', 'vượt quá': 'gt', 'trên': 'gt',
    'less than or equal to': 'le', 'no more than': 'le', 'not more than': 'le', 'not exceeding': 'le',
    'at most': 'le', 'up to': 'le', 'greater than or equal to': 'ge', 'no less than': 'ge', 'not less than': 'ge',
    'at least': 'ge', 'less than': 'lt', 'lower than': 'lt', 'fewer than': 'lt', 'younger than': 'lt',
    'below': 'lt', 'under': 'lt', 'more than': 'gt', 'greater than': 'gt', 'higher than': 'gt', 'older than': 'gt',
    'exceeding': 'gt', 'above': 'gt', 'over': 'gt',
}
TRAILING = {
    'trở lên': 'ge', 'trở đi': 'ge', 'trở xuống': 'le', 'or above': 'ge', 'or more': 'ge', 'or higher': 'ge',
    'or greater': 'ge', 'or older': 'ge', 'or over': 'ge', 'and above': 'ge', 'and older': 'ge', 'and over': 'ge',
    'and up': 'ge', 'or below': 'le', 'or less': 'le', 'or lower': 'le', 'or fewer': 'le', 'or younger': 'le',
    'or under': 'le', 'and below': 'le', 'and under': 'le',
    # "23 hoặc cao hơn" is "23 or higher".
    'hoặc cao hơn': 'ge', 'hoặc lớn hơn': 'ge', 'hoặc nhiều hơn': 'ge', 'hoặc hơn': 'ge',
    'hoặc thấp hơn': 'le', 'hoặc nhỏ hơn': 'le', 'hoặc ít hơn': 'le',
    # "65 years of age or older": the phrase starts after the unit, past the two words read for a unit.
    'of age or older': 'ge', 'of age and older': 'ge', 'of age or over': 'ge',
    'of age or younger': 'le', 'of age and younger': 'le', 'of age or under': 'le',
}
RANGE_AFTER = re.compile(r'\s*(?:-|\u2013|\u2014|đến|tới|to)\s*\d', re.I)
RANGE_BEFORE = re.compile(r'(?<![^\W\d_])\d+(?:[.,]\d+)?(?:\s*(?:%|[^\W\d_]+(?:/[^\W\d_]+)*))?'
                          r'\s*(?:-|\u2013|\u2014|đến|tới|to)\s*$', re.I)
# Negations inside comparison phrases ("không quá", "no more than") belong to the comparison, not the claim.
NEGATED_COMPARISON = re.compile('|'.join(re.escape(p) for p in sorted(LEADING, key=len, reverse=True)
                                         if re.search(r'\b(?:không|no|not)\b', p)), re.I)
NEGATION = re.compile(r"(?<![^\W_])(?:không|chưa|chẳng|chả|đừng|cấm|tránh|not|no|never|without|none|cannot|"
                      r"avoid|neither|nor)(?![^\W_])|n't"
                      # "bất dung nạp" is "không dung nạp" (intolerance) written with the Sino-Vietnamese prefix.
                      r"|(?<![^\W_])bất(?=\s+dung\s+nạp(?![^\W_]))", re.I)
# Words that look like a negation but are not one: "chẳng hạn" (for example), "không" ending a yes-no
# question ("có ... hay không", "có ... hay không và ...", "không?") and English "whether or not".
NOT_NEGATION = re.compile(r'(?<![^\W_])chẳng\s+hạn(?![^\W_])|(?<![^\W_])whether\s+or\s+not(?![^\W_])'
                          r'|(?<![^\W_])(?:hay|hoặc|or)\s+(?:không|not)'
                          r'(?=\s*(?:[,.;:?!)]|$|(?:và|còn|nhưng|and|but)(?![^\W_])))'
                          r'|(?<![^\W_])không(?=\s*\?)', re.I)
# Negation words read as another one of the same meaning.
SAME_NEGATION = {"n't": 'not', 'bất': 'không'}
# English contractions, with the straight or the typographic apostrophe NIDDK writes ("don’t"): read as "do not",
# so that negation and phrase checks see the word "not". The word splitter would otherwise read "don" and "t".
CONTRACTION = re.compile(r"(?<![^\W\d_])([^\W\d_]+?)n['’]t(?![^\W\d_])", re.I)
CONTRACTION_STEMS = {'ca': 'can', 'wo': 'will', 'sha': 'shall'}
# "cannot" is written out too, so that it and "can't" both read "can not".
CANNOT = re.compile(r'(?<![^\W\d_])(can)not(?![^\W\d_])', re.I)
# A clause opened by "liệu" asks whether; the "không" closing it is the question word ("liệu có cần ... không,").
ASKED_CLAUSE = re.compile(r'((?<![^\W_])liệu(?![^\W_])[^,.;:?!]*?)\s+không(?=\s*(?:[,.;:?!)]|$))', re.I)
# A negation word and the two words after it, e.g. "không có thai".
NEGATED_PHRASE = re.compile(r'(?<![^\W_])(?:không|chưa|not|no|without)\s+[^\W\d_]+\s+[^\W\d_]+(?![^\W_])', re.I)
COMPARISON_WORDS = {w for phrase in (*LEADING, *TRAILING) for w in phrase.split() if w.isalpha()}
# Words a table claim may add without new meaning; everything else must occur in the row context.
FUNCTION_WORDS = COMPARISON_WORDS | {
    'là', 'có', 'được', 'bị', 'và', 'hoặc', 'hay', 'của', 'các', 'những', 'mọi', 'cho', 'trong', 'khi', 'từ',
    'đến', 'tới', 'với', 'ở', 'tại', 'theo', 'thì', 'mà', 'này', 'đó', 'nào', 'cần', 'nên', 'phải', 'đạt', 'giữ',
    'mức', 'khoảng', 'bảng', 'tài', 'liệu', 'hướng', 'dẫn', 'bộ', 'tế', 'người', 'bệnh', 'nhân', 'nhóm', 'đối',
    'tượng', 'trường', 'hợp', 'tương', 'ứng', 'như', 'gồm', 'vào', 'lúc', 'thuộc', 'ghi', 'nêu', 'cột', 'hàng',
    'giá', 'trị', 'mục', 'tiêu', 'đái', 'tháo', 'đường', 'đtđ', 'típ', 'cũng', 'đều', 'về',
    'the', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'of', 'for', 'in', 'on', 'at', 'to', 'with', 'and',
    'or', 'as', 'by', 'from', 'per', 'that', 'this', 'these', 'those', 'should', 'must', 'can', 'may', 'will',
    'has', 'have', 'it', 'its', 'their', 'which', 'who', 'when', 'than', 'level', 'levels', 'value', 'values',
    'table', 'according', 'people', 'person', 'patients', 'patient', 'adults', 'adult', 'diabetes', 'type'}
# Canonical unit names, so that the same unit matches across Vietnamese and English.
UNIT_NAMES = {
    '%': 'percent', 'percent': 'percent', 'mg': 'mg', 'mcg': 'mcg', 'µg': 'mcg', 'g': 'g', 'gram': 'g', 'grams': 'g',
    'kg': 'kg', 'dl': 'dl', 'l': 'l', 'ml': 'ml', 'mmol': 'mmol', 'mol': 'mol', 'mmhg': 'mmhg', 'mm': 'mm', 'cm': 'cm',
    'kcal': 'kcal', 'calo': 'kcal', 'calories': 'kcal', 'giờ': 'hour', 'hour': 'hour', 'hours': 'hour',
    'phút': 'minute', 'ph': 'minute', 'minute': 'minute', 'minutes': 'minute', 'ngày': 'day', 'day': 'day', 'days': 'day',
    'tuần': 'week', 'week': 'week', 'weeks': 'week', 'tháng': 'month', 'month': 'month', 'months': 'month',
    'năm': 'year', 'year': 'year', 'years': 'year', 'tuổi': 'year', 'lần': 'time', 'time': 'time', 'times': 'time',
    'đơn vị': 'unit', 'unit': 'unit', 'units': 'unit', 'ui': 'unit', 'iu': 'unit', 'viên': 'tablet',
    'tablet': 'tablet', 'tablets': 'tablet', 'pill': 'tablet', 'pills': 'tablet', 'mũi': 'injection',
    'injection': 'injection', 'injections': 'injection', 'shot': 'injection', 'shots': 'injection',
    'bữa': 'meal', 'meal': 'meal', 'meals': 'meal', 'inch': 'inch', 'inches': 'inch',
}
UNIT_HEAD = re.compile(r'\s*(?:-\s*)?(%|đơn vị|[^\W\d_]+)')
UNIT_TAIL = re.compile(r'(?:\s*/\s*|\s+(?:per|a|an|each|mỗi|một|trên)\s+)(đơn vị|[^\W\d_]+)')
AGE_BEFORE = re.compile(r'(?<![^\W\d_])(?:aged|age of|ages|age)\s*$')
WEIGHT_WORDS = re.compile(r'\s+(?:cân nặng|thể trọng|trọng lượng cơ thể|(?:of\s+)?body\s+weight)(?![^\W\d_])')
# Between a value and the same value in another unit: its unit, then a word or sign that restates it.
EQUIVALENT_GAP = re.compile(r'\s*(?:%|[^\W\d_]+)(?:\s*/\s*[^\W\d_]+)*\s*(?:\(|hay|hoặc|tức là|tức|or|i\.e\.|=)\s*\(?\s*')
_ALPHA_COMPARISONS = sorted((p for p in (*LEADING, *TRAILING) if p[0].isalpha()), key=len, reverse=True)
_SYMBOL_COMPARISONS = sorted((p for p in LEADING if not p[0].isalpha()), key=len, reverse=True)
COMPARISON_TEXT = re.compile(r'(?<![^\W\d_])(?:' + '|'.join(map(re.escape, _ALPHA_COMPARISONS)) + r')(?![^\W\d_])|'
                             + '|'.join(map(re.escape, _SYMBOL_COMPARISONS)))
SEGMENT_BREAK = re.compile(r'[;:]|\.(?!\d)|,(?!\d)')
# Clause boundaries for tying values to columns. A comma or point between digits belongs to a number
# ("7,5", "5.5") and never splits; "respectively" readings are left to entailment.
CLAUSE_BREAK = re.compile(r';|(?<!\d)[,.]|[,.](?!\d)|(?<![^\W\d_])(?:và|hoặc|còn|nhưng|trong khi|and|or|but|while|'
                          r'whereas)(?![^\W\d_])')
RESPECTIVELY = re.compile(r'lần lượt|respectively')
BLOCKING_FLAGS = {'comparator_mismatch', 'unit_mismatch', 'negation_not_in_row', 'negation_dropped',
                  'value_in_wrong_column', 'number_not_in_premise', 'name_not_in_premise', 'polarity_flipped'}
REASON_ORDER = ('table_binding_failed', 'unverifiable_verdict', 'claim_inconsistent_with_source',
                'no_same_language_evidence', 'translation_not_equivalent', 'claim_contradicted',
                'claim_not_verified', 'foreign_script', 'premise_exceeds_nli_window', 'claim_unattributed',
                'claim_about_sources')
# Failures meaning only that a claim could not be confirmed. Any other failure means the checks found the
# draft inconsistent with its sources, so none of it is shown.
UNCONFIRMED = {'claim_not_verified', 'premise_exceeds_nli_window', 'no_same_language_evidence',
               'translation_not_equivalent', 'claim_about_sources', 'foreign_script'}
# Flags saying only that a passage lacks the claim's numbers or drug names. The other blocking flags mean a passage
# states them differently, which labels a failed claim as a conflict under the annotate policy.
MISSING_FLAGS = {'number_not_in_premise', 'name_not_in_premise'}
CONFLICT_FLAGS = BLOCKING_FLAGS - MISSING_FLAGS
# Sentence and list-item breaks inside one source unit, for finding the sentence that flips a phrase of a claim.
SENTENCE_BREAK = re.compile(r'(?<=[.;:!?])\s+|\s+-\s+')
STATUSES = ('supported', 'unconfirmed', 'conflict')
# A sentence about the sources rather than the topic ("Tài liệu không đề cập ...") is never a checkable claim.
ABOUT_SOURCES = re.compile(
    r'(?<![^\W\d_])(?:bằng chứng|tài liệu|dữ liệu)(?:\s+[^\W\d_]+){0,4}?\s+(?:không|chưa)\s+'
    r'(?:nêu|đề cập|ghi|nói|cung cấp|xác nhận|có (?:thông tin|dữ liệu|bằng chứng|nội dung))(?![^\W\d_])'
    r'|(?<![^\W\d_])không (?:có|thấy|tìm thấy) (?:thông tin|dữ liệu|bằng chứng)(?![^\W\d_])', re.I)
# A claim opening with one of these qualifies or concludes from the claims before it; leaving it out would change
# what the shown claims say, so the whole draft is withheld instead.
QUALIFIER = re.compile(r'^(?:tuy nhiên|tuy vậy|dù vậy|mặc dù|nhưng|song|ngoại trừ|trừ khi|trừ trường hợp|do đó|'
                       r'vì vậy|vì thế|bởi vậy|như vậy|however|but|except|unless|therefore|thus)(?![^\W\d_])', re.I)

# Cross-lingual probes are diagnostic because entailment is only taken from same-language evidence.
PROBES = [{**probe, 'gating': probe['gating'] and index not in (3, 4)} for index, probe in enumerate(nli.PROBES)] + [
    {'premise': 'Không được ngâm chân bằng nước nóng.', 'hypothesis': 'Nên ngâm chân bằng nước nóng mỗi ngày.',
     'expected': 'not_supported', 'gating': True}]


# Abbreviations defined in the source's own list (Bộ Y tế 2020, "Danh mục các từ viết tắt", page 7).
SOURCE_ABBREVIATIONS = {'BN': 'bệnh nhân', 'ĐTĐ': 'đái tháo đường', 'HA': 'huyết áp', 'YTNC': 'yếu tố nguy cơ',
                        'BTMDXV': 'bệnh tim mạch do xơ vữa'}
ABBREVIATION = re.compile(r'(?<![^\W\d_])(' + '|'.join(SOURCE_ABBREVIATIONS) + r')(?![^\W\d_])')
# Drug and drug-class names of the corpus, as tokens ("DPP-4" gives "dpp"). A claim naming one is checked only
# against premises naming it, so a passage about another drug class cannot support it.
DRUG_NAMES = frozenset({
    'metformin', 'sulfonylurea', 'gliclazide', 'glimepiride', 'glipizide', 'glibenclamide', 'glyburide', 'glinide',
    'repaglinide', 'nateglinide', 'thiazolidinedione', 'tzd', 'pioglitazone', 'rosiglitazone', 'acarbose', 'miglitol',
    'voglibose', 'dpp', 'sitagliptin', 'vildagliptin', 'saxagliptin', 'linagliptin', 'alogliptin', 'glp',
    'liraglutide', 'dulaglutide', 'semaglutide', 'exenatide', 'lixisenatide', 'sglt', 'dapagliflozin',
    'empagliflozin', 'canagliflozin', 'ertugliflozin', 'glargine', 'detemir', 'degludec', 'lispro', 'aspart',
    'glulisine', 'nph', 'statin', 'atorvastatin', 'rosuvastatin', 'simvastatin', 'ezetimibe', 'aspirin',
    'clopidogrel', 'glucagon',
    # Blood pressure and lipid drugs of the hypertension and lipid sources, with the Vietnamese spellings that drop
    # the final e ("amlodipin", "fenofibrat").
    'amlodipine', 'amlodipin', 'nifedipine', 'nicardipine', 'felodipine', 'enalapril', 'perindopril', 'captopril',
    'lisinopril', 'ramipril', 'benazepril', 'imidapril', 'losartan', 'valsartan', 'irbesartan', 'telmisartan',
    'candesartan', 'hydrochlorothiazide', 'thiazide', 'thiazid', 'indapamide', 'furosemide', 'spironolactone',
    'bisoprolol', 'metoprolol', 'atenolol', 'carvedilol', 'propranolol', 'nebivolol', 'methyldopa', 'hydralazine',
    'nitroglycerin', 'fibrate', 'fibrat', 'fenofibrate', 'fenofibrat', 'gemfibrozil', 'clofibrate', 'clofibrat',
    'niacin', 'cholestyramine', 'cholestyramin', 'colestipol', 'colesevelam', 'lovastatin', 'pravastatin',
    'fluvastatin', 'pitavastatin', 'glibenclamid'})
# Class names the guideline uses for one drug: its biguanide row and section are about metformin.
DRUG_ALIASES = {'biguanide': 'metformin'}
LIST_MARKER = re.compile(r'^\s*[a-zđ]\)\s*')
# Share of a claim's content words a premise must hold before its entailment counts.
MIN_SHARED_WORDS = 0.5
# Flags of a premise too unrelated to the claim for its entailment or its contradiction to count.
UNRELATED = {'few_shared_words'}
# Flag of a premise naming drugs but none of the claim's: its contradiction is about another drug.
OTHER_SUBJECT = {'names_other_drug'}
# Flags of a premise the claim restates: a source unit or a table row it names value by value.
RESTATED = {'restates_unit', 'restates_row'}
# Terms shared_words counts as one word.
TERMS = ((re.compile(r'(?<![^\W_])(?:đường|glucose)\s+(?:huyết|máu)(?:\s+tương)?(?![^\W_])', re.I), 'đườnghuyết'),
         (re.compile(r'(?<![^\W_])huyết\s+áp(?![^\W_])', re.I), 'huyếtáp'))


def spelled_out(text):
    return ABBREVIATION.sub(lambda m: SOURCE_ABBREVIATIONS[m.group(1)], unicodedata.normalize('NFC', text))


def nli_pair(premise, hypothesis):
    """A premise and hypothesis as the NLI model reads them: source abbreviations spelled out on both sides.

    Only NLI inputs change; deterministic checks and displayed evidence keep the source text.
    """
    return spelled_out(premise), spelled_out(hypothesis)


def expanded(text):
    """NFC text with English contractions written out ("don’t" is "do not")."""
    def write_out(match):
        stem = match.group(1)
        return f"{CONTRACTION_STEMS.get(stem.casefold(), stem)} not"
    return CANNOT.sub(lambda m: m.group(1) + ' not', CONTRACTION.sub(write_out, unicodedata.normalize('NFC', text)))


def tokens(text):
    return {w.casefold() for w in WORD.findall(expanded(text))}


def language(text):
    letters = [c for c in unicodedata.normalize('NFC', text).casefold() if c.isalpha()]
    return 'vi' if letters and sum(c in VI_LETTERS for c in letters) / len(letters) >= 0.05 else 'en'


def heading(doc):
    """Source name and section of a document, as the generator saw them (colab/core.model_document).

    Claims attribute facts to the source ("Theo Bộ Y tế 2020"); without the source name its numbers are in no premise.
    """
    return f"{doc['source']} / {doc['title']}" if doc.get('source') else doc['title']


# Spellings of the word before the diabetes type; the guideline writes "típ".
TYPE_WORDS = {'type': 'típ', 'typ': 'típ', 'týp': 'típ', 'tuýp': 'típ'}
WORD_BEFORE = re.compile(r'([^\W\d_]+)\s*$')
# A word before the hyphen that follows a digit is a unit, and the hyphen a range: "40mg-320 mg".
NAME_HYPHEN = re.compile(r'(?:^|\W)[^\W\d_]+[-\u2010\u2011]$')


def number_names(text):
    """(word, number) for every number a text writes right after a word, as in "Bảng 15" or "típ 2"."""
    text = unicodedata.normalize('NFC', text).casefold()
    found = set()
    for match in NUMBER.finditer(text):
        word = WORD_BEFORE.search(text[:match.start()])
        if word:
            found.add((TYPE_WORDS.get(word.group(1), word.group(1)), canonical(match.group())))
    return found


def stated_values(text, heading_text):
    """A text, case folded, without the numbers that only name its source or section.

    A premise opens with the heading the generator saw, so a claim may write "Theo Bộ Y tế 2020", "Bảng 15" or
    "típ 2". Such a number names the source: it follows the same word as in the heading, or it is the heading's
    year after "năm" or in brackets. Every other number is a value and must be stated by the source text itself.
    Counting heading numbers as stated let "2 giờ" pass against "2-4 giờ" under a heading with "típ 2", and marked
    "2-4 mmHg" as a changed comparison against a passage holding neither number, under "típ 2" and "PHẦN 4".
    A digit joined to a name by a hyphen ("SGLT-2", "GLP-1") is part of the name wherever it stands, as in
    colab/session.stage_drift: the source also writes "SGLT2", which holds no number.
    """
    names, held = number_names(heading_text), numbers(heading_text)
    text = unicodedata.normalize('NFC', text).casefold()

    def value(match):
        blank = ' ' * len(match.group())
        if NAME_HYPHEN.search(text[:match.start()]):
            return blank
        number = canonical(match.group())
        if number not in held:
            return match.group()
        before, after = text[:match.start()].rstrip(), text[match.end():].lstrip()
        word = WORD_BEFORE.search(before)
        named = word and (TYPE_WORDS.get(word.group(1), word.group(1)), number) in names
        bracketed = before.endswith('(') and after.startswith(')')
        year = len(number) == 4 and (bool(word) and word.group(1) == 'năm' or bracketed)
        return blank if named or year else match.group()

    return NUMBER.sub(value, text)


def premise_body(premise):
    """Premise text without the heading it opens with; premises built without one are read whole."""
    head = premise.get('heading')
    return premise['text'][len(head) + 2:] if head and premise['text'].startswith(head + ': ') else premise['text']


def unit_language(doc, unit):
    """The chunk's recorded language; detection from short rows is unreliable, so it is only a fallback."""
    if doc.get('language'):
        return doc['language']
    return language(f"{doc['title']} {unit['text']}" if unit['kind'] == 'table_row' else unit['text'])


def number_unit_pairs(text):
    text = MM_HG.sub('mmhg', unicodedata.normalize('NFC', text).casefold())
    return {(canonical(n), u) for n, u in PAIR.findall(text) if u in UNITS}


def _phrase_at_end(text, phrases):
    for phrase in sorted(phrases, key=len, reverse=True):
        if text.endswith(phrase) and (not phrase[0].isalpha() or not text[:-len(phrase)][-1:].isalpha()):
            return phrases[phrase]
    return None


def _phrase_at_start(text, phrases):
    for phrase in sorted(phrases, key=len, reverse=True):
        if text.startswith(phrase) and not text[len(phrase):len(phrase) + 1].isalpha():
            return phrases[phrase]
    return None


def relations(text):
    """Comparison class of every number: lt, le, gt, ge, range or eq (plain value)."""
    text = _clean(text)
    found, previous = {}, None
    units = [unit for _, unit in number_units(text)]
    for k, match in enumerate(NUMBER.finditer(text)):
        before, after = text[:match.start()].rstrip(), text[match.end():]
        classes = set()
        leading = _phrase_at_end(before, LEADING)
        # In a pair such as "dưới 140/90" the comparison holds for both values, as the guideline writes "<140 ... <90"
        #.
        if not leading and previous and SLASH.fullmatch(text[previous[0]:match.start()]):
            leading = previous[1]
        # The same value restated in another unit keeps its comparison: "<3,9 mmol/L hay 70mg/dL" is below 70 mg/dL.
        if (not leading and previous and previous[1] and units[k] and previous[2] and units[k] != previous[2]
                and EQUIVALENT_GAP.fullmatch(text[previous[0]:match.start()])):
            leading = previous[1]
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


def _unit_after(text, position):
    head = UNIT_HEAD.match(text, position)
    if not head or head.group(1) not in UNIT_NAMES:
        return None
    names, position = [UNIT_NAMES[head.group(1)]], head.end()
    while True:
        # "g/kg cân nặng/ngày" is "g/kg/ngày": the words for body weight only name what the kilograms weigh.
        weight = WEIGHT_WORDS.match(text, position) if names[-1] == 'kg' else None
        if weight:
            position = weight.end()
        tail = UNIT_TAIL.match(text, position)
        if not tail or tail.group(1) not in UNIT_NAMES:
            return '/'.join(names)
        names.append(UNIT_NAMES[tail.group(1)])
        position = tail.end()


def _clean(text):
    """Whitespace and case normalized; an English clock time ('8 o'clock') is written as hours and
    "mm Hg" as "mmhg"."""
    text = OCLOCK.sub(' hours', re.sub(r'\s+', ' ', unicodedata.normalize('NFC', text)).casefold())
    return MM_HG.sub('mmhg', text)


def number_units(text):
    """(number, canonical unit or None) for each number, in order; text must already be cleaned."""
    matches = list(NUMBER.finditer(text))
    units = [_unit_after(text, m.end()) or ('year' if AGE_BEFORE.search(text[:m.start()]) else None) for m in matches]
    # Earlier numbers of a range take the unit written at its end, as in "30 đến 60 phút" or "2,5-5-10 mg".
    for i in range(len(matches) - 2, -1, -1):
        if units[i] is None and RANGE_AFTER.match(text, matches[i].end()):
            units[i] = units[i + 1]
    return [(canonical(m.group()), unit) for m, unit in zip(matches, units)]


def quantities(text):
    """Canonical unit written after each number (e.g. mg/dl, time/day), or an empty set."""
    found = {}
    for number, unit in number_units(_clean(text)):
        found.setdefault(number, set()).update({unit} if unit else set())
    return {number: frozenset(values) for number, values in found.items()}


def unit_conflicts(claim, source):
    """Numbers both texts give with units, where the claim's unit is not the source's."""
    stated = quantities(source)
    return sorted(n for n, units in quantities(claim).items() if units and stated.get(n) and not units <= stated[n])


def relation_conflicts(claim, source):
    """Numbers the source also states, but with a different comparison than the claim."""
    stated = relations(source)
    return sorted(n for n, classes in relations(claim).items() if n in stated and not classes <= stated[n])


def without_false_negations(text):
    """The text without the words that only look like a negation (NOT_NEGATION, ASKED_CLAUSE)."""
    return NOT_NEGATION.sub(' ', ASKED_CLAUSE.sub(r'\1', expanded(text)))


def negation_words(text):
    text = NEGATED_COMPARISON.sub(' ', without_false_negations(text))
    return {SAME_NEGATION.get(w.casefold(), w.casefold()) for w in NEGATION.findall(text)}


def outside_title(claim, title):
    """The claim without the negated phrases it copies from its table's title."""
    scope = squash(title).casefold()

    def keep(match):
        phrase = re.escape(squash(match.group()).casefold())
        return ' ' if re.search(rf'(?<![^\W_]){phrase}(?![^\W_])', scope) else match.group()
    return NEGATED_PHRASE.sub(keep, unicodedata.normalize('NFC', claim))


def uncovered_words(claim, source):
    # Negation words are compared by the negation checks, also where they do not negate ("chẳng hạn").
    words = {w for w in tokens(claim) if len(w) > 1} - FUNCTION_WORDS - NEGATORS - negation_words(claim)
    return sorted(words - tokens(source))


def drug_names(text):
    """Drug and drug-class names of a text; an English plural and the guideline's class name count as the name."""
    words = tokens(text)
    words |= {w[:-1] for w in words if w.endswith('s')}
    return {DRUG_ALIASES.get(w, w) for w in words} & DRUG_NAMES


def shared_words(claim, source):
    """Share of a claim's content words found in a source text, source abbreviations spelled out on both sides."""
    claim, source = whole_terms(spelled_out(claim)), whole_terms(spelled_out(source))
    words = {w for w in tokens(claim) if len(w) > 1} - FUNCTION_WORDS - NEGATORS - negation_words(claim)
    if not words:
        return 1.0
    return 1 - len(uncovered_words(claim, source)) / len(words)


# Words that set a phrase's direction when they stand in the two words before it.
OPPOSITE = {'tăng': 'giảm', 'giảm': 'tăng', 'cao': 'thấp', 'thấp': 'cao', 'trước': 'sau', 'sau': 'trước',
            'trên': 'dưới', 'dưới': 'trên', 'nhiều': 'ít', 'ít': 'nhiều', 'increase': 'decrease',
            'decrease': 'increase', 'before': 'after', 'after': 'before'}
NEGATORS = {'không', 'chưa', 'chẳng', 'chả', 'đừng', 'tránh', 'cấm', 'not', 'no', 'never', 'without'}
# A copy may open with an attribution to its own source, e.g. "Theo Bộ Y tế 2020, ...".
ATTRIBUTION = re.compile(r'^(?:theo|according to)\s+([^,]{1,80}),\s*', re.I)
# Nouns an attribution uses for a place in its source, which no heading writes ("According to the NIDDK kidney
# disease page, ...").
SOURCE_NOUNS = frozenset({'trang', 'page', 'website', 'site', 'web', 'mục', 'phần', 'section', 'bài', 'article'})
# The word for year before a four-digit year, as an attribution may write it: "Theo Bộ Y tế năm 2020, ...".
YEAR_LABEL = re.compile(r'(?<![^\W\d_])năm\s+(?=\d{4}(?!\d))', re.I)
BULLET_MARK = re.compile(r'^\s*(?:[-•*+]\s*)+')
# Openers that only tie a source sentence to the one before it, by adding, stressing or contrasting, and the label of
# a note. A claim copying or restating the sentence may leave them out: what the sentence states is the same.
# Openers that conclude from or depend on the sentence before ("Do đó", "Khi đó", "Nếu vậy") are left out on purpose.
CONNECTIVE = re.compile(r'^(?:(?:đặc biệt|ngoài ra|bên cạnh đó|hơn nữa|đồng thời|tuy nhiên|ngược lại)(?![^\W\d_])\s*,?'
                        r'|(?:lưu ý|chú ý)\s*:)\s*', re.I)


def phrase_marks(text):
    """Each pair of adjacent content words with the negation and direction of its two preceding words."""
    words = [w.casefold() for w in WORD.findall(whole_terms(spelled_out(without_false_negations(text))))]
    marks = {}
    for i in range(len(words) - 1):
        pair = words[i:i + 2]
        if any(len(w) < 2 or w in FUNCTION_WORDS or w in NEGATORS or w in OPPOSITE for w in pair):
            continue
        before = words[max(0, i - 2):i]
        direction = next((w for w in reversed(before) if w in OPPOSITE), None)
        marks.setdefault(tuple(pair), set()).add((any(w in NEGATORS for w in before), direction))
    return marks


def related_flip(claim, source):
    """Whether a sentence of `source` that flips a phrase of the claim itself holds half of the claim's words.

    A unit can join two sentences. In "Khi có biểu hiện thần kinh tự chủ, cần đo glucose ... Cách phòng ngừa: - Giáo dục
    BN ... nhận biết các triệu chứng của hạ glucose máu" the first sentence shared the claim's words and the second
    flipped "nhận biết", which labelled "... dẫn đến không nhận biết được cơn hạ đường huyết" a conflict.
    """
    return any(polarity_flipped(claim, part) and shared_words(claim, part) >= MIN_SHARED_WORDS
               for part in SENTENCE_BREAK.split(source) if part.strip())


def polarity_flipped(claim, source):
    """Whether the source states a phrase of the claim only with the opposite negation or direction."""
    stated = phrase_marks(source)
    for pair, uses in phrase_marks(claim).items():
        found = stated.get(pair)
        if not found:
            continue
        for negated, direction in uses:
            if all(n != negated for n, _ in found):
                return True
            if direction and all(d == OPPOSITE[direction] for _, d in found):
                return True
    return False


COPY_TOKEN = re.compile(r'\d+(?:[.,]\d+)?|[^\W\d_]+|[%<>\u2264\u2265]')
# Longest run of consecutive source sentences a claim may join.
MAX_JOINED_UNITS = 3
# Runs of consecutive sentences offered to the support checker (window_premises).
WINDOW_SIZES = (2, 3)


def plain_attribution(text):
    """A sentence whose opening attribution writes its year without the word for it.

    The year itself stays, so the attribution is still checked against the source name the generator saw.
    """
    match = ATTRIBUTION.match(text)
    return YEAR_LABEL.sub('', match.group()) + text[match.end():] if match else text


def without_opening(text):
    """A source unit without its list marker, bullet and opening connective ("Đặc biệt", "Ngoài ra", ...)."""
    return CONNECTIVE.sub('', BULLET_MARK.sub('', LIST_MARKER.sub('', text)).lstrip(), count=1)


def copy_form(text):
    """A sentence as compared for a word-for-word copy: abbreviations spelled out, marks and case ignored."""
    text = BULLET_MARK.sub('', LIST_MARKER.sub('', spelled_out(text)))
    return squash(text).casefold().rstrip('.;: ')


def copy_words(text):
    """Words, numbers, signs and units of a sentence in order; case, list markers and punctuation are ignored."""
    text = BULLET_MARK.sub('', LIST_MARKER.sub('', spelled_out(text)))
    return [canonical(token) for token in COPY_TOKEN.findall(text.casefold())]


# One source unit against its copy: every word and number in order, with the signs that carry meaning. Spacing,
# commas, full stops, colons and brackets are form: the PDF writes "DAPA - CKD", "8 -14 giờ", "70mg/dL" and
# "( giảm albumin niệu" where a copy writes "DAPA-CKD", "8 - 14 giờ", "70 mg/dL" and "(giảm albumin niệu".
UNIT_TOKEN = re.compile(r'\d+(?:[.,]\d+)?|[^\W\d_]+|[%<>\u2264\u2265=+\u00b1\u00d7/~\u2248-]')
DASHES = re.compile(r'[\u2010-\u2015\u2212]')


def copy_tokens(text):
    """Words, numbers and signs of one sentence in order, as compared for a word-for-word copy of a source unit.

    Unlike copy_words, the dash, the slash and the signs of arithmetic stay, so "-2,5" is not "2,5" and "130/80" is
    not "130 80". A word the source writes twice in a row by mistake ("so với với giả dược") counts once.
    """
    text = BULLET_MARK.sub('', LIST_MARKER.sub('', spelled_out(text)))
    found = []
    for token in UNIT_TOKEN.findall(DASHES.sub('-', text.casefold())):
        token = canonical(token) if token[0].isdigit() else token
        if not (found and token == found[-1] and token.isalpha()):
            found.append(token)
    return found


# Grammatical particles a round trip may add or drop without changing what a sentence says. Conjunctions,
# prepositions of time and condition, modals and negations are left out on purpose: changing one changes the meaning.
PARTICLES = frozenset({'thì', 'mà', 'là', 'của', 'các', 'những', 'việc', 'vào'})


def same_content(first, second):
    """Whether two sentences hold the same words, numbers and signs in the same order, up to PARTICLES.

    NLI cannot certify a faithful back-translation: it can score a sentence identical to its source below 0.5. A
    back-translation that reproduces every word and number in order, with only particles and punctuation changed,
    differs from its source in nothing but form.
    """
    core = [w for w in copy_words(first) if w not in PARTICLES]
    return bool(core) and core == [w for w in copy_words(second) if w not in PARTICLES]


def copies(hypothesis, premise):
    """Whether a claim is its premise's source text word for word, after an optional attribution to that source.

    A premise of kind 'joined' is consecutive source sentences; a claim copying them in order is a copy even where
    it writes a comma for the full stop between them. A copy of one sentence is compared token by token
    (copy_tokens) and may leave out the connective the sentence opens with.
    """
    if premise['kind'] not in {'unit', 'joined'} or 'unit_text' not in premise:
        return False
    if premise['kind'] == 'unit':
        units = [found for found in (copy_tokens(premise['unit_text']),
                                     copy_tokens(without_opening(premise['unit_text']))) if found]
        same = lambda text: copy_tokens(text) in units
    else:
        words = [w for text in premise['unit_texts'] for w in copy_words(text)]
        same = lambda text: copy_words(text) == words
    if same(hypothesis):
        return True
    form = plain_attribution(copy_form(hypothesis))
    match = ATTRIBUTION.match(form)
    heading_text = premise['text'][:-len(premise['unit_text'])]
    return bool(match) and same(form[match.end():]) \
        and not set(uncovered_words(match.group(1), heading_text)) - SOURCE_NOUNS \
        and numbers(match.group(1)) <= numbers(heading_text)


def whole_terms(text):
    for pattern, term in TERMS:
        text = pattern.sub(term, unicodedata.normalize('NFC', text))
    return text


def word_runs(text):
    """Words of a text in order, and for each neighbouring pair whether only blanks lie between them."""
    text = unicodedata.normalize('NFC', text)
    found = list(WORD.finditer(text))
    return [m.group().casefold() for m in found], [not text[x.end():y.start()].strip() for x, y in zip(found, found[1:])]


def attested_compound(word, claim, context, covered):
    """Whether every use of `word` in the claim touches a covered word in a pair the passage itself writes.

    A source with a dropped syllable ("nhiệt phòng") is written out by the generator ("nhiệt độ phòng"). The added
    syllable is no new content when the passage spells the same pair elsewhere ("nhiệt độ > 30°C") and its neighbour
    is a word of the restated unit. A word that merely occurs in the passage does not qualify, and neither does a
    phrase of added words, whose members would vouch for each other. Pairs count only as written, so a digit or a
    mark between two words breaks them.
    """
    words, joined = word_runs(claim)
    passage, passage_joined = word_runs(context)
    attested = {(passage[i], passage[i + 1]) for i, written in enumerate(passage_joined) if written}

    def touches(i):
        before = i > 0 and joined[i - 1] and words[i - 1] in covered and (words[i - 1], word) in attested
        after = i + 1 < len(words) and joined[i] and words[i + 1] in covered and (word, words[i + 1]) in attested
        return before or after

    places = [i for i, w in enumerate(words) if w == word]
    return bool(places) and all(touches(i) for i in places)


def restates(hypothesis, premise):
    """Whether a claim restates one source unit: the unit's content words and no others, the same negations.

    Word order and function words may differ and source abbreviations are spelled out on both sides. A clause of
    the unit left out makes this false, so a condition or exception cannot be dropped through this rule. A syllable
    that completes a compound the passage writes elsewhere is not an added word. The connective the unit
    opens with is no clause of it and may be left out.
    """
    if premise['kind'] != 'unit' or 'unit_text' not in premise:
        return False
    claim, full = plain_attribution(spelled_out(hypothesis)), spelled_out(premise['text'])
    unit = spelled_out(without_opening(premise['unit_text']))
    context, covered = spelled_out(premise.get('doc_text', premise['text'])), tokens(full)
    extra = uncovered_words(claim, full)
    added = [w for w in extra if not attested_compound(w, claim, context, covered)]
    # One completed syllable only: several added words are a phrase, not a repair.
    return (not added and len(extra) <= 1 and not uncovered_words(unit, claim)
            and negation_words(claim) == negation_words(unit))


def restated(text):
    """Normalized form for checking that a claim repeats a cell value; comparisons are checked separately."""
    text = COMPARISON_TEXT.sub(' ', re.sub(r'\s+', ' ', unicodedata.normalize('NFC', text)).casefold())
    text = NUMBER.sub(lambda m: canonical(m.group()), re.sub(r'(?<=\d),(?=\d)', '.', text))
    # A range keeps only its closing unit: "5,7% đến 6,4%" and "5,7-6,4%" read the same.
    text = re.sub(r'(\d)\s*(?:%|[^\W\d_]+)?\s*(?:-|\u2013|\u2014|đến|tới|to)\s*(?=\d)', r'\1-', text)
    text = re.sub(r'\s*/\s*', '/', text)
    # A unit written against its number ("9%", "53mmol/mol") is a separate token, as in cells whose unit sits in the label.
    text = re.sub(r'(?<![^\W\d_])(\d+(?:\.\d+)?)(?=[^\W\d_]|%)', r'\1 ', text)
    text = re.sub(r'[^\w%/.\-]+', ' ', text)
    text = re.sub(r'(?<!\d)[.\-]|[.\-](?!\d)', ' ', text)
    return ' '.join(text.split())


def labeled_cells(text):
    return [tuple(cell.split(': ', 1)) for cell in (c.strip() for c in text.split(' | ')) if ': ' in cell]


def row_pairs(text):
    """Pairs written in a row, plus pairs whose unit sits in the cell label, e.g. 'Glucose (mg/dL): 90-130', or ends
    it, e.g. 'Huyết áp mmHg: <150/90'."""
    pairs = number_unit_pairs(text)
    for label, value in labeled_cells(text):
        units = {u for part in re.findall(r'\(([^)]*)\)', label)
                 for u in tokens(part) | ({'%'} if '%' in part else set()) if u in UNITS}
        last = re.search(r'([^\W\d_]+)\s*$', re.sub(r'\([^)]*\)', ' ', label))
        if last and last.group(1).casefold() in UNITS:
            units.add(last.group(1).casefold())
        pairs |= {(n, u) for n in numbers(value) for u in units}
    return pairs


def cell_values(text):
    return [cell.split(': ', 1)[1] if ': ' in cell else cell for cell in (c.strip() for c in text.split(' | '))]


def columns_named(claim_words, row_text, used_numbers):
    """Each claim number must lie in a cell whose distinctive column label the claim names."""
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


def mentioned_cells(claim, row_text, used_numbers):
    """Cells a claim refers to: by a number it uses, a label word unique to the cell, or a word of a text cell."""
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


def label_unit(label):
    """Canonical unit written in a column label, e.g. 'Glucose (mg/dL)' gives mg/dl."""
    for part in re.findall(r'\(([^)]*)\)', label):
        unit = _unit_after(_clean(part), 0)
        if unit:
            return unit
    return None


def _column_verdict(columns, holders):
    """None when the value sits in the one column named, else the flag for the mismatch."""
    if not columns & holders:
        return 'value_in_wrong_column'
    return 'attribute_unaligned' if len(columns) > 1 else None


def alignment_flags(claim, cells, used_numbers):
    """Tie each claimed value to a column, then check that the value sits in that column.

    Evidence for a value's column, strongest first: column words between the previous value of its clause and
    this value; a unit that only one column carries; column words after the value when it is the last value of
    its clause. These may block the claim. Column words elsewhere in the clause only decide whether the claim
    needs entailment: in "HbA1c 9% tương ứng với glucose trung bình 12 mmol/L" the glucose words name the column
    of 12, not of 9.
    """
    numeric = [i for i, (_, value) in enumerate(cells) if numbers(value)]
    if len(numeric) <= 1 or not used_numbers:
        return []
    text = _clean(claim)
    if RESPECTIVELY.search(text):
        return ['attribute_unaligned']
    words = [tokens(label) - GENERIC for label, _ in cells]
    distinct = {i: words[i] - set().union(*(w for j, w in enumerate(words) if j != i)) for i in numeric}
    units = {i: label_unit(cells[i][0]) for i in numeric}
    holders_of = lambda number: {i for i in numeric if number in numbers(cells[i][1])}
    named_in = lambda span: {i for i in numeric if distinct[i] & tokens(span)}
    # Every table value the claim states must be checked; a value lost while splitting is never skipped.
    expected = Counter(n for n, _ in number_units(text) if n in used_numbers and holders_of(n))
    checked = Counter()
    flags = set()
    for clause in CLAUSE_BREAK.split(text):
        matches = list(NUMBER.finditer(clause))
        for k, (match, (number, unit)) in enumerate(zip(matches, number_units(clause))):
            holders = holders_of(number)
            if number not in used_numbers or not holders:
                continue
            checked[number] += 1
            before = named_in(clause[matches[k - 1].end() if k else 0:match.start()])
            same_unit = {i for i in numeric if unit and units[i] == unit}
            after = named_in(clause[match.end():]) if k == len(matches) - 1 else set()
            if before:
                verdict = _column_verdict(before, holders)
            elif len(same_unit) == 1:
                verdict = _column_verdict(same_unit, holders)
            elif after:
                verdict = _column_verdict(after, holders)
            else:
                named = named_in(clause)
                verdict = None if len(named) == 1 and named & holders else 'attribute_unaligned'
            if verdict:
                flags.add(verdict)
    if checked != expected:
        flags.add('attribute_unaligned')
    return sorted(flags)


def row_flags(claim, premise):
    """Blocking and entailment-requiring findings for a claim bound to one table row."""
    row, title = premise['row_text'], premise['row_title']
    said = negation_words(outside_title(claim, title))
    if not labeled_cells(row):
        return ['unlabeled_row'] + (['negation_not_in_row'] if said - negation_words(row) else [])
    values = stated_values(claim, premise.get('heading') or title)
    used = numbers(values)
    mentioned = mentioned_cells(claim, row, used)
    cell_text = ' '.join(f'{label}: {value}' for label, value in mentioned)
    stated = negation_words(cell_text)
    flags = []
    if said - stated:
        flags.append('negation_not_in_row')
    if stated and not said:
        flags.append('negation_dropped')
    if stated:
        flags.append('negated_cell')
    if uncovered_words(claim, f"{title} {premise.get('row_context', '')} {cell_text}"):
        flags.append('words_beyond_row')
    flags += alignment_flags(values, labeled_cells(row), used)
    form = f' {restated(claim)} '
    for number in used:
        pieces = [p for _, value in mentioned for p in SEGMENT_BREAK.split(value) if number in numbers(p)]
        if pieces and not any(f' {restated(p)} ' in form for p in pieces):
            flags.append('value_not_restated')
            break
    return flags


def table_rows(selection, lang=None):
    rows = []
    for doc in selection:
        for unit in doc['units']:
            if unit['kind'] == 'table_row' and numbers(unit['text']) and lang in (None, unit_language(doc, unit)):
                labels = tokens(' '.join(label for label, _ in labeled_cells(unit['text'])))
                rows.append({'citation_id': doc['citation_id'], 'title': doc['title'], 'unit_index': unit['index'],
                             'text': unit['text'], 'numbers': numbers(unit['text']),
                             'values': tokens(' '.join(cell_values(unit['text']))) - GENERIC - tokens(doc['title'])
                             - labels})
    for row in rows:
        siblings = [r for r in rows if r['title'] == row['title']]
        common = set.intersection(*(r['values'] for r in siblings)) if len(siblings) > 1 else set()
        row['distinct'] = row['values'] - common
    return rows


def named_row(words, rows, table_numbers):
    """The one row an unbound claim names, in a table holding its numbers, for the passage shown beside it.

    An unbound claim has no premise, so the row the claim itself names is the one to show: 'holds_numbers' says
    whether that row states the claim's table values at all.
    """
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


def bind_claim(claim, selection):
    """Status: not_table, bound, unbound or conflict. Only bound claims may be verified against rows."""
    lang = language(claim)
    # Numbers naming a source or table ("Bảng 15", "típ 2") are not table values; any other number is.
    values = claim
    for doc in selection:
        values = stated_values(values, heading(doc))
    wanted = numbers(values)
    # The prose unit must state the numbers as the claim does: "HbA1c từ 7,5 – 8%" does not make "HbA1c dưới 8,0%"
    # a prose claim.
    if wanted and any(wanted <= numbers(u['text']) and not relation_conflicts(values, u['text'])
                      and not unit_conflicts(values, u['text'])
                      for d in selection for u in d['units'] if u['kind'] != 'table_row' and unit_language(d, u) == lang):
        return {'status': 'not_table', 'rows': [], 'table_numbers': [], 'reason': 'numbers_in_prose_unit'}
    # A word-for-word copy of consecutive prose sentences is prose too, although no single unit holds all its numbers
    # (a lead-in copied with its bullets).
    if wanted and any(joined_units(claim, d, [u for u in d['units'] if unit_language(d, u) == lang]) for d in selection):
        return {'status': 'not_table', 'rows': [], 'table_numbers': [], 'reason': 'copies_prose_units'}
    # Two or three consecutive prose sentences stating the numbers together, as a claim that joins a list item to the
    # sentence after it ("tiêm 2 – 3 mũi/ngày: đo 3 lần/ngày ..." and "Đo thêm 1-2 lần/ tuần").
    if wanted and any(prose_runs(claim, d, [u for u in d['units'] if unit_language(d, u) == lang]) for d in selection):
        return {'status': 'not_table', 'rows': [], 'table_numbers': [], 'reason': 'numbers_in_prose_run'}
    # Rows in another language are never bound: their unit and column labels cannot be checked.
    rows = table_rows(selection, lang)
    table_numbers = {n for n in wanted if any(n in r['numbers'] for r in rows)}
    if not table_numbers:
        return {'status': 'not_table', 'rows': [], 'table_numbers': []}
    words, claim_pairs = tokens(claim), {p for p in number_unit_pairs(claim) if p[0] in table_numbers}
    candidates = [r for r in rows if table_numbers <= r['numbers']]
    bound = []
    for row in candidates:
        if not claim_pairs <= row_pairs(row['text']) or not columns_named(words, row['text'], table_numbers):
            continue
        # Purely numeric rows (for example HbA1c conversion tables) are identified by their numbers.
        named = bool(words & row['distinct']) if row['values'] else len(candidates) == 1
        if named:
            bound.append(row)
    result = {'table_numbers': sorted(table_numbers)}
    if not bound:
        return {**result, 'status': 'unbound', 'rows': [], **named_row(words, rows, table_numbers)}
    bound_distinct = set().union(*(r['distinct'] for r in bound))
    conflicts = [r for r in rows if r not in bound and any(r['title'] == b['title'] for b in bound)
                 and words & (r['distinct'] - bound_distinct)]
    if conflicts:
        return {**result, 'status': 'conflict', 'rows': [],
                'conflicting_rows': [{'citation_id': r['citation_id'], 'unit_index': r['unit_index']} for r in conflicts]}
    return {**result, 'status': 'bound', 'rows': [{'citation_id': r['citation_id'], 'unit_index': r['unit_index']} for r in bound]}


def lead_in_spans(hypothesis, lead_in, doc, units):
    """Contiguous source spans from a unit stating the lead-in's numbers to a later unit.

    A bullet claim repeats its lead-in ("dựa vào 1 trong 4 tiêu chí: ..."), whose numbers the source states once,
    before the list. A single later unit then lacks them, and the whole document may exceed the NLI window.
    Spans are exact, unbroken source text, so joining units adds no relation the source does not state.
    """
    head = heading(doc)
    wanted = numbers(stated_values(lead_in, head))
    if not wanted:
        return []
    claimed = numbers(stated_values(hypothesis, head))
    spans = []
    for j, anchor in enumerate(units):
        if not wanted <= numbers(anchor['text']):
            continue
        for i in range(j + 1, len(units)):
            body = ' '.join(squash(u['text']) for u in units[j:i + 1])
            if claimed <= numbers(body):
                spans.append({'citation_id': doc['citation_id'], 'kind': 'span', 'unit_index': None,
                              'unit_indices': [anchor['index'], units[i]['index']], 'text': head + ': ' + body,
                              'heading': head, 'source_text': body})
    return spans


def joined_units(hypothesis, doc, units):
    """Premises for a claim that runs consecutive source sentences into one.

    A model often joins two neighbouring sentences with a comma ("HbA1c >= 6,5%, xét nghiệm HbA1c phải ..."). No single
    unit holds such a claim and the NLI model reads a joined window poorly, so a run of two or three
    consecutive sentences is offered only when its words in order are exactly the claim's, as 'copies' then decides.
    """
    claim = copy_words(hypothesis)
    attributed = ATTRIBUTION.match(copy_form(hypothesis))
    if attributed:
        claim = [claim, copy_words(copy_form(hypothesis)[attributed.end():])]
    else:
        claim = [claim]
    found = []
    for start, first in enumerate(units):
        if first['kind'] != 'sentence':
            continue
        words, run = [], []
        for unit in units[start:start + MAX_JOINED_UNITS]:
            if unit['kind'] != 'sentence' or (run and unit['index'] != run[-1]['index'] + 1):
                break
            run.append(unit)
            words += copy_words(unit['text'])
            if len(run) > 1 and words in claim:
                body = ' '.join(squash(u['text']) for u in run)
                found.append({'citation_id': doc['citation_id'], 'kind': 'joined', 'unit_index': None,
                              'unit_indices': [u['index'] for u in run], 'unit_texts': [squash(u['text']) for u in run],
                              'text': heading(doc) + ': ' + body, 'heading': heading(doc), 'unit_text': body,
                              'source_text': body})
    return found


def prose_runs(hypothesis, doc, units):
    """Runs of two or three consecutive prose sentences that together state every number of a claim.

    Each run is the shortest from its first sentence, states the numbers with the claim's comparisons and units, and
    holds at least half of the claim's content words, so a run of unrelated sentences that happens to hold the numbers
    is not offered. Runs are exact source text in order, like the lead-in spans.
    """
    head = heading(doc)
    claimed = stated_values(hypothesis, head)
    wanted = numbers(claimed)
    if not wanted:
        return []
    prose = [u for u in units if u['kind'] in {'sentence', 'note'}]
    found = []
    for start in range(len(prose)):
        if wanted <= numbers(prose[start]['text']):
            continue
        for size in WINDOW_SIZES:
            run = prose[start:start + size]
            if len(run) < size or any(b['index'] != a['index'] + 1 for a, b in zip(run, run[1:])):
                break
            body = ' '.join(squash(u['text']) for u in run)
            if not wanted <= numbers(body):
                continue
            if (not relation_conflicts(claimed, body) and not unit_conflicts(claimed, body)
                    and shared_words(hypothesis, f'{head}: {body}') >= MIN_SHARED_WORDS):
                found.append({'citation_id': doc['citation_id'], 'kind': 'window', 'unit_index': None,
                              'unit_indices': [u['index'] for u in run], 'text': f'{head}: {body}', 'heading': head,
                              'source_text': body})
            break
    # A run holding a shorter run only adds sentences around it.
    held = [set(p['unit_indices']) for p in found]
    return [p for p, own in zip(found, held) if not any(other < own for other in held)]


def claim_premises(claim, binding, selection, lead_in=''):
    by_id = {d['citation_id']: d for d in selection}
    if binding['status'] == 'bound':
        result = []
        for ref in binding['rows']:
            doc = by_id[ref['citation_id']]
            row = next(u for u in doc['units'] if u['index'] == ref['unit_index'])
            notes = ' '.join(squash(u['text']) for u in doc['units'] if u['kind'] != 'table_row')
            context = ' '.join(u['text'] for u in doc['units'] if u['kind'] in {'note', 'caption'})
            result.append({'citation_id': doc['citation_id'], 'kind': 'bound_row', 'unit_index': row['index'],
                           'text': f"{heading(doc)}: {squash(row['text'])} {notes}".strip(), 'heading': heading(doc),
                           'row_text': row['text'], 'row_title': doc['title'], 'row_context': context})
        return result
    if binding['status'] not in {'not_table', 'verdict'}:
        return []
    wanted, result = language(claim), []
    for doc in selection:
        head = heading(doc)
        units = [u for u in doc['units'] if unit_language(doc, u) == wanted]
        passage = ' '.join(squash(u['text']) for u in units)
        result += [{'citation_id': doc['citation_id'], 'kind': 'unit', 'unit_index': u['index'], 'unit_kind': u['kind'],
                    'text': f"{head}: {squash(u['text'])}", 'heading': head, 'unit_text': squash(u['text']),
                    'source_text': squash(u['text']), 'doc_text': passage} for u in units]
        result += lead_in_spans(claim, lead_in, doc, units)
        result += joined_units(claim, doc, units)
        result += prose_runs(claim, doc, units)
        if len(units) > 1:
            body = ' '.join(squash(u['text']) for u in units)
            result.append({'citation_id': doc['citation_id'], 'kind': 'document', 'unit_index': None,
                           'text': head + ': ' + body, 'heading': head, 'source_text': body})
    return result


def window_premises(hypothesis, selection, sizes=WINDOW_SIZES):
    """Runs of two or three consecutive prose sentences in the claim's language, for a checker that reads them.

    A claim often states what two neighbouring sentences say together. A whole document can hold that too, but a
    label needs the sentences it points at, so runs keep their unit indices where a document premise has none.
    """
    wanted, found = language(hypothesis), []
    for doc in selection:
        units = [u for u in doc['units'] if u['kind'] in {'sentence', 'note'} and unit_language(doc, u) == wanted]
        head = heading(doc)
        for size in sizes:
            for start in range(len(units) - size + 1):
                run = units[start:start + size]
                if any(b['index'] != a['index'] + 1 for a, b in zip(run, run[1:])):
                    continue
                body = ' '.join(squash(u['text']) for u in run)
                found.append({'citation_id': doc['citation_id'], 'kind': 'window', 'unit_index': None,
                              'unit_indices': [u['index'] for u in run], 'text': f'{head}: {body}', 'heading': head,
                              'source_text': body})
    return found


def plan_claim(claim, hypothesis, selection, lead_in=''):
    binding = bind_claim(hypothesis, selection)
    return {'claim': claim, 'hypothesis': hypothesis, 'language': language(hypothesis), 'binding': binding,
            'premises': claim_premises(hypothesis, binding, selection, lead_in)}


def plan_claims(answer, selection, question=''):
    details = nli.claim_details(answer)
    parts = [(d['lead_in'], d['body']) for d in details]
    claims = [f'{lead_in}: {body}' if lead_in else body for lead_in, body in parts]
    planned = []
    for index, claim in enumerate(claims):
        if ABOUT_SOURCES.search(claim):
            planned.append({'claim': claim, 'hypothesis': claim, 'language': language(claim),
                            'binding': {'status': 'about_sources', 'rows': [], 'table_numbers': []}, 'premises': []})
            continue
        verdict = VERDICT.match(claim.strip())
        if verdict:
            if question.startswith(PROPOSITION):
                proposition = question[len(PROPOSITION):].strip()
                binding = {'status': 'verdict', 'rows': [], 'table_numbers': [],
                           'asserts': 'true' if verdict.group(1) else 'false'}
                planned.append({'claim': claim, 'hypothesis': proposition, 'language': language(proposition),
                                'binding': binding, 'premises': claim_premises(proposition, binding, selection)})
            else:
                planned.append({'claim': claim, 'hypothesis': claim, 'language': language(claim),
                                'binding': {'status': 'unverifiable_verdict', 'rows': [], 'table_numbers': []},
                                'premises': []})
            continue
        continues = bool(index and ANAPHOR.match(claim))
        hypothesis = f'{claims[index - 1]} {claim}' if continues else claim
        planned.append(plan_claim(claim, hypothesis, selection, parts[index][0]))
        planned[-1]['body'] = parts[index][1]
        if continues:
            planned[-1]['antecedent'] = index - 1
        if index and details[index]['continues']:
            # The earlier parts of a sentence cut at a semicolon: they name the drug a later part is about.
            planned[-1]['context'] = f"{planned[index - 1].get('context', '')} {claims[index - 1]}".strip()
    return planned


def premise_flags(hypothesis, premise, body=None, context=None):
    """Consistency flags of one premise. 'restates_unit' marks a restated source unit and 'few_shared_words' a
    premise holding under half of the claim's own content words (`body`, without a lead-in); neither blocks the
    premise, but the second keeps its entailment from counting.

    Numbers, comparisons and units are read in the source text, not in the heading before it (stated_values). A
    claim naming no drug takes the drug names of `context`, the earlier parts of its sentence; 'names_other_drug'
    marks a premise that names drugs but none of the claim's.
    """
    flags = []
    head = premise.get('heading', '')
    claimed, stated = stated_values(hypothesis, head), stated_values(premise_body(premise), head)
    if numbers(claimed) - numbers(stated):
        flags.append('number_not_in_premise')
    # Prose only: a table cell states its negation after the column label ('Đỉnh tác dụng: Không đỉnh'), and
    # bound rows have their own negation checks.
    source = premise.get('source_text', premise['text'])
    if premise['kind'] != 'bound_row' and ' | ' not in source and polarity_flipped(hypothesis, source):
        flags.append('polarity_flipped')
    named, held = drug_names(hypothesis) or drug_names(context or ''), drug_names(premise['text'])
    if named - held:
        flags.append('name_not_in_premise')
        if held and not named & held:
            flags.append('names_other_drug')
    if relation_conflicts(claimed, stated):
        flags.append('comparator_mismatch')
    if unit_conflicts(claimed, stated):
        flags.append('unit_mismatch')
    if premise['kind'] == 'bound_row':
        flags += row_flags(hypothesis, premise)
    if shared_words(body or hypothesis, premise['text']) < MIN_SHARED_WORDS:
        flags.append('few_shared_words')
    elif not flags and copies(hypothesis, premise):
        flags.append('copies_unit')
    elif not flags and restates(hypothesis, premise):
        flags.append('restates_unit')
    elif not flags and premise['kind'] == 'bound_row':
        flags.append('restates_row')
    return flags


def score_premises(planned_claim, probabilities):
    """Scored premises in planned order, each with its deterministic consistency flags."""
    return [{'citation_id': p['citation_id'], 'kind': p['kind'], 'unit_index': p['unit_index'],
             **({'unit_indices': p['unit_indices']} if 'unit_indices' in p else {}),
             **({'unit_kind': p['unit_kind']} if 'unit_kind' in p else {}),
             'probs': [float(x) for x in probs],
             'flags': premise_flags(planned_claim['hypothesis'], p, planned_claim.get('body'),
                                    planned_claim.get('context'))}
            for p, probs in zip(planned_claim['premises'], probabilities)]


def premise_units(scored):
    """Source units a scored premise quotes: its unit, or the two ends of a lead-in span."""
    if scored.get('unit_indices'):
        return scored['unit_indices']
    return [scored['unit_index']] if scored.get('unit_index') is not None else []


def shortest_spans(entailed):
    """Entailing premises without the lead-in spans that only lengthen a shorter entailing span.

    Every span from the lead-in's unit to a later unit is a premise, and a span reaching past the unit that holds
    the claim entails it as well, so its far end would be shown as the claim's source. Of the entailing spans
    starting at one unit, only the shortest supports the claim.
    """
    first = {}
    for s in entailed:
        if s.get('kind') == 'span':
            key = (s['citation_id'], s['unit_indices'][0])
            if key not in first or s['unit_indices'][1] < first[key]['unit_indices'][1]:
                first[key] = s
    kept = [s for s in entailed if s.get('kind') != 'span' or first[(s['citation_id'], s['unit_indices'][0])] is s]
    # A run of sentences (window_premises) that holds a shorter supporting premise of its document adds only the
    # sentences around it, so it is left out.
    units = lambda s: set(premise_units(s))
    return [s for s in kept if s.get('kind') != 'window' or not any(
        o is not s and o['citation_id'] == s['citation_id'] and units(o) and units(o) < units(s) for o in kept)]


def _entailed(scored, threshold=None):
    """NLI entailment of at least ENTAIL_MIN ranked first; with `threshold`, a checker probability above it."""
    if threshold is not None:
        return scored['probs'][0] > threshold
    return scored['probs'][0] >= nli.ENTAIL_MIN and scored['probs'][0] >= max(scored['probs'])


def other_entries(entailed, scored):
    """Rows of an entailing row's table that lack the claim's numbers: other entries, not contradictions."""
    rows = {(s['citation_id'], s['unit_index']) for s in entailed if s.get('unit_kind') == 'table_row'}
    tables = {citation for citation, _ in rows}
    return [s for s in scored if s.get('unit_kind') == 'table_row' and s['citation_id'] in tables
            and (s['citation_id'], s['unit_index']) not in rows and 'number_not_in_premise' in s.get('flags', ())]


def blocked_by(scored):
    """Why a claim had no usable premise: the checks failed by premises stating all its numbers, if any."""
    complete = [s for s in scored if 'number_not_in_premise' not in s.get('flags', ())]
    found = {f for s in complete for f in s.get('flags', ()) if f in BLOCKING_FLAGS}
    return sorted(found) if complete else ['number_not_in_premise']


# NLI_CONFLICT_NOTE. On the main test set every claim labelled a conflict by the multilingual NLI contradiction alone
# was a false alarm: the model reads a related but different sentence as contradicting ("Không nên phối hợp ức chế men chuyển
# với ức chế thụ thể" at 0.94). A conflict therefore needs a deterministic difference (number, comparison, unit,
# negation, polarity, column or table row); an NLI contradiction alone leaves a claim unconfirmed, and a Vietnamese
# claim so left goes on to the English evidence. Verdicts on a proposition ("Đúng"/"Sai") still read NLI.


def judge(planned_claim, scored, threshold=None):
    """Label of one claim from its scored premises. `threshold` replaces the NLI entailment rule by a checker's
    decision rule (support_checker.THRESHOLD) for prose; verdicts on a proposition always read NLI."""
    status = planned_claim['binding']['status']
    usable = [s for s in scored if not BLOCKING_FLAGS & set(s.get('flags', ()))]
    contradiction = max((s['probs'][2] for s in scored), default=0.0)
    base = {'best_entailment': max((s['probs'][0] for s in usable), default=0.0), 'max_contradiction': contradiction,
            'flags': sorted({f for s in scored for f in s.get('flags', ())})}

    def result(label, support, rule, reason=None):
        support = support if label == 'supported' else []
        out = {**base, 'label': label, 'rule': rule,
               'supporting_citations': sorted({s['citation_id'] for s in support}),
               'supporting_units': sorted({(s['citation_id'], index) for s in support for index in premise_units(s)})}
        if reason:
            out['reason'] = reason
        return out

    if status == 'verdict':
        if planned_claim['binding']['asserts'] == 'true':
            if contradiction >= nli.CONTRADICTION_BLOCK:
                return result('contradicted', [], 'verdict_true_requires_entailment')
            entailed = [s for s in usable if _entailed(s)]
            return result('supported' if entailed else 'not_supported', entailed, 'verdict_true_requires_entailment')
        refuting = [s for s in scored if s['probs'][2] >= nli.CONTRADICTION_BLOCK]
        entailing = max((s['probs'][0] for s in scored), default=0.0)
        ok = bool(refuting) and entailing < nli.ENTAIL_MIN
        return result('supported' if ok else 'not_supported', refuting, 'verdict_false_requires_contradiction')
    rule = 'bound_row_requires_entailment' if status == 'bound' else 'prose_same_language_entailment'
    # A restated source unit is the source's own statement; other sentences cannot contradict it. A word for word
    # copy needs no NLI; a restatement in other order needs NLI to rank entailment first.
    copied = [s for s in usable if 'copies_unit' in s.get('flags', ())]
    restated = copied or [s for s in usable if RESTATED & set(s.get('flags', ()))
                          and (s['probs'][0] >= max(s['probs']) if threshold is None else _entailed(s, threshold))]
    if restated:
        out = result('supported', restated,
                     'copied_source_unit' if copied else 'restated_bound_row' if status == 'bound' else 'restated_source_unit')
        disputed = sorted({s['citation_id'] for s in scored if s['probs'][2] >= nli.CONTRADICTION_BLOCK})
        if disputed:
            out['contradicted_elsewhere'] = disputed
        return out
    # A premise holding under half of the claim's words supports it under no rule: the checker also accepts short,
    # general claims from unrelated sentences.
    entailed = shortest_spans([s for s in usable if _entailed(s, threshold) and not UNRELATED & set(s.get('flags', ()))])
    if entailed:
        # Only premises of the documents that entail the claim can contradict it, and not a sentence of such a
        # document that is about another drug.
        documents = {s['citation_id'] for s in entailed}
        others = [id(s) for s in other_entries(entailed, scored)]
        disputed = max((s['probs'][2] for s in scored if s['citation_id'] in documents and id(s) not in others
                        and not (UNRELATED | OTHER_SUBJECT) & set(s.get('flags', ()))), default=0.0)
        if disputed >= nli.CONTRADICTION_BLOCK:
            # NLI alone never labels a claim a conflict (NLI_CONFLICT_NOTE); the entailment is not counted either.
            return {**result('not_supported', [], rule), 'nli_contradiction': disputed}
        out = result('supported', entailed, rule)
        elsewhere = sorted({s['citation_id'] for s in scored
                            if s['citation_id'] not in documents and s['probs'][2] >= nli.CONTRADICTION_BLOCK})
        if elsewhere:
            out['contradicted_elsewhere'] = elsewhere
        return out
    # Without entailment, an NLI contradiction from a related premise passing the deterministic checks is recorded but
    # leaves the claim unconfirmed (NLI_CONFLICT_NOTE). A passage lacking the claim's numbers or drug names, or holding
    # under half of its words, says nothing against it.
    against = max((s['probs'][2] for s in usable if not UNRELATED & set(s.get('flags', ()))), default=0.0)
    extra = {'nli_contradiction': against} if against >= nli.CONTRADICTION_BLOCK else {}
    if scored and not usable:
        out = result('not_supported', [], rule, 'claim_inconsistent_with_source')
        out['blocked_by'] = blocked_by(scored)
        return out
    return {**result('not_supported', [], rule), **extra}


def translation_failures(source, translation, back):
    """Invariants of a round-trip translation: same numbers, units and comparisons in all three texts, same negation.

    Negation is compared between the source and its back-translation, both Vietnamese and read by one word list, and
    the English text fails only when it adds one, since English often writes a negation inside a word (non-pregnant,
    unawareness, unable, insufficient, intolerance). A negation the English text drops is missing from the
    back-translation made from it, where this check finds it.
    """
    failures = []
    if language(translation) != 'en' or language(back) != language(source):
        failures.append('wrong_language')
    if not numbers(source) == numbers(translation) == numbers(back):
        failures.append('numbers_changed')
    if not quantities(source) == quantities(translation) == quantities(back):
        failures.append('units_changed')
    if not relations(source) == relations(translation) == relations(back):
        failures.append('comparisons_changed')
    negated = bool(negation_words(source))
    if negated != bool(negation_words(back)) or (bool(negation_words(translation)) and not negated):
        failures.append('negation_changed')
    return failures


def probe_results(probabilities):
    return nli.probe_results(probabilities, PROBES)


def contract_passed(results):
    return nli.contract_passed(results, PROBES)


def claim_passed(planned_claim, verdict):
    if verdict['label'] != 'supported' or not verdict['supporting_citations']:
        return False
    if verdict.get('path') == 'translated':
        return True
    return planned_claim['binding']['status'] in {'bound', 'not_table', 'verdict'} and bool(planned_claim['premises'])


def failure_reason(planned_claim, verdict):
    if verdict['label'] == 'supported' and not verdict['supporting_citations']:
        return 'claim_unattributed'
    if verdict['label'] == 'contradicted' and not verdict.get('reason'):
        return 'claim_contradicted'
    if verdict.get('path') != 'translated':
        status = planned_claim['binding']['status']
        if status in {'unbound', 'conflict'}:
            return 'table_binding_failed'
        if status == 'unverifiable_verdict':
            return 'unverifiable_verdict'
        if status == 'about_sources':
            return 'claim_about_sources'
    if verdict.get('reason'):
        return verdict['reason']
    if not planned_claim['premises']:
        return 'no_same_language_evidence'
    return 'claim_not_verified'


def review_findings(planned_claim, scored):
    """What the related passages say about a claim that failed, for its label and the passage shown beside it.

    Related passages hold at least half of the claim's content words; whole documents are left out because a label
    needs one sentence or row to point at. In order: a passage stating every number of the claim but with another
    comparison, unit, negation or column ('differs'), else the nearest passage ('closest'). Nearest means most of the claim's words, then the highest entailment: NLI
    scores of passages it calls neutral do not order them. Returns None when no passage is related.

    A passage that does not name the claim's drug says nothing against the claim (a sulfonylurea row against
    "Metformin không gây tăng cân"). Only passages naming the drug can contradict or differ, they come first as the
    nearest passage, and a nearest passage lists what it lacks.
    A claim bound to no row has no premise: the row it names is shown, as differing when that row lacks its values.
    """
    row = (planned_claim.get('binding') or {}).get('named_row')
    if row and not scored:
        held = row['holds_numbers']
        return {'citation_id': row['citation_id'], 'kind': 'named_row', 'unit_index': row['unit_index'], 'flags': [],
                'relation': 'closest' if held else 'differs', 'differences': [] if held else ['value_not_in_row']}
    text = planned_claim.get('body') or planned_claim['hypothesis']
    related = [(s, shared_words(text, p['text']), p.get('source_text', p['text']))
               for s, p in zip(scored, planned_claim['premises'])
               if s['kind'] != 'document' and not UNRELATED & set(s.get('flags', ()))]
    if not related:
        return None
    nearest = lambda group: max(group, key=lambda item: (item[1], item[0]['probs'][0]))[0]
    about = [item for item in related if 'name_not_in_premise' not in item[0]['flags']]
    # An NLI contradiction alone does not make a passage differ (NLI_CONFLICT_NOTE); it is kept as a diagnostic.
    # A flipped phrase counts only where the sentence flipping it is related to the claim (related_flip).
    differing = [item for item in about if 'number_not_in_premise' not in item[0]['flags']
                 and ((CONFLICT_FLAGS - {'polarity_flipped'}) & set(item[0]['flags'])
                      or 'polarity_flipped' in item[0]['flags'] and related_flip(text, item[2]))]
    if differing:
        found = nearest(differing)
        return {**found, 'relation': 'differs', 'differences': sorted(CONFLICT_FLAGS & set(found['flags']))}
    found = nearest(about or related)
    return {**found, 'relation': 'closest', 'differences': sorted(MISSING_FLAGS & set(found['flags']))}


def review_status(planned_claim, verdict):
    """Label of a claim shown with its check: supported, conflict or unconfirmed.

    The label never decides whether a claim is displayed; under the annotate policy every claim is.
    """
    if claim_passed(planned_claim, verdict):
        return 'supported'
    if failure_reason(planned_claim, verdict) == 'claim_contradicted':
        return 'conflict'
    if verdict.get('path') != 'translated' and planned_claim['binding']['status'] == 'conflict':
        return 'conflict'
    if (verdict.get('nearest') or {}).get('relation') == 'differs':
        return 'conflict'
    return 'unconfirmed'


def shown_claims(planned, verdicts):
    """Indices of passed claims that may be displayed; a claim continuing an earlier one needs that one shown."""
    shown = set()
    for index, (claim, verdict) in enumerate(zip(planned, verdicts)):
        antecedent = claim.get('antecedent')
        if claim_passed(claim, verdict) and (antecedent is None or antecedent in shown):
            shown.add(index)
    return shown


def decide(check, planned, verdicts, verifier_contract_passed):
    if check['reasons']:
        return 'fallback', 'deterministic_checks'
    if check['abstained']:
        return 'abstain', 'model_abstained'
    if not verifier_contract_passed:
        return 'fallback', 'verifier_contract_failed'
    if not planned:
        return 'fallback', 'no_claims'
    if len(verdicts) != len(planned):
        return 'fallback', 'claim_not_verified'
    reasons = {failure_reason(p, v) for p, v in zip(planned, verdicts) if not claim_passed(p, v)}
    if not reasons:
        return 'verified_answer', 'all_claims_supported'
    # Unconfirmed claims are left out and the passed ones shown; any other failure withholds the draft.
    shown = shown_claims(planned, verdicts)
    if reasons <= UNCONFIRMED and shown:
        # A left-out qualifier or conclusion would change what the shown claims say.
        if any(QUALIFIER.match(p['claim'].strip()) for i, p in enumerate(planned) if i not in shown):
            return 'fallback', 'omitted_claim_qualifies_answer'
        return 'verified_answer', 'unconfirmed_claims_omitted'
    return 'fallback', min(reasons, key=lambda r: REASON_ORDER.index(r) if r in REASON_ORDER else len(REASON_ORDER))
