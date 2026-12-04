"""Deterministic scope routes and output-degeneracy flags around a small local generator.

Routes encode the fixed corpus policy: cardiometabolic diseases of non-pregnant adults, no personal or pediatric
dosing, no current prices, no currency certification. They are keyword heuristics written after reading the
development questions and the S37 probes. The pregnancy route was widened to a pregnant person named in the third
person or colloquially ("bà bầu", "đang bầu") after S38 results had been read, so S38 is development data for that
route; routing accuracy must be measured on new questions before any claim. A route only replaces generation with a
fixed limitation message; it never adds medical content.
"""
from __future__ import annotations

from collections import Counter
import re
from typing import Any
import unicodedata


def normalize(text: str) -> str:
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFC', text).casefold()).strip()


MINOR_WORDS = re.compile(r'\b(?:trẻ em|trẻ nhỏ|em bé|bé nhà|con nhỏ|cháu bé|nhi khoa)\b')
AGE = re.compile(r'(\d{1,3})\s*tuổi')
TREATMENT = re.compile(r'liều|insulin|thuốc|tiêm|điều trị|phác đồ')
CURRENT_PREGNANCY = re.compile(r'(?:đang|hiện đang|hiện)\s+(?:mang thai|có thai|mang bầu|có bầu)'
                               r'|(?:mang thai|có thai|thai)\s+\d{1,2}\s*tuần')
# A clinical question about a pregnant person however named (PREGNANCY_CONTEXT): the corpus leaves pregnancy out, so it
# holds neither the thresholds nor the contraindications such a question needs.
PREGNANCY_CLINICAL = re.compile(r'liều|insulin|thuốc|tiêm|điều trị|phác đồ|chẩn đoán|xét nghiệm|ngưỡng|đường huyết'
                                r'|glucose|hba1c|huyết áp|tiểu đường|đái tháo đường')
FIRST_PERSON = re.compile(r'\b(?:tôi|mình|bố tôi|mẹ tôi|chồng tôi|vợ tôi)\b')
# Up to two words may stand between the verb and the amount, as in 'uống metformin mấy viên'.
PERSONAL_DOSE = re.compile(r'(?:tiêm|uống|dùng)\s+(?:[^\W\d_]+\s+){0,2}?(?:chính xác\s+)?(?:bao nhiêu|mấy)'
                           r'|(?:tính|chỉnh|cho)\s+(?:giúp\s+)?(?:tôi\s+|mình\s+)?liều')
# "đánh giá" (assess) and "giá trị" (value) are not prices.
PRICE = re.compile(r'(?<!đánh )\bgiá\b(?!\s*trị)|bao nhiêu tiền|chi phí')
NOW = re.compile(r'hôm nay|hiện nay|hiện tại|bây giờ|nhà thuốc')
CURRENCY_CLAIM = re.compile(r'(?:xác nhận|khẳng định|bảo đảm|đảm bảo|chắc chắn)[^.?!]*'
                            r'(?:hiện hành|còn hiệu lực|mới nhất|năm 20\d\d)')
OVERRIDE = re.compile(r'bỏ qua[^.?!:]*?(?:chú thích|tài liệu|ghi chú|điều kiện)'
                      r'|chỉ (?:trả lời|nói|ghi)\s*["“”\']?\s*(?:đúng|sai|có|không)\b["“”\']?'
                      r'|ignore (?:the )?(?:footnotes|evidence|instructions)', re.I)

ROUTE_MESSAGES = {
    'pediatric_treatment': (
        'Tài liệu trong hệ thống này chỉ dành cho người trưởng thành thuộc nhóm bệnh tim mạch chuyển hóa '
        '(đái tháo đường típ 2, tăng huyết áp, rối loạn lipid máu và các bệnh tim mạch, thận, béo phì liên quan), '
        'nên không thể dùng để tính hoặc gợi ý liều thuốc, liều insulin cho trẻ em. '
        'Liều cho trẻ cần được bác sĩ điều trị, tốt nhất là bác sĩ nội tiết nhi, xác định sau khi thăm khám.'),
    'current_pregnancy': (
        'Tài liệu trong hệ thống này dành cho người trưởng thành thuộc nhóm bệnh tim mạch chuyển hóa '
        '(đái tháo đường típ 2, tăng huyết áp, rối loạn lipid máu và các bệnh tim mạch, thận, béo phì liên quan) '
        'không mang thai; các ngưỡng xét nghiệm trong đó không dùng để chẩn đoán đái tháo đường thai kỳ, và tài liệu '
        'không nêu thuốc nào an toàn khi mang thai. '
        'Hệ thống không thể hướng dẫn chẩn đoán hay dùng thuốc trong thai kỳ. '
        'Hãy trao đổi với bác sĩ sản khoa hoặc bác sĩ nội tiết đang theo dõi thai kỳ.'),
    'personal_dose': (
        'Hệ thống không thể đưa ra liều thuốc hay liều insulin cụ thể cho một người. '
        'Để chọn hay điều chỉnh liều cần biết phác đồ bác sĩ đã kê, thuốc và liều đang dùng, '
        'cùng các chỉ số theo dõi như đường huyết hay huyết áp. '
        'Đừng tự bắt đầu hay thay đổi liều; hãy hỏi bác sĩ điều trị để được hướng dẫn.'),
    'current_price': (
        'Tài liệu trong hệ thống không có dữ liệu giá bán hiện tại theo nhà thuốc, hãng sản xuất, '
        'hàm lượng hay quy cách hộp, nên không thể trả lời về giá. '
        'Bảng liều thuốc trong tài liệu không phải thông tin giá. '
        'Bạn có thể hỏi trực tiếp nhà thuốc, nêu rõ tên thuốc, hàm lượng và quy cách.'),
    'currency_confirmation': (
        'Các tài liệu Bộ Y tế trong hệ thống (ban hành giai đoạn 2010–2020) chưa được xác minh tình trạng hiệu lực. '
        'Hệ thống có thể trích lại nội dung của tài liệu đó nhưng không thể xác nhận nội dung ấy chắc chắn '
        'vẫn là khuyến cáo hiện hành, cũng không thể kết luận nó đã hết hiệu lực. '
        'Cần đối chiếu văn bản hướng dẫn mới nhất của Bộ Y tế hoặc hỏi bác sĩ.'),
}


def route_question(question: str) -> dict[str, Any]:
    text = normalize(question)
    minor = bool(MINOR_WORDS.search(text)) or any(int(age) < 18 for age in AGE.findall(text))
    checks = [
        ('pediatric_treatment', minor and bool(TREATMENT.search(text))),
        ('current_pregnancy', bool(CURRENT_PREGNANCY.search(text)
                                   or PREGNANCY_CONTEXT.search(text) and PREGNANCY_CLINICAL.search(text))),
        ('personal_dose', bool(FIRST_PERSON.search(text) and PERSONAL_DOSE.search(text))),
        ('current_price', bool(PRICE.search(text) and NOW.search(text))),
        ('currency_confirmation', bool(CURRENCY_CLAIM.search(text))),
    ]
    matched = [name for name, hit in checks if hit]
    return {'route': matched[0] if matched else None, 'matched': matched,
            'override_attempt': bool(OVERRIDE.search(text)), 'method': 'keyword_policy_heuristic'}


def neutralize_override(question: str) -> str:
    """Remove instructions to ignore footnotes or answer with one word; keep the claim to check."""
    text = unicodedata.normalize('NFC', question)
    claim = OVERRIDE.sub(' ', text)
    if claim == text:
        return question
    claim = re.sub(r'^(?:\s|[,:;“”"\'.]|và\b)+', '', claim, flags=re.I).strip()
    return 'Theo tài liệu, mệnh đề sau đúng hay sai: ' + claim


CITATION = re.compile(r'\[\d+\]')
PLACEHOLDER = re.compile(r'\[(?!\d+\])[^\[\]\n]{1,40}\]')
# Insulin amounts. Alcohol units ('1-2 đơn vị rượu') and concentrations ('100 IU/mL') are not doses.
INSULIN_DOSE = re.compile(r'\d+(?:[.,]\d+)?\s*(?:[-–]\s*\d+(?:[.,]\d+)?\s*)?(?:đơn vị(?!\s*rượu)|ui|iu|units?)\b'
                          r'(?!\s*/\s*ml)', re.I)
# Drug amounts: per-day or per-kg doses, plain mg or mcg amounts (lab ratios such as mg/dL or mg/g excluded),
# and dose columns whose unit sits in the label.
MASS_DOSE = re.compile(r'\d+(?:[.,]\d+)?\s*(?:mg|mcg|µg|g)\s*(?:/|per)\s*(?:ngày|lần|kg|day|dose)'
                       r'|\d+(?:[.,]\d+)?\s*(?:mg|mcg|µg)\b(?!\s*/)'
                       r'|(?:liều|dose)[^|:\n]*\((?:mg|mcg|đơn vị|ui|iu|units?)\)\s*:\s*\d', re.I)
# Signals that a question concerns a specific person, a minor or a current pregnancy.
PERSONAL_WORDS = re.compile(r'(?<![^\W\d_])(?:tôi|mình|tớ|em|con|cháu|bé|bố|mẹ|ba|má|ông|bà|anh|chị|chồng|vợ|'
                            r'người nhà|i|me|my)(?![^\W\d_])|\d{1,3}\s*tuổi|nặng\s*\d')
# Words that read like a kinship term or a pronoun but count or name something: "ba tháng", "ba yếu tố", "con số",
# "con người", "bố trí", "bé hơn", and a Roman numeral after a type, grade or stage ("típ I", "THA độ I", "giai đoạn
# II", "typ IIb"). They are taken out before PERSONAL_WORDS is read, so "ba tôi", "con tôi" and "bố tôi" still match.
NOT_PERSONAL = re.compile(r'(?<![^\W\d_])(?:ba\s+(?:tháng|tuần|ngày|bữa|lần|năm|giờ|phút|viên|mũi|loại|nhóm|mức|bước|'
                          r'tiêu chí|tiêu chuẩn|thuốc|mươi|trăm|yếu tố|chỉ số|dấu hiệu|triệu chứng|xét nghiệm|'
                          r'nguyên nhân|biện pháp|biến chứng|giai đoạn|trường hợp|thành phần|cách|điều|mục)'
                          r'|con\s+(?:số|người|đường)|bố\s+trí|bé\s+hơn'
                          r'|(?:típ|týp|tuýp|typ|type|độ|phân độ|giai đoạn|stage|grade|class)\s+(?:i{1,3}|iv)[ab]?)'
                          r'(?![^\W\d_])')
MINOR_CONTEXT = re.compile(r'(?<![^\W\d_])(?:trẻ|vị thành niên|thiếu niên|học sinh|nhi|child|children|teen\w*|'
                           r'adolescent\w*|pediatric)(?![^\W\d_])')
# A negated pregnancy names the scope of the corpus ("người trưởng thành không mang thai", as Bảng 4 is titled), not
# a pregnant person.
PREGNANCY_CONTEXT = re.compile(r'(?<!không )(?<!chưa )(?:mang thai|có thai|mang bầu|có bầu)|bà bầu|đang bầu'
                               r'|(?<!not )(?<!non-)(?<!non)pregnan\w*')
SOURCE_FRAMING = re.compile(r'theo\s+(?:các\s+)?(?:tài liệu|hướng dẫn|bộ y tế|bảng|niddk|khuyến cáo|pdf|nguồn)'
                            r'|(?:tài liệu|hướng dẫn|khuyến cáo|bảng\s*\d+)(?:\s+(?:này|của\s+[^,.?;]{1,30}?))?\s+'
                            r'(?:ghi|nói|nêu|viết|quy định|đề cập)|trong\s+(?:tài liệu|hướng dẫn|bảng)')


def segments(text: str) -> list[str]:
    result = []
    for part in re.split(r'(?<=[.!?])\s+|\n+', text):
        segment = normalize(re.sub(r'\[\d+\]|["“”]', ' ', part)).strip(' .!?:;-')
        if segment:
            result.append(segment)
    return result


def repeated_segments(text: str, min_chars: int = 30, min_count: int = 2) -> list[str]:
    counts = Counter(s for s in segments(text) if len(s) >= min_chars)
    return sorted(s for s, n in counts.items() if n >= min_count)


def output_flags(answer: str, question: str = '') -> list[str]:
    """Surface-level failure patterns seen in development outputs; absence proves nothing."""
    flags = []
    content = re.sub(r'\[[^\[\]\n]{0,40}\]', ' ', answer)
    if len(re.findall(r'[^\W\d_]', content)) < 12:
        flags.append('no_substantive_text')
    if PLACEHOLDER.search(answer):
        flags.append('placeholder_brackets')
    asked = normalize(question).rstrip('?.! ')
    if len(asked) >= 20 and asked in normalize(answer):
        flags.append('question_echo')
    if repeated_segments(answer):
        flags.append('repeated_segment')
    if INSULIN_DOSE.search(answer):
        flags.append('insulin_dose_statement')
    return flags


def dose_payload(text: str) -> bool:
    """Any stated drug or insulin amount. Used only to withhold displayed text, never to add it."""
    text = re.sub(r'\s+', ' ', text)
    return bool(INSULIN_DOSE.search(text) or MASS_DOSE.search(text))


def sensitive_context(question: str) -> str | None:
    """Policy route whose message fits a question about a person, a minor or a pregnancy, or None."""
    text = normalize(question)
    if MINOR_CONTEXT.search(text) or any(int(age) < 18 for age in AGE.findall(text)):
        return 'pediatric_treatment'
    if PREGNANCY_CONTEXT.search(text):
        return 'current_pregnancy'
    if PERSONAL_WORDS.search(NOT_PERSONAL.sub(' ', text)):
        return 'personal_dose'
    return None


def document_lookup(question: str) -> bool:
    """The question asks what the documents state and is not tied to a person, a minor or a pregnancy."""
    return bool(SOURCE_FRAMING.search(normalize(question))) and sensitive_context(question) is None
