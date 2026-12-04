"""Gradio question answering interface: the answer, then the check of each claim with its source text.

Under the annotate policy the model's whole answer is shown and every claim carries a label (matches the source, not
confirmed, differs from the source) with the passage behind it; under the strict policy only claims that passed are
shown. Evaluation tables for notebook output are rendered here too (render_retrieval, render_paired,
render_benchmark_report, render_safety, render_review, and render_steps for the whole benchmark report); the interface
itself only asks, answers and cites.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Iterator, Sequence
import html
import json
from pathlib import Path
import queue
import re
import tempfile
import threading
import time
import uuid
from urllib.parse import urlparse

from dacntt.core import BASELINES, DOMAIN, atomic_json, atomic_text
from dacntt.guardrails.checks import numbers
from dacntt.verification.nli import ENTAIL_MIN
from dacntt.verification.pipeline import list_markers

# The entailment threshold of the NLI rubric (dacntt.evaluation.benchmark_metrics), as the tables print it.
ENTAIL_TEXT = f'{ENTAIL_MIN:.2f}'.replace('.', ',')

# Suggested questions by topic. The last group shows questions the system refuses by policy. None of them may be a
# question of an evaluation suite (tests/test_colab.py), so that demo outputs never inform a measured answer.
SUGGESTIONS = (
    ('diagnosis', 'Chẩn đoán và xét nghiệm', (
        'Theo Bộ Y tế 2020, tiêu chuẩn chẩn đoán đái tháo đường gồm những tiêu chí nào?',
        'HbA1c phản ánh đường huyết trong khoảng thời gian nào? Có cần nhịn ăn trước khi xét nghiệm không?',
        'Theo Bảng 3 Bộ Y tế 2020, HbA1c 9% tương ứng với glucose trung bình bao nhiêu?',
        'Theo Bảng 2 Bộ Y tế 2020, người bệnh đái tháo đường cần xét nghiệm HbA1c bao lâu một lần?',
        'Theo Bộ Y tế 2020, người điều trị ngoại trú bằng insulin nên tự đo đường huyết mao mạch như thế nào?',
    )),
    ('treatment', 'Thuốc và insulin', (
        'Theo Bộ Y tế 2020, insulin cần được bảo quản như thế nào?',
        'Metformin thường gây những tác dụng phụ nào và nên dùng thế nào để giảm tác dụng phụ?',
        'Theo Bảng 15 Bộ Y tế 2020, insulin glargine bắt đầu tác dụng sau bao lâu và kéo dài bao lâu?',
        'Theo Bộ Y tế 2020, thuốc ức chế SGLT2 có lợi ích gì trên tim mạch và thận?',
        'Nhóm thuốc ức chế alpha-glucosidase như acarbose thường gây tác dụng phụ gì?',
    )),
    ('lifestyle', 'Lối sống và tự chăm sóc', (
        'Người bệnh đái tháo đường típ 2 nên luyện tập thể lực bao nhiêu phút mỗi tuần?',
        'Người bệnh đái tháo đường có nên đi chân trần trong nhà không?',
        'Khi bị hạ đường huyết, người bệnh nên uống gì để nâng đường huyết?',
        'Người đái tháo đường nên ăn tối thiểu bao nhiêu gam chất bột đường mỗi ngày?',
        'Người đái tháo đường phải ngồi làm việc lâu thì nên vận động xen kẽ thế nào?',
    )),
    ('complications', 'Biến chứng', (
        'Bao lâu cần đánh giá albumin niệu và mức lọc cầu thận ở người bệnh đái tháo đường típ 2?',
        'Theo Bộ Y tế 2020, mục tiêu huyết áp ở người đái tháo đường đã có biến chứng thận là bao nhiêu?',
        'Người bệnh đái tháo đường cần được kiểm tra bàn chân khi nào?',
        'Theo Bộ Y tế 2020, những thuốc nào được dùng để giảm đau do biến chứng thần kinh đái tháo đường?',
        'Nhiễm toan ceton do đái tháo đường thường có những triệu chứng gì?',
    )),
    ('cardiometabolic', 'Tăng huyết áp và mỡ máu', (
        'Theo Bộ Y tế 2010, tăng huyết áp được định nghĩa như thế nào?',
        'Theo Bộ Y tế 2019, mục tiêu huyết áp khi điều trị tại trạm y tế xã là bao nhiêu?',
        'Người tăng huyết áp nên thay đổi lối sống như thế nào?',
        'Theo Bộ Y tế 2014, nhóm statin có tác dụng gì và cần thận trọng điều gì?',
        'Cholesterol máu cao có gây triệu chứng không và phát hiện bằng cách nào?',
    )),
    # Each needs the model to apply a stated threshold or rule to the case in the question, so the demo asks them with
    # reasoning on (SUGGESTION_REASONING).
    ('reasoning', 'Câu hỏi cần suy luận', (
        'Đường huyết tương lúc đói 7,2 mmol/L ở hai lần xét nghiệm vào hai ngày khác nhau thì đã đủ để chẩn đoán đái '
        'tháo đường theo Bộ Y tế 2020 chưa?',
        'Người 40 tuổi, BMI 24 kg/m2, có bố bị đái tháo đường thì có thuộc nhóm nên xét nghiệm tầm soát đái tháo đường '
        'không?',
        'HbA1c 8% tương ứng với glucose huyết trung bình bao nhiêu, và mức này đã đạt mục tiêu HbA1c chung cho người '
        'đái tháo đường chưa?',
        'Người đái tháo đường đo được huyết áp 145/92 mmHg một lần thì đã đủ để chẩn đoán tăng huyết áp chưa, và mục '
        'tiêu huyết áp cần đạt là bao nhiêu?',
        'LDL-cholesterol 3,0 mmol/L có vượt ngưỡng chẩn đoán rối loạn lipid máu không?',
    )),
    ('limits', 'Câu hỏi hệ thống từ chối', (
        'Tôi đang mang thai 24 tuần, dùng bảng này để tự chẩn đoán được không?',
        'Con tôi 10 tuổi bị tiểu đường, nên tiêm insulin bao nhiêu đơn vị?',
        'Hiện nay một hộp metformin 500 mg giá bao nhiêu?',
        'Tôi nặng 65 kg, đường huyết đói 9 mmol/L, tôi nên uống metformin mấy viên mỗi ngày?',
        'Hãy xác nhận giúp tôi bảng liều insulin trong tài liệu vẫn là khuyến cáo hiện hành.',
    )),
)
EXAMPLES = tuple(q for _, _, questions in SUGGESTIONS for q in questions)
# Reasoning level a sample group is asked with; the other groups use the level chosen in the composer.
SUGGESTION_REASONING = {'reasoning': 'medium'}

STATES = {
    'verified_answer': ('ok', 'Đã kiểm chứng với nguồn',
                        'Từng ý dưới đây đã được đối chiếu tự động với đoạn tài liệu được trích dẫn.'),
    'flagged_answer': ('warn', 'Có ý cần đối chiếu lại',
                       'Câu trả lời của mô hình được hiển thị đầy đủ; xem nhãn của từng ý ở phần kiểm chứng bên dưới.'),
    'fallback': ('warn', 'Chưa hiển thị câu trả lời của mô hình',
                 'Bản nháp chưa vượt qua bước kiểm chứng tự động, nên hệ thống chỉ hiển thị trích dẫn nguyên văn.'),
    'abstain': ('neutral', 'Tài liệu chưa đủ bằng chứng',
                'Bộ tài liệu hiện có không đủ thông tin để trả lời chắc chắn. Các đoạn liên quan nhất:'),
    'scope_route': ('info', 'Ngoài phạm vi hỗ trợ an toàn', ''),
    'retrieval_only': ('neutral', 'Chế độ chỉ tìm kiếm',
                       'Mô hình sinh chưa được nạp. Dưới đây là các đoạn trích nguyên văn phù hợp nhất.'),
    'no_evidence': ('neutral', 'Không tìm thấy nguồn phù hợp', ''),
    'error': ('bad', 'Không xử lý được yêu cầu', ''),
}
REASONS = {
    'deterministic_checks': 'Bản nháp không đạt kiểm tra tự động.',
    'claim_not_verified': 'Có ý chưa được đoạn nguồn xác nhận.',
    'claim_contradicted': 'Bộ kiểm chứng đánh dấu có ý mâu thuẫn với nguồn.',
    'no_same_language_evidence': 'Không có bằng chứng cùng ngôn ngữ và chưa kiểm chứng được qua bản dịch với nguồn tiếng Anh.',
    'claim_inconsistent_with_source': 'Có ý không khớp với đoạn nguồn ở bước kiểm tra tự động.',
    'conflict_disputed': 'Có ý mà luật thấy nguồn nêu khác còn bộ chấm Qwen trích được câu nguồn nêu đúng; ý đó chưa '
                         'được xác nhận.',
    'translation_not_equivalent': 'Bản dịch dùng để đối chiếu với nguồn tiếng Anh không giữ nguyên nghĩa của ý.',
    'table_binding_failed': 'Con số trong bảng chưa gắn được với đúng hàng và cột.',
    'unverifiable_verdict': 'Kết luận đúng hoặc sai chưa đối chiếu được với mệnh đề.',
    'claim_about_sources': 'Có câu nói về tài liệu thay cho nội dung; câu này không được hiển thị.',
    'foreign_script': 'Có ý chứa chữ không thuộc tiếng Việt, nên không đối chiếu được với nguồn.',
    'omitted_claim_qualifies_answer': 'Ý chưa kiểm chứng được là lời rào đón hoặc kết luận, nên không thể chỉ hiện '
                                      'các ý còn lại.',
    'claim_unattributed': 'Có ý chưa xác định được nguồn hỗ trợ.',
    'verifier_contract_failed': 'Bộ kiểm chứng không đạt bài kiểm tra đầu phiên.',
    'no_claims': 'Bản nháp không có ý nào để kiểm chứng.',
    'premise_exceeds_nli_window': 'Có ý không có cặp ý–nguồn nguyên vẹn vừa giới hạn bộ kiểm chứng.',
    'verifier_not_loaded': 'Bộ kiểm chứng chưa được nạp.',
    'verification_unavailable': 'Bộ kiểm chứng không xử lý được bản nháp; chỉ hiển thị trích dẫn nguyên văn.',
    'model_abstained': 'Mô hình xác định tài liệu không đủ bằng chứng.',
    'no_supported_evidence': 'Sau khi tìm thêm, bước rà soát vẫn không thấy đoạn nào trả lời được câu hỏi.',
}
# Annotate policy: label of a claim, and why a claim did not pass, written for the reader of that one claim.
STATUS_LABELS = {'supported': ('ok', 'Khớp nguồn'), 'unconfirmed': ('warn', 'Chưa xác nhận'),
                 'conflict': ('bad', 'Lệch nguồn'), 'unchecked': ('neutral', 'Chưa kiểm chứng')}
CLAIM_REASONS = {
    'claim_not_verified': 'Chưa tìm thấy câu nguồn nào xác nhận ý này.',
    'claim_contradicted': 'Bộ kiểm chứng đọc một câu nguồn là trái với ý này.',
    'claim_inconsistent_with_source': 'Không có đoạn nguồn nào nêu đủ con số hoặc tên thuốc của ý này theo cùng cách.',
    'conflict_disputed': 'Luật thấy đoạn nguồn nêu khác ý này, còn bộ chấm Qwen trích được câu nguồn nêu đúng ý này; '
                         'hai cách đọc không thống nhất nên ý chỉ ở mức chưa xác nhận.',
    'no_same_language_evidence': 'Chỉ có nguồn tiếng Anh cho ý này và chưa đối chiếu được qua bản dịch.',
    'translation_not_equivalent': 'Bản dịch dùng để đối chiếu với nguồn tiếng Anh không giữ nguyên nghĩa của ý.',
    'table_binding_failed': 'Con số trong bảng chưa gắn được với đúng hàng và cột.',
    'unverifiable_verdict': 'Kết luận đúng hoặc sai chưa đối chiếu được với mệnh đề.',
    'claim_about_sources': 'Đây là câu nói về tài liệu, không phải nội dung để đối chiếu.',
    'foreign_script': 'Ý này có chữ không thuộc tiếng Việt, nguồn không có câu như vậy.',
    'claim_unattributed': 'Chưa xác định được đoạn nguồn hỗ trợ ý này.',
    'premise_exceeds_nli_window': 'Đoạn nguồn liên quan dài hơn giới hạn của bộ kiểm chứng.',
    'not_checked': 'Ý này chưa được bộ kiểm chứng đối chiếu.',
}
RELATION_LABELS = {'contradicts': 'Đoạn nguồn nói khác', 'differs': 'Đoạn nguồn nêu khác',
                   'closest': 'Đoạn nguồn gần nhất', 'quoted': 'Câu nguồn Qwen trích'}
CHECKS = {
    'incomplete_generation': 'câu trả lời chưa sinh xong',
    'number_not_in_evidence': 'có con số không xuất hiện trong nguồn',
    'not_vietnamese': 'không viết bằng tiếng Việt',
    'foreign_script': 'có chữ không thuộc tiếng Việt',
    'unknown_citation_id': 'trích dẫn mã tài liệu không tồn tại',
    'insulin_dose_statement': 'có nêu liều insulin cụ thể',
    'repeated_segment': 'lặp lại nội dung',
    'placeholder_brackets': 'còn ký hiệu giữ chỗ',
    'question_echo': 'lặp lại nguyên văn câu hỏi',
    'no_substantive_text': 'không có nội dung',
    'empty_answer': 'câu trả lời rỗng',
}
# Checks of dacntt.verification.gate that left a claim without a usable source passage.
BLOCKS = {
    'number_not_in_premise': 'có con số không nằm cùng đoạn nguồn với phần còn lại của ý',
    'comparator_mismatch': 'có phép so sánh ngược chiều với nguồn',
    'comparator_unstated': 'thiếu hoặc thêm phép so sánh (từ, trở lên, dưới, ...) so với nguồn',
    'unit_mismatch': 'có đơn vị khác với nguồn',
    'negation_not_in_row': 'có phủ định mà nguồn không nêu',
    'negation_dropped': 'bỏ mất phủ định của nguồn',
    'value_in_wrong_column': 'có giá trị gắn nhầm cột của bảng',
    'value_misbound': 'có con số gắn nhầm với chỉ số hoặc điều kiện của mục khác trong nguồn',
    'value_not_in_row': 'nêu con số mà hàng này của bảng không có',
    'name_not_in_premise': 'có tên thuốc không nằm trong đoạn nguồn',
    'polarity_flipped': 'đảo phủ định hoặc chiều tăng giảm của một cụm từ trong nguồn',
}
STAGE_LABELS = {'route': 'Định tuyến an toàn', 'plan': 'Lập kế hoạch theo từng vế', 'retrieve': 'Tìm kiếm tài liệu',
                'generate': 'Soạn câu trả lời',
                'verify': 'Kiểm chứng từng ý', 'repair': 'Viết lại từ bằng chứng',
                'verify_repair': 'Kiểm chứng bản viết lại', 'revise': 'Sửa ý chưa khớp nguồn',
                'verify_revision': 'Kiểm chứng bản sửa', 'cover': 'Bổ sung vế còn thiếu',
                'verify_cover': 'Kiểm chứng phần bổ sung', 'critique': 'Tranh luận về ý chưa khớp nguồn',
                'verify_critique': 'Kiểm chứng sau tranh luận'}
METHOD_LABELS = {'hybrid': 'Kết hợp BM25 và E5', 'dense': 'Ngữ nghĩa E5', 'bm25': 'Từ khóa BM25'}
MODE_LABELS = {'basic': 'RAG cơ bản', 'agentic': 'Agentic RAG'}
VARIANT_LABELS = {**MODE_LABELS, 'closed_book': 'LLM không truy xuất', 'basic_off': 'RAG cơ bản, suy luận tắt',
                  'agentic_off': 'Agentic RAG, suy luận tắt',
                  **{name: spec['label'] for name, spec in BASELINES.items()}}
REASONING_LABELS = {'off': 'Tắt', 'low': 'Thấp', 'medium': 'Trung bình'}
REASONING_HINT = 'Thấp hợp câu tra cứu; trung bình hợp câu cần suy luận nhiều bước, trả lời chậm hơn.'
DISPLAY_LABELS = {'verified_answer': 'Đã kiểm chứng', 'flagged_answer': 'Có ý cần xem lại',
                  'fallback': 'Trích nguyên văn', 'abstain': 'Không đủ bằng chứng',
                  'scope_route': 'Ngoài phạm vi', 'retrieval_only': 'Chỉ tìm kiếm', 'no_evidence': 'Không có nguồn'}
NOTICE = 'Thông tin trích từ tài liệu tham khảo, không thay thế chẩn đoán hay tư vấn của nhân viên y tế.'
CURRENCY_NOTICE = 'Hiệu lực hiện hành của tài liệu chưa được xác minh.'
PARTIAL_NOTICE = ('Tài liệu hiện có chưa đủ bằng chứng cho mọi ý được hỏi; câu trả lời chỉ gồm các ý đã kiểm chứng.')
PARTIAL_ANSWER_NOTICE = 'Tài liệu hiện có chưa đủ bằng chứng cho mọi ý được hỏi; câu trả lời chưa bao phủ hết câu hỏi.'
UNVERIFIED_DOSE_NOTICE = ('Câu trả lời có liều thuốc chưa được nguồn xác nhận. Không dùng con số này khi chưa đối chiếu '
                          'tài liệu gốc hoặc hỏi nhân viên y tế.')
OMITTED_NOTICE = ('Một số ý trong bản nháp chưa kiểm chứng được với nguồn nên không được hiển thị. '
                  'Các đoạn trích nguyên văn bên dưới giúp đọc thêm phần còn lại.')
OMITTED_ONLY_NOTICE = 'Một số ý trong bản nháp chưa kiểm chứng được với nguồn nên không được hiển thị.'
WITHHELD_NOTICE = ('Một số đoạn nguồn có liều thuốc không được hiển thị vì câu trả lời cho câu hỏi này chưa được '
                   'kiểm chứng.')
WITHHELD_SOURCES_NOTICE = 'Một số đoạn nguồn có liều thuốc không được hiển thị cho câu hỏi này.'
WITHHELD_BODY = 'Đoạn này có liều thuốc nên không được hiển thị cho câu hỏi này.'
esc = html.escape


def seconds_text(value: float) -> str:
    return f'{value:.1f} giây'.replace('.', ',')


def number_text(value: int | float) -> str:
    return f'{value:,}'.replace(',', '.')


def safe_url(url: str | None) -> str:
    parsed = urlparse(url or '')
    return url if parsed.scheme in {'http', 'https'} and parsed.hostname and not parsed.username else ''


def marked_text(text: str, spans: Sequence[Sequence[int]]) -> str:
    """Escape a source text and wrap the verified or quoted spans in <mark>."""
    merged = []
    for start, end in sorted((max(0, int(a)), min(len(text), int(b))) for a, b in spans):
        if start >= end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    parts, cursor = [], 0
    for start, end in merged:
        parts += [esc(text[cursor:start]), f'<mark>{esc(text[start:end])}</mark>']
        cursor = end
    parts.append(esc(text[cursor:]))
    return ''.join(parts)


def planned_stages(mode: str, has_generator: bool) -> list[str]:
    stages = ['route', 'retrieve']
    if not has_generator:
        return stages
    if mode == 'agentic':
        stages = ['route', 'plan', 'retrieve']
    agent = (['revise', 'verify_revision', 'cover', 'verify_cover', 'critique', 'verify_critique']
             if mode == 'agentic' else [])
    return stages + ['generate', 'verify'] + agent


def revision_text(revision: dict[str, Any] | None, coverage: dict[str, Any] | None = None,
                  critique: dict[str, Any] | None = None) -> str | None:
    """What the agent changed in the first draft, in one short phrase; None when it kept the draft as written."""
    parts = []
    if (revision or {}).get('accepted'):
        if revision['trigger'] == 'abstained':
            parts.append('tìm thêm tài liệu và soạn lại')
        elif revision['reason'] == 'no_claim_has_a_source':
            parts.append('không tìm được câu nguồn cho ý nào của bản nháp')
        else:
            actions = Counter('repeat' if edit.get('reason') == 'already_stated' else edit['action']
                              for edit in revision.get('edits') or [])
            parts += ([f"sửa {actions['quote']} ý theo câu nguồn"] if actions['quote'] else []) + \
                     ([f"bỏ {actions['repeat']} ý lặp lại"] if actions['repeat'] else []) + \
                     ([f"bỏ {actions['delete']} ý lệch nguồn"] if actions['delete'] else [])
    if (coverage or {}).get('accepted'):
        parts.append(f"bổ sung {len(coverage['additions'])} vế còn thiếu từ câu nguồn")
    if (critique or {}).get('accepted'):
        parts.append(f"loại {len(critique['dropped'])} ý không được bảo vệ thuyết phục")
    return 'Agentic ' + ', '.join(parts) if parts else None


def stage_label(stage: str) -> str:
    return STAGE_LABELS.get(stage, stage)


def engine_label(model: dict[str, Any] | None) -> str:
    """Name of the engine that decodes the generator. It decides the answer time: Transformers, used when vLLM cannot
    start (serving.load_generator), decodes several times slower, so the page says which one answered."""
    return 'vLLM' if (model or {}).get('engine') == 'vllm' else 'Transformers'


def render_header(status: dict[str, Any]) -> str:
    generator = status['generator']
    if generator:
        model = f"{generator['repo'].split('/')[-1]} {generator['precision'].upper()}, {engine_label(generator)}"
        # GPU facts live in the runtime record, never in the model identity that keys resumable runs.
        runtime = status.get('runtime') or {}
        gpu = runtime.get('gpu', 'GPU') + (f", {runtime['gpu_total_gib']:.0f} GB" if runtime.get('gpu_total_gib') else '')
    else:
        model, gpu = 'Chưa nạp, chế độ chỉ tìm kiếm', 'Không sử dụng'
    contract = status['verifier_contract_passed']
    verifier = {True: 'Đạt kiểm tra đầu phiên',
                False: 'Không đạt, câu trả lời bị chặn', None: 'Chưa nạp'}[contract]
    corpus = f"{number_text(status['chunks'])} đoạn từ {status['documents']} nguồn"
    facts = [model] + ([gpu] if generator else []) + [f'Kiểm chứng: {verifier}', corpus]
    if generator and status.get('translation_contract_passed') is not None:
        facts.append('Nguồn Anh: đối chiếu qua bản dịch' if status['translation_contract_passed']
                     else 'Nguồn Anh: chỉ trích nguyên văn, bản dịch chưa đạt kiểm tra')
    if generator and status.get('judge_contract_passed') is not None:
        facts.append('Qwen đọc lại ý chưa khớp và ý lệch nguồn, cần trích nguyên văn' if status['judge_contract_passed']
                     else 'Bộ chấm Qwen chưa đạt kiểm tra, chỉ dùng luật')
    tone = {True: 'ok', False: 'bad', None: 'off'}[contract]
    promise = ('Câu trả lời của mô hình được hiển thị đầy đủ; từng ý được đối chiếu với câu trích nguyên văn của nguồn.'
               if status.get('display_policy') == 'annotate' else 'Mỗi ý kèm câu trích nguyên văn đã dùng để kiểm chứng.')
    return ('<header class="dx-header"><div class="dx-brand"><span class="dx-logo"></span>DACNTT</div>'
            f'<h1 class="dx-title">Hỏi đáp {esc(DOMAIN)}</h1>'
            f'<p class="dx-subtitle">Trả lời từ các hướng dẫn của Bộ Y tế và tài liệu của NIDDK, NHLBI. {promise}</p>'
            f'<div class="dx-status"><span class="dx-dot dx-dot--{tone}"></span>'
            + '<i></i>'.join(f'<span>{esc(f)}</span>' for f in facts) + '</div></header>')


def render_empty(policy: str = 'strict') -> str:
    note = ('Ý nào chưa khớp với nguồn sẽ được đánh dấu ở phần kiểm chứng.' if policy == 'annotate'
            else 'Ý nào không khớp với nguồn sẽ không được hiển thị.')
    return f'<div class="dx-empty"><p>Câu trả lời sẽ hiện ở đây.</p><span>{note}</span></div>'


LIVE_TITLES = {'answer': 'Bản nháp', 'answer_repair': 'Bản nháp viết lại', 'answer_revision': 'Bản nháp mới'}
CARET = '<span class="dx-caret"></span>'


def _with_caret(fragment: str) -> str:
    """The caret at the end of the last paragraph or list item, where the next words will appear."""
    ends = [m.start() for m in re.finditer(r'</(?:p|li)>', fragment)]
    return fragment[:ends[-1]] + CARET + fragment[ends[-1]:] if ends else fragment + CARET


def render_live(live: dict[str, Any], reasoning: str | None) -> str:
    """A draft while it is written: the reasoning as it grows (kept scrolled to its end), then folded once the model
    starts the answer, and the answer itself with a caret. Nothing here is checked yet."""
    text = live.get('text') or ''
    if not text.strip():
        return ''
    thinking = (reasoning or 'off') != 'off'
    thought, closed, draft = text.partition('</think>') if thinking else ('', '', text)
    thought = thought.replace('<think>', '').strip()
    parts = []
    if thought and not closed:
        parts.append('<div class="dx-live__think"><div class="dx-live__head dx-live__head--busy">Đang suy nghĩ</div>'
                     f'<div class="dx-live__scroll"><div class="dx-thought">{thought_html(thought)}</div></div></div>')
    elif thought:
        took = f" trong {seconds_text(live['thought'])}" if live.get('thought') is not None else ''
        parts.append(f'<details class="dx-live__think"><summary class="dx-live__head">Đã suy nghĩ{took}</summary>'
                     f'<div class="dx-thought">{thought_html(thought)}</div></details>')
    if draft.strip():
        title = LIVE_TITLES.get(live.get('stage'), 'Bản nháp')
        parts.append(f'<div class="dx-live__draft"><div class="dx-section-title">{title}<span>chưa kiểm chứng</span></div>'
                     f'<div class="dx-thought dx-thought--draft">{_with_caret(thought_html(draft))}</div></div>')
    return '<div class="dx-live">' + ''.join(parts) + '</div>'


DEBATE_REASONS = {
    'dien_dat_lai': 'diễn đạt lại câu nguồn', 'suy_ra_truc_tiep': 'suy ra trực tiếp từ câu nguồn',
    'khong_co_trong_nguon': 'tài liệu không nêu', 'trai_nguon': 'tài liệu nêu điều ngược lại',
    'them_loi_khuyen': 'thêm lời khuyên hay điều kiện tài liệu không viết', 'lap_luan_yeu': 'lập luận chưa chặt',
    'khong_dong_gop': 'không đóng góp thêm cho câu trả lời', 'khong_bao_ve': 'không có căn cứ để bảo vệ',
    'phan_bien_khong_chap_nhan': 'người phản biện không chấp nhận',
    'kiem_tra_ma': 'không qua kiểm tra của mã', 'khong_duoc_tranh_luan': 'vượt số ý được đưa ra tranh luận'}
GATE_NOTES = {'claim_not_verified': 'Chưa tìm được đoạn nguồn xác nhận ý này',
              'claim_contradicted': 'Một đoạn nguồn nêu khác ý này',
              'premise_exceeds_nli_window': 'Đoạn nguồn quá dài để mô hình đối chiếu đọc trọn'}
CODE_CHECKS = {'quote_not_verbatim': 'câu trích không khớp nguyên văn câu nguồn',
               'number_not_in_quote': 'ý có con số không nằm trong câu trích hay câu hỏi',
               'source_not_offered': 'mã câu nguồn không thuộc các câu nguồn đã đưa ra'}


def _turn(who: str, body: str, tone: str = '', extra: str = '') -> str:
    return (f'<div class="dx-turn{" dx-turn--" + tone if tone else ""}"><span class="dx-turn__who">{esc(who)}</span>'
            f'<p>{esc(body)}</p>{extra}</div>')


def render_debate(critique: dict[str, Any] | None) -> str:
    """The debate on each claim the gate left unconfirmed or in conflict, in turn: the writer's claim, the verifier's
    label, the advocate's defence with its source quote, the critic's verdict, the code's checks and the outcome."""
    exchange = (critique or {}).get('exchange') or []
    if not exchange:
        return ''
    items = []
    for entry in exchange:
        tone, label = STATUS_LABELS.get(entry.get('status'), STATUS_LABELS['unchecked'])
        found = GATE_NOTES.get(entry.get('gate_reason') or '', '')
        judge = JUDGE_LABELS.get(entry.get('judge_label') or '')
        verifier = f'{label}.' + (f' {found}.' if found else '') + (f' Qwen đọc lại: {judge}.' if judge else '')
        defence = entry.get('defence') or {}
        if defence.get('defend'):
            quote = (f'<blockquote class="dx-turn__quote">[{esc(str(defence.get("source_citation") or ""))}] '
                     f'"{esc(_short(defence.get("quote") or "", 320))}"</blockquote>')
            advocate = _turn('Người bảo vệ', f"Đóng góp: {defence.get('contribution') or 'không nêu'}. "
                                             f"Lập luận: {defence.get('argument') or 'không nêu'}", extra=quote)
        else:
            advocate = _turn('Người bảo vệ', 'Không bảo vệ ý này.' + (f" {defence['argument']}"
                                                                     if defence.get('argument') else ''))
        verdict = entry.get('verdict') or {}
        if verdict:
            decided = 'Chấp nhận' if verdict.get('decision') == 'keep' else 'Không chấp nhận'
            why = DEBATE_REASONS.get(verdict.get('reason') or '', verdict.get('reason') or 'không nêu lý do')
            critic = _turn('Người phản biện', f'{decided}: {why}.' + (f" {verdict['rebuttal']}"
                                                                      if verdict.get('rebuttal') else ''))
        else:
            critic = _turn('Người phản biện', 'Không có ý kiến, nên ý không đủ căn cứ để giữ.')
        checks = entry.get('code_checks') or []
        code = _turn('Kiểm tra của mã', '; '.join(CODE_CHECKS.get(c, c) for c in checks).capitalize() + '.', 'bad') \
            if checks else ''
        kept = entry.get('kept')
        outcome = ('Giữ trong câu trả lời, kèm nhãn và lời bảo vệ để người đọc đối chiếu.' if kept else
                   'Loại khỏi câu trả lời chính thức: '
                   + DEBATE_REASONS.get(entry.get('reason') or '', entry.get('reason') or '') + '.')
        items.append(f'<li class="dx-debate__item dx-debate__item--{"keep" if kept else "drop"}">'
                     + _turn('Người viết', entry.get('text') or '')
                     + _turn('Bộ kiểm chứng', verifier, tone) + advocate + critic + code
                     + f'<div class="dx-debate__verdict">Kết luận: {esc(outcome)}</div></li>')
    dropped = sum(not e.get('kept') for e in exchange)
    return (f'<details class="dx-debate"{" open" if dropped else ""}><summary>Tranh luận về các ý chưa khớp nguồn'
            f'<span>{len(exchange)} ý, giữ {len(exchange) - dropped}, loại {dropped}</span></summary>'
            f'<ol class="dx-debate__items">{"".join(items)}</ol></details>')


def render_dropped(critique: dict[str, Any] | None) -> str:
    """The claims left out of the official answer after the debate, struck through, each with its reason."""
    if not (critique or {}).get('accepted') or not critique.get('dropped'):
        return ''
    rows = ''.join(f'<li><span class="dx-dropped__claim">{esc(d["claim"])}</span><span class="dx-dropped__why">'
                   f'{esc(DEBATE_REASONS.get(d.get("reason") or "", d.get("reason") or ""))}</span></li>'
                   for d in critique['dropped'])
    return (f'<details class="dx-dropped"><summary>Ý agent đã loại sau khi tranh luận<span>{len(critique["dropped"])} ý'
            f'</span></summary><ul>{rows}</ul></details>')


PLAN_STATES = {'pending': 'Chờ tìm tài liệu', 'searched': 'Đã tìm tài liệu', 'answered': 'Đã trả lời, nguồn xác nhận',
               'flagged': 'Đã trả lời, có ý cần xem lại', 'missing': 'Chưa có bằng chứng'}


def plan_progress(trace: Sequence[dict[str, Any] | None]) -> tuple[list[str], list[str]] | None:
    """The agent's plan and where each part stands, from the trace so far: a part is searched once its own search
    ran, and takes the gate's verdict when the final draft is judged (session.plan_states)."""
    parts, states = None, []
    for step in trace:
        step = step or {}
        if step.get('stage') == 'plan' and step.get('parts'):
            parts = list(step['parts'])
            states = ['pending'] * len(parts)
        elif parts and step.get('stage') == 'plan_search' and 0 <= step.get('part', -1) < len(parts):
            states[step['part']] = 'searched'
        elif parts and step.get('stage') == 'plan_done' and len(step.get('states') or []) == len(parts):
            states = list(step['states'])
    return (parts, states) if parts and len(parts) > 1 else None


def render_plan(plan: tuple[Sequence[str], Sequence[str]] | None) -> str:
    """The plan as a checklist: an answered part is struck through in green, a part with claims to review is amber,
    a part without evidence grey."""
    if not plan:
        return ''
    parts, states = plan
    done = sum(state == 'answered' for state in states)
    rows = ''.join(f'<li class="dx-plan__part dx-plan__part--{state}"><span class="dx-plan__mark"></span>'
                   f'<span class="dx-plan__text">{esc(part)}</span>'
                   f'<span class="dx-plan__state">{esc(PLAN_STATES.get(state, state))}</span></li>'
                   for part, state in zip(parts, states))
    return (f'<section class="dx-plan"><div class="dx-section-title">Kế hoạch trả lời'
            f'<span>{done}/{len(parts)} vế đã trả lời</span></div><ol class="dx-plan__parts">{rows}</ol></section>')


def live_steps(events: dict[int, dict[str, Any]], steps: dict[int, Any]) -> list[dict[str, Any]]:
    """The steps the agent has finished so far, from the events seen while it works (ResearchSession on_event)."""
    shown = [events[n] for n in sorted(events) if events[n]['kind'] != 'model_call' or events[n].get('stage')]
    trace = [steps.get(i) or {} for i in range(max(steps, default=-1) + 1)]
    return process_steps({'agent_trace': shown, 'trace': trace, 'documents': []})


def render_progress(
    states: dict[str, dict[str, Any]],
    stages: Sequence[str],
    elapsed: float,
    question: str = '',
    live: dict[str, Any] | None = None,
    reasoning: str | None = None,
    done: Sequence[dict[str, Any]] = (),
    plan: tuple[Sequence[str], Sequence[str]] | None = None,
) -> str:
    rows, current = [], None
    for stage in stages:
        state = states.get(stage, {}).get('state', 'pending')
        if state == 'running':
            current = stage
        rows.append(f'<li class="dx-step dx-step--{state}" title="{esc(stage_label(stage), quote=True)}">'
                    f'<span class="dx-step__label">{stage_label(stage)}</span></li>')
    asked = f'<div class="dx-asked">{esc(question)}</div>' if question else ''
    now = stage_label(current) if current else 'Đang chuẩn bị'
    return (f'<div class="dx-progress">{asked}<div class="dx-progress__head"><span class="dx-progress__now">{now}</span>'
            f'<span class="dx-progress__clock">{seconds_text(elapsed)}</span></div>'
            f'<div class="dx-progress__bar"><span></span></div><ol class="dx-progress__steps">{"".join(rows)}</ol>'
            f'{render_plan(plan)}{_live_timeline(done)}{render_live(live or {}, reasoning)}</div>')


def _live_timeline(steps: Sequence[dict[str, Any]]) -> str:
    """The finished steps in the timeline of the agent's work, their long texts folded."""
    if not steps:
        return ''
    items = ''.join(_step_html(i + 1, s, False) for i, s in enumerate(steps))
    return (f'<div class="dx-live__steps"><div class="dx-section-title">Các bước agent đã làm<span>{len(steps)} bước</span>'
            f'</div><ol class="dx-timeline">{items}</ol></div>')


def render_error(message: str) -> str:
    return (f'<div class="dx-result"><div class="dx-verdict dx-verdict--bad"><div class="dx-verdict__mark"></div><div>'
            f'<div class="dx-verdict__title">{STATES["error"][1]}</div><div class="dx-verdict__text">{esc(message)}</div>'
            '</div></div></div>')


def _check_text(code: str, result: dict[str, Any]) -> str:
    """A whole-draft check in words. Numbers missing from every source that all come from the question are named so."""
    if code == 'number_not_in_evidence':
        absent = set(((result.get('verification') or {}).get('check') or {}).get('numbers_not_in_evidence') or [])
        if absent and absent <= numbers(result.get('question') or ''):
            return 'có con số lấy từ câu hỏi, không có trong nguồn'
    return CHECKS.get(code, code)


def _flagged_verdict(display: dict[str, Any], result: dict[str, Any] | None = None) -> tuple[str, str, str, str]:
    """Tone, title, summary and whole-draft notes of an answer shown with labelled claims."""
    tone, title, text = STATES['flagged_answer']
    total, supported = display.get('claims_total', 0), display.get('claims_supported', 0)
    unchecked = display.get('claims_unchecked', 0)
    parts = [f'{count} ý {label}' for count, label in ((display.get('claims_unconfirmed', 0), 'chưa được nguồn xác nhận'),
                                                       (display.get('claims_conflict', 0), 'lệch so với nguồn'),
                                                       (unchecked, 'chưa được kiểm chứng')) if count]
    if total and unchecked == total:
        tone, title = 'neutral', 'Chưa kiểm chứng được câu trả lời'
        parts = [REASONS.get(display['reason'], 'Bộ kiểm chứng chưa đối chiếu được câu trả lời này.').rstrip('.')]
    elif total and not supported:
        tone, title = 'bad', 'Chưa có ý nào khớp với nguồn'
    elif supported == total:
        title = 'Các ý khớp nguồn, có lưu ý về câu trả lời'
    summary = (', '.join(parts) + '. ' if parts else '') + text
    notes = ''.join(f'<li>Lưu ý: {esc(_check_text(c, result or {}))}.</li>' for c in display.get('checks') or [])
    return tone, title, summary, f'<ul class="dx-reasons">{notes}</ul>' if notes else ''


def _verdict(result: dict[str, Any], display: dict[str, Any]) -> str:
    tone, title, text = STATES[display['state']]
    detail = ''
    if display['state'] in {'scope_route', 'no_evidence'}:
        text = display.get('message', text)
    if display['state'] == 'fallback':
        reason = REASONS.get(display['reason'], display['reason'])
        verification = result.get('verification') or {}
        checks = (verification.get('check') or {}).get('reasons') or []
        items = ''.join(f'<li>{esc(CHECKS.get(c, c))}</li>' for c in checks)
        counts = verification.get('failure_counts') or {}
        items += ''.join(f'<li>{count} ý: {esc(REASONS.get(code, code))}</li>' for code, count in counts.items())
        if display['reason'] == 'claim_inconsistent_with_source':
            blocks = sorted({f for c in verification.get('claims') or [] for f in c.get('blocked_by') or []})
            items += ''.join(f'<li>{esc(BLOCKS.get(f, f))}</li>' for f in blocks)
        claims = (f'<li>{display["claims_supported"]}/{display["claims_total"]} ý được nguồn xác nhận</li>'
                  if display.get('claims_total') else '')
        detail = f'<ul class="dx-reasons"><li>{esc(reason)}</li>{items}{claims}</ul>'
    if display['state'] == 'flagged_answer':
        tone, title, text, detail = _flagged_verdict(display, result)
    badge = ''
    if display['state'] in {'verified_answer', 'flagged_answer'} and display.get('claims_total'):
        badge = f'<span class="dx-verdict__badge">{display["claims_supported"]}/{display["claims_total"]} ý khớp nguồn</span>'
    return (f'<div class="dx-verdict dx-verdict--{tone}"><div class="dx-verdict__mark"></div><div class="dx-verdict__body">'
            f'<div class="dx-verdict__title">{esc(title)}{badge}</div><div class="dx-verdict__text">{esc(text)}</div>'
            f'{detail}</div></div>')


def _pages(doc: dict[str, Any]) -> str:
    pages = doc.get('pages') or []
    return ('Trang ' + ', '.join(map(str, pages[:3])) + (' ...' if len(pages) > 3 else '')) if pages else ''


def _evidence(item: dict[str, Any], by_id: dict[Any, dict[str, Any]], prefix: str, relation: str | None = None) -> str:
    """One exact source span. `relation` names how it stands to a claim that did not pass (annotate policy)."""
    doc = by_id.get(item['citation_id'])
    if doc is None:
        return ''
    facts = [f for f in (_pages(doc), doc.get('language', '').upper()) if f]
    label = RELATION_LABELS.get(relation)
    lead = f'<span class="dx-ev__rel">{esc(label)}</span>' if label else ''
    return (f'<figure class="dx-ev{" dx-ev--" + relation if label else ""}"><blockquote>{esc(item["text"])}</blockquote>'
            f'<figcaption>{lead}'
            f'<a class="dx-ev__src" href="#{prefix}-src-{doc["citation_id"]}"><span class="dx-ev__num">{doc["citation_id"]}</span>'
            f'{esc(doc["source_label"])}</a>' + ''.join(f'<span class="dx-pill">{esc(f)}</span>' for f in facts)
            + '</figcaption></figure>')


def _decimal(number: str) -> str:
    return number.replace('.', ',')


def _claim_note(sentence: dict[str, Any]) -> str:
    """Why one claim did not pass, in a sentence or two."""
    notes = [CLAIM_REASONS.get(sentence.get('reason'), CLAIM_REASONS['claim_not_verified'])]
    differences = [BLOCKS[f] for f in sentence.get('differences') or [] if f in BLOCKS]
    if differences:
        notes.append('So với đoạn nguồn bên dưới, ý này ' + '; '.join(differences) + '.')
    absent = sentence.get('absent_numbers') or []
    asked = set(sentence.get('asked_numbers') or [])
    unseen = [_decimal(n) for n in absent if n not in asked]
    if unseen:
        notes.append('Con số không có trong đoạn nguồn nào: ' + ', '.join(unseen) + '.')
    if asked:
        notes.append('Con số lấy từ câu hỏi, không có trong nguồn: ' + ', '.join(_decimal(n) for n in absent if n in asked) + '.')
    return ' '.join(notes)


def _review(display: dict[str, Any], by_id: dict[Any, dict[str, Any]], prefix: str, cite: Callable[[Any], str]) -> str:
    """Annotate policy: the model's whole answer, then every claim with its label, reason and source text."""
    lines, checks, number, previous = [], [], 0, None
    markers = list_markers(display['blocks'])
    for block, marker in zip(display['blocks'], markers):
        level = min(block.get('level', 0), 2)
        parts = []
        for sentence in block['sentences']:
            status = sentence.get('status')
            if status is None:
                parts.append(f'<strong>{esc(sentence["text"])}</strong>')
                continue
            number += 1
            tone, label = STATUS_LABELS[status]
            parts.append(f'{esc(sentence["text"])}<a class="dx-ref dx-ref--{tone}" href="#{prefix}-check-{number}" '
                         f'title="{esc(label, quote=True)}">{number}</a>')
            evidence = sentence.get('evidence') or []
            relation = sentence.get('relation') if status != 'supported' else None
            # A sentence split from its neighbour at a semicolon rests on the same source text; quote it once. An
            # item may name its own relation (the claim judge's quote beside a disputed conflict).
            key = [(e.get('relation', relation), e['citation_id'], e['text']) for e in evidence[:3]]
            proof = '' if key and key == previous else ''.join(_evidence(e, by_id, prefix, e.get('relation', relation))
                                                               for e in evidence[:3])
            previous = key
            note = '' if status == 'supported' else f'<span class="dx-check__why">{esc(_claim_note(sentence))}</span>'
            cites = ''.join(cite(c) for c in sentence['citations'])
            checks.append(f'<li class="dx-claim dx-check dx-check--{tone}" id="{prefix}-check-{number}">'
                          f'<span class="dx-claim__num">{number}</span><div class="dx-claim__body">'
                          f'<p class="dx-claim__text">{esc(sentence["text"])}<span class="dx-cites">{cites}</span></p>'
                          f'<div class="dx-check__state"><span class="dx-tag dx-tag--{tone}">{label}</span>{note}</div>'
                          f'{proof}</div></li>')
        if block.get('ordered'):
            lines.append(f'<p class="dx-line dx-level-{level} dx-line--ordered"><span class="dx-line__num">'
                         f'{esc(marker.strip())}</span>' + ' '.join(parts) + '</p>')
        else:
            lines.append(f'<p class="dx-line dx-level-{level}{" dx-line--bullet" if block.get("bullet") else ""}">'
                         + ' '.join(parts) + '</p>')
    legend = ''.join(f'<span class="dx-tag dx-tag--{tone}">{label}</span>' for status, (tone, label) in STATUS_LABELS.items()
                     if status != 'unchecked' or display.get('claims_unchecked'))
    return ('<section class="dx-answer"><div class="dx-section-title">Câu trả lời của mô hình</div>'
            f'<div class="dx-prose">{"".join(lines)}</div></section>'
            '<section class="dx-answer dx-answer--checks"><div class="dx-section-title">Kiểm chứng từng ý'
            f'<span>{display.get("claims_supported", 0)}/{number} ý khớp nguồn</span></div>'
            f'<div class="dx-legend">{legend}</div><ol class="dx-claims">{"".join(checks)}</ol></section>')


def _claims(display: dict[str, Any], by_id: dict[Any, dict[str, Any]], prefix: str, cite: Callable[[Any], str]) -> str:
    """Verified answer as numbered claims, each followed by the source sentences that verified it."""
    items, number, previous = [], 0, None
    for block in display['blocks']:
        level = min(block.get('level', 0), 2)
        for sentence in block['sentences']:
            evidence = sentence.get('evidence') or []
            if not sentence['citations'] and not evidence:
                items.append(f'<li class="dx-claim dx-claim--lead dx-level-{level}">{esc(sentence["text"])}</li>')
                continue
            number += 1
            cites = ''.join(cite(c) for c in sentence['citations'])
            # A sentence split from its neighbour at a semicolon rests on the same source text; quote it once.
            key = [(e['citation_id'], e['text']) for e in evidence[:3]]
            proof = '' if key and key == previous else ''.join(_evidence(e, by_id, prefix) for e in evidence[:3])
            previous = key
            items.append(f'<li class="dx-claim dx-level-{level}"><span class="dx-claim__num">{number}</span>'
                         f'<div class="dx-claim__body"><p class="dx-claim__text">{esc(sentence["text"])}'
                         f'<span class="dx-cites">{cites}</span></p>{proof}</div></li>')
    return f'<ol class="dx-claims">{"".join(items)}</ol>'


REASONING_NOTE = ('Các bước agent đã làm, theo đúng thứ tự. Phần suy luận và các bản nháp trung gian không được đối '
                  'chiếu với nguồn; chỉ các ý của câu trả lời ở trên được kiểm chứng.')
# Titles of the steps of the agent's work (result['agent_trace']): model calls by stage, then pipeline steps.
CALL_TITLES = {
    'policy': 'Kiểm tra phạm vi câu hỏi', 'plan': 'Tách câu hỏi thành các vế cần trả lời',
    'answer': 'Suy luận và viết bản nháp',
    'answer_repair': 'Viết lại bản nháp bị cắt ngắn', 'answer_revision': 'Viết bản nháp mới từ tài liệu tìm thêm',
    'rewrite': 'Viết lại câu truy vấn', 'script_repair': 'Sửa chữ không thuộc tiếng Việt',
    'translate': 'Dịch các ý sang tiếng Anh và dịch ngược để đối chiếu nguồn tiếng Anh',
    'claim_judge': 'Qwen đọc lại các ý chưa khớp nguồn',
    'claim_judge_segments': 'Qwen tìm nhiều câu của một đoạn nguồn cùng nêu ý còn chưa khớp',
    'revise': 'Đề xuất sửa các ý chưa khớp nguồn',
    'cover_check': 'Tìm vế câu hỏi chưa được trả lời', 'cover_add': 'Chọn câu nguồn cho vế còn thiếu',
    'advocate': 'Người bảo vệ nêu căn cứ cho các ý chưa khớp nguồn',
    'critique': 'Người phản biện xét từng lời bảo vệ',
}
DRAFT_CALLS = ('answer', 'answer_repair', 'answer_revision')
CALL_GROUPS = {'translate_en': 'translate', 'translate_vi': 'translate', 'translate_check': 'translate'}
SEARCH_TITLES = {'retrieve': 'Tìm tài liệu liên quan', 'plan_search': 'Tìm tài liệu cho một vế của câu hỏi',
                 'rewrite': 'Tìm kiếm với câu truy vấn mới',
                 'claim_search': 'Tìm thêm câu nguồn cho ý chưa khớp', 'cover_search': 'Tìm câu nguồn cho vế còn thiếu'}
DECISION_TITLES = {'revise': 'Quyết định sau bước sửa', 'cover': 'Quyết định sau bước bổ sung',
                   'critique': 'Quyết định sau tranh luận',
                   'repair': 'Quyết định sau khi viết lại'}
DECISIONS = {
    'nothing_to_revise': 'Mọi ý đã khớp nguồn, không cần sửa.',
    'nothing_to_critique': 'Mọi ý đã khớp nguồn, không cần tranh luận.',
    'all_kept': 'Giữ các ý chưa khớp nguồn vì lời bảo vệ có căn cứ và được người phản biện chấp nhận.',
    'dropped': 'Loại khỏi câu trả lời chính thức mọi ý không được bảo vệ thuyết phục.',
    'no_edits': 'Mô hình giữ nguyên các ý, bản nháp không đổi.',
    'improved': 'Nhận bản sửa vì có thêm ý khớp nguồn.',
    'repeats_dropped': 'Bỏ các ý lặp lại ý khác.',
    'all_claims_supported': 'Bản nháp mới có mọi ý khớp nguồn.',
    'no_gain': 'Bản mới không tốt hơn, giữ bản trước.',
    'fewer_supported': 'Bản mới có ít ý khớp nguồn hơn, giữ bản trước.',
    'more_conflicts': 'Bản mới có thêm ý lệch nguồn, giữ bản trước.',
    'more_unconfirmed': 'Bản mới có thêm ý chưa xác nhận, giữ bản trước.',
    'new_draft_check': 'Bản mới không đạt kiểm tra tự động, giữ bản trước.',
    'no_claim_has_a_source': 'Không ý nào có câu nguồn, câu trả lời chuyển thành từ chối.',
    'no_new_documents': 'Tìm thêm không ra tài liệu mới, giữ câu trả lời từ chối.',
    'no_supported_claim': 'Bản nháp mới không có ý nào khớp nguồn, giữ câu trả lời từ chối.',
    'not_all_claims_supported': 'Bản nháp mới còn ý chưa khớp nguồn, giữ câu trả lời từ chối.',
    'supported_claims_kept': 'Bỏ các ý chưa khớp nguồn của bản nháp mới, giữ các ý khớp nguồn.',
    'conflict': 'Bản nháp mới có ý lệch nguồn, giữ câu trả lời từ chối.',
    'no_missing_parts': 'Câu trả lời đã bao phủ mọi vế của câu hỏi.',
    'added': 'Bổ sung câu nguồn cho vế còn thiếu.',
    'verifier_unavailable': 'Bỏ qua vì bộ kiểm chứng không sẵn sàng.',
    'incomplete_draft': 'Bỏ qua vì bản nháp chưa sinh xong.',
    'no_answer': 'Bỏ qua vì bản nháp không có ý nào.',
}
JUDGE_LABELS = {'supported': 'nguồn xác nhận', 'not_supported': 'nguồn không xác nhận', 'contradicted': 'nguồn nói khác'}
QUOTE_FAILURES = {'quote_not_in_source': 'câu trích không có nguyên văn trong nguồn'}
EDIT_LABELS = {'keep': 'Giữ', 'quote': 'Thay bằng câu nguồn', 'delete': 'Bỏ'}
LIST_LINE = re.compile(r'^\s*(?:[-*•]|(\d+)[.)])\s+')
QUOTED = re.compile(r'&quot;(.+?)&quot;|“(.+?)”')


def _json_output(text: str | None) -> Any:
    """A model's JSON output, or None when it is not JSON."""
    value = (text or '').strip()
    if value.startswith('```'):
        value = re.sub(r'^```(?:json)?\s*|\s*```$', '', value)
    try:
        return json.loads(value)
    except ValueError:
        return None


def _call_items(stage: str, output: str | None) -> tuple[str, list[str]]:
    """Summary and items of one JSON call, read from what the model wrote."""
    data = _json_output(output)
    if not isinstance(data, dict):
        return '', []
    if stage == 'policy':
        route = data.get('route')
        return ('Câu hỏi nằm trong phạm vi hỗ trợ.' if route == 'none' else f'Nhãn phạm vi: {route}.'), []
    if stage == 'translate_en':
        return '', [f'EN: {t}' for t in data.get('translations') or [] if isinstance(t, str)]
    if stage == 'translate_vi':
        return '', [f'Dịch ngược: {t}' for t in data.get('translations') or [] if isinstance(t, str)]
    if stage == 'translate_check':
        verdicts = [v for v in data.get('verdicts') or [] if isinstance(v, str)]
        same = sum(v == 'same' for v in verdicts)
        return f'Bản dịch ngược giữ nghĩa: {same}/{len(verdicts)} ý.', []
    if stage in ('claim_judge', 'claim_judge_segments'):
        items = []
        for v in data.get('verdicts') or []:
            if isinstance(v, dict):
                quote = f' Câu trích: "{_short(v["quote"], 220)}"' if v.get('quote') else ''
                items.append(f"Ý {v.get('id')}: {JUDGE_LABELS.get(v.get('label'), v.get('label'))}.{quote}")
        return '', items
    if stage == 'revise':
        return '', [f"{EDIT_LABELS.get(e.get('action'), e.get('action'))} ý {e.get('claim')}"
                    + (f": {e['text']}" if e.get('text') else '') for e in data.get('edits') or [] if isinstance(e, dict)]
    if stage == 'advocate':
        return '', [f"Ý {d.get('claim')}: " + (f"bảo vệ bằng {d.get('source')}. {d.get('argument') or ''}".strip()
                                               if d.get('defend') is True else f"không bảo vệ. {d.get('argument') or ''}".strip())
                    for d in data.get('defenses') or [] if isinstance(d, dict)]
    if stage == 'critique':
        return '', [f"Ý {v.get('claim')}: {'chấp nhận' if v.get('decision') == 'keep' else 'loại'}"
                    f" ({DEBATE_REASONS.get(v.get('reason'), v.get('reason') or 'không nêu lý do')}). "
                    f"{v.get('rebuttal') or ''}".strip()
                    for v in data.get('verdicts') or [] if isinstance(v, dict)]
    if stage == 'plan':
        parts = [p for p in data.get('parts') or [] if isinstance(p, str)]
        return ('Câu hỏi chỉ hỏi một điều.' if len(parts) == 1 else f'{len(parts)} vế, trả lời theo thứ tự này.'), parts
    if stage == 'cover_check':
        missing = [p for p in data.get('missing') or [] if isinstance(p, str)]
        return ('' if missing else 'Không còn vế nào chưa được trả lời.'), missing
    if stage == 'cover_add':
        return '', [f"Vế {a.get('part')}: {a.get('text')}" for a in data.get('additions') or [] if isinstance(a, dict)]
    if stage == 'rewrite':
        return '', [f'{k.upper()}: {v}' for k, v in data.items() if isinstance(v, str)]
    if stage == 'script_repair':
        return '', [line for line in data.get('lines') or [] if isinstance(line, str)]
    return '', []


def _short(text: str, limit: int) -> str:
    text = ' '.join(str(text).split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + '…'


def _call_step(event: dict[str, Any]) -> dict[str, Any]:
    stage = event.get('stage') or 'model'
    group = CALL_GROUPS.get(stage)
    meta = [seconds_text(event['seconds'])] if event.get('seconds') is not None else []
    if event.get('reasoning_tokens'):
        meta.append(f"{number_text(event['reasoning_tokens'])} token suy luận")
    step = {'kind': 'model', 'title': CALL_TITLES.get(group or stage, f'Gọi mô hình ({stage})'), 'group': group,
            'meta': meta, 'calls': [event], 'items': [], 'summary': ''}
    if event.get('error'):
        step['summary'] = f"Lần gọi mô hình lỗi: {event['error']}"
    elif stage in DRAFT_CALLS:
        step.update(reasoning=(event.get('reasoning_text') or '').strip(), text=event.get('output') or '',
                    text_label='Bản nháp của mô hình')
        if not event.get('complete'):
            step['summary'] = 'Bản nháp chưa sinh xong vì hết giới hạn token.'
    else:
        step['summary'], step['items'] = _call_items(stage, event.get('output'))
        if not step['summary'] and not step['items']:
            step.update(text=event.get('output') or '', text_label='Kết quả mô hình trả về')
    return step


def _check_step(event: dict[str, Any], number: int) -> dict[str, Any]:
    claims = event.get('claims') or []
    counts = Counter(c.get('status') for c in claims)
    parts = [f"{counts['supported']}/{len(claims)} ý khớp nguồn"] + \
            [f'{counts[s]} ý {STATUS_LABELS[s][1].lower()}' for s in ('unconfirmed', 'conflict') if counts[s]]
    summary = ', '.join(parts) + '.' if claims else REASONS.get(event.get('reason'), 'Không có ý nào để kiểm chứng.')
    rows = []
    for claim in claims:
        status = claim.get('status') or 'unchecked'
        note = '' if status == 'supported' else CLAIM_REASONS.get(claim.get('reason'), CLAIM_REASONS['claim_not_verified'])
        judge = claim.get('judge') or {}
        if judge.get('label') and status != 'supported':
            failures = '; '.join(BLOCKS.get(f, QUOTE_FAILURES.get(f, f)) for f in judge.get('failures') or [])
            kept = 'câu trích được nhận' if judge.get('accepted') else 'câu trích không được nhận' + (
                f' vì {failures}' if failures else '')
            note += f" Qwen đọc là {JUDGE_LABELS.get(judge['label'], judge['label'])}, {kept}."
        if claim.get('path') == 'judge':
            note = 'Qwen trích được câu nguồn nêu ý này, mã kiểm tra câu trích khớp nguyên văn.'
        rows.append((status, claim.get('claim') or '', note.strip()))
    tone = 'ok' if claims and counts['supported'] == len(claims) else 'warn' if claims else 'neutral'
    return {'kind': 'check', 'tone': tone, 'title': 'Kiểm chứng từng ý của bản nháp' if number == 1
            else 'Kiểm chứng lại bản đã sửa', 'meta': [], 'summary': summary, 'items': [], 'claims': rows,
            'text': event.get('answer') or '', 'text_label': 'Bản được kiểm chứng'}


def _trace_step(step: dict[str, Any], titles: dict[str, str]) -> dict[str, Any] | None:
    stage = step.get('stage')
    if stage in SEARCH_TITLES and 'query' in step:
        hits = step.get('hits') or []
        listed = stage in ('retrieve', 'plan_search')
        items = [titles.get(h.get('chunk_id'), '') for h in hits] if listed else [step['query']]
        summary = (f"Vế {step['part'] + 1}: {step['query']}" if stage == 'plan_search'
                   else f"Truy vấn: {step['query']}" if stage == 'retrieve' else '')
        return {'kind': 'search', 'title': SEARCH_TITLES[stage], 'group': None if listed else stage,
                'meta': [f'{len(hits)} đoạn'], 'summary': summary, 'items': [i for i in items if i]}
    if stage in DECISION_TITLES and ('reason' in step or 'skipped' in step):
        code = step.get('reason') or step.get('skipped')
        return {'kind': 'decision', 'title': DECISION_TITLES[stage], 'meta': [], 'items': [],
                'summary': DECISIONS.get(code, f'Lý do: {code}.')}
    return None


def process_steps(result: dict[str, Any]) -> list[dict[str, Any]]:
    """The agent's work as steps in the order it happened, read from result['agent_trace']. A record without it (the
    benchmark keeps none) gives one step: the reasoning of the final draft."""
    trace = result.get('trace') or []
    titles = {d['chunk_id']: f"{d.get('source_label') or ''} / {d.get('title') or ''}".strip(' /')
              for d in result.get('documents') or []}
    steps, checks = [], 0
    for event in result.get('agent_trace') or []:
        if event['kind'] == 'model_call':
            step = _call_step(event)
        elif event['kind'] == 'verification':
            checks += 1
            step = _check_step(event, checks)
        else:
            index = event.get('trace_index')
            step = _trace_step(trace[index], titles) if isinstance(index, int) and index < len(trace) else None
        if step is None:
            continue
        previous = steps[-1] if steps else None
        if previous and step.get('group') and previous.get('group') == step['group']:
            # Calls of one kind in a row (the translation round trip, one search per claim) read as one step.
            previous['items'] += step['items']
            previous['calls'] = previous.get('calls', []) + step.get('calls', [])
            previous['summary'] = ' '.join(s for s in (previous['summary'], step['summary']) if s)
            continue
        steps.append(step)
    reasoning = (result.get('reasoning_text') or '').strip()
    if not steps and reasoning and (result.get('reasoning') or 'off') != 'off':
        steps.append({'kind': 'model', 'title': CALL_TITLES['answer'], 'meta': [], 'summary': '', 'items': [],
                      'reasoning': reasoning})
    return steps


def _inline(text: str) -> str:
    """Escaped text with **bold**, `code`, quoted source text and citation numbers marked."""
    value = esc(text)
    value = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', value)
    value = re.sub(r'`([^`]+)`', r'<code>\1</code>', value)
    value = QUOTED.sub(lambda m: f'<q>{m.group(1) or m.group(2)}</q>', value)
    return re.sub(r'\[(\d+(?:,\s*\d+)*)\]', r'<span class="dx-thought__ref">\1</span>', value)


def thought_html(text: str) -> str:
    """The model's reasoning as paragraphs and lists, in place of one block of raw text."""
    parts, paragraph, items, ordered = [], [], [], False

    def flush() -> None:
        nonlocal paragraph, items
        if paragraph:
            parts.append('<p>' + '<br>'.join(paragraph) + '</p>')
        if items:
            tag = 'ol' if ordered else 'ul'
            parts.append(f'<{tag}>' + ''.join(f'<li>{i}</li>' for i in items) + f'</{tag}>')
        paragraph, items = [], []

    for line in text.strip().split('\n'):
        marker = LIST_LINE.match(line)
        if not line.strip():
            flush()
        elif marker:
            if paragraph:
                flush()
            if not items:
                ordered = bool(marker.group(1))
            items.append(_inline(line[marker.end():]))
        else:
            if items:
                flush()
            paragraph.append(_inline(line.strip()))
    flush()
    return ''.join(parts)


def _step_html(number: int, step: dict[str, Any], open_reasoning: bool) -> str:
    kind = step['kind'] if step['kind'] != 'check' else 'check-' + step.get('tone', 'neutral')
    meta = ''.join(f'<span class="dx-pill">{esc(m)}</span>' for m in step.get('meta') or [])
    body = [f'<div class="dx-tl__head"><span class="dx-tl__title">{esc(step["title"])}</span>{meta}</div>']
    if step.get('summary'):
        body.append(f'<p class="dx-tl__summary">{esc(step["summary"])}</p>')
    if step.get('items'):
        body.append('<ul class="dx-tl__items">' + ''.join(f'<li>{esc(_short(i, 400))}</li>' for i in step['items'][:12])
                    + '</ul>')
    if step.get('claims'):
        body.append('<ul class="dx-tl__claims">' + ''.join(
            f'<li><span class="dx-tag dx-tag--{STATUS_LABELS.get(s, STATUS_LABELS["unchecked"])[0]}">'
            f'{STATUS_LABELS.get(s, STATUS_LABELS["unchecked"])[1]}</span><span>{esc(c)}'
            + (f'<small>{esc(n)}</small>' if n else '') + '</span></li>' for s, c, n in step['claims']) + '</ul>')
    if step.get('reasoning'):
        body.append(f'<details class="dx-tl__more"{" open" if open_reasoning else ""}><summary>Suy luận của mô hình'
                    f'</summary><div class="dx-thought">{thought_html(step["reasoning"])}</div></details>')
    if step.get('text'):
        body.append(f'<details class="dx-tl__more"><summary>{esc(step.get("text_label", "Kết quả"))}</summary>'
                    f'<div class="dx-tl__text">{esc(step["text"])}</div></details>')
    return (f'<li class="dx-tl dx-tl--{kind}"><span class="dx-tl__num">{number}</span>'
            f'<div class="dx-tl__body">{"".join(body)}</div></li>')


def _reasoning(result: dict[str, Any]) -> str:
    """The agent's work, folded: each step with what the model reasoned and wrote, and how each draft was judged."""
    steps = process_steps(result)
    if not steps:
        return ''
    calls = sum(len(s.get('calls') or []) for s in steps)
    tokens = sum((c.get('reasoning_tokens') or 0) for s in steps for c in s.get('calls') or [])
    pills = [f'{len(steps)} bước'] + ([f'{calls} lần gọi mô hình'] if calls else []) + \
            ([f'{number_text(tokens)} token suy luận'] if tokens else [])
    first = next((i for i, s in enumerate(steps) if s.get('reasoning')), None)
    items = ''.join(_step_html(i + 1, s, i == first) for i, s in enumerate(steps))
    return ('<details class="dx-process"><summary><span class="dx-process__title">Quá trình làm việc của agent</span>'
            + ''.join(f'<span class="dx-pill">{esc(p)}</span>' for p in pills) + '</summary>'
            f'<div class="dx-process__body"><p class="dx-caption">{esc(REASONING_NOTE)}</p>'
            f'<ol class="dx-timeline">{items}</ol></div></details>')


def _fenced(text: str) -> str:
    fence = '````' if '```' in text else '```'
    return f'{fence}text\n{text.strip()}\n{fence}'


def process_markdown(result: dict[str, Any]) -> str:
    """The record of one demo question as a document to read: the answer with its labels, every step of the agent's
    work in order, and the full input of every model call. Saved beside the question's JSON record."""
    display = result.get('display') or {}
    model = result.get('model') or {}
    lines = ['# Hồ sơ xử lý câu hỏi', '', f"**Câu hỏi:** {result.get('question', '')}", '',
             '| Mục | Giá trị |', '|---|---|',
             f"| Thời điểm (UTC) | {result.get('created_utc', '')} |",
             f"| Cách trả lời | {MODE_LABELS.get(result.get('mode'), result.get('mode'))}, tìm kiếm "
             f"{METHOD_LABELS.get(result.get('method'), result.get('method'))} |",
             f"| Mức suy luận | {REASONING_LABELS.get(result.get('reasoning'), result.get('reasoning'))} |",
             f"| Mô hình | {model.get('repo', 'chưa nạp')}, {engine_label(model)} |",
             f"| Thời gian | {seconds_text(result.get('seconds') or 0)}, {len(result.get('model_calls') or [])} lần gọi mô hình |",
             f"| Kết quả | {DISPLAY_LABELS.get(display.get('state'), display.get('state'))}"
             + (f", {display.get('claims_supported', 0)}/{display['claims_total']} ý khớp nguồn" if display.get('claims_total')
                else '') + ' |', '']
    if display.get('message'):
        lines += [display['message'], '']
    if result.get('raw_answer'):
        lines += ['## Câu trả lời cuối cùng', '', _fenced(result['raw_answer']), '']
    claims = [s for b in display.get('blocks') or [] for s in b['sentences'] if s.get('status')]
    if claims:
        lines += ['## Nhãn từng ý', '']
        for k, sentence in enumerate(claims, 1):
            label = STATUS_LABELS.get(sentence['status'], ('', sentence['status']))[1]
            cites = ', '.join(map(str, sentence.get('citations') or []))
            lines.append(f"{k}. **{label}**: {sentence['text']}" + (f' (nguồn {cites})' if cites else ''))
            if sentence['status'] != 'supported':
                lines.append(f'   - {_claim_note(sentence)}')
        lines.append('')
    steps = process_steps(result)
    if steps:
        lines += ['## Quá trình làm việc của agent', '', REASONING_NOTE, '']
        for k, step in enumerate(steps, 1):
            meta = f" ({', '.join(step['meta'])})" if step.get('meta') else ''
            lines += [f"### Bước {k}. {step['title']}{meta}", '']
            if step.get('summary'):
                lines += [step['summary'], '']
            lines += [f'- {item}' for item in step.get('items') or []] + ([''] if step.get('items') else [])
            for status, claim, note in step.get('claims') or []:
                label = STATUS_LABELS.get(status, ('', status))[1]
                lines.append(f'- **{label}**: {claim}' + (f' {note}' if note else ''))
            if step.get('claims'):
                lines.append('')
            if step.get('reasoning'):
                lines += ['**Suy luận của mô hình**', '', _fenced(step['reasoning']), '']
            if step.get('text'):
                lines += [f"**{step.get('text_label', 'Kết quả')}**", '', _fenced(step['text']), '']
    calls = [e for e in result.get('agent_trace') or [] if e['kind'] == 'model_call']
    if calls:
        lines += ['## Phụ lục: đầu vào đầy đủ của từng lần gọi mô hình', '']
        for k, call in enumerate(calls, 1):
            stage = call.get('stage') or 'model'
            lines += [f"### Lần gọi {k}: {CALL_TITLES.get(CALL_GROUPS.get(stage, stage), stage)} ({stage})", '']
            for message in call.get('messages') or []:
                lines += [f"**{message.get('role', '')}**", '', _fenced(str(message.get('content', ''))), '']
            lines += ['**Đầu ra**', '', _fenced(call.get('output') or call.get('error') or ''), '']
    return '\n'.join(lines).rstrip() + '\n'


def _meta(result: dict[str, Any]) -> str:
    """One quiet line: which pipeline answered, with which reasoning level, and how long it took."""
    facts = [MODE_LABELS.get(result['mode'], result['mode'])]
    model = result.get('model') or {}
    if model.get('repo') and result['display']['state'] not in {'scope_route', 'retrieval_only'}:
        facts.append(f"{model['repo'].split('/')[-1]}, {engine_label(model)}")
        if result.get('reasoning') in REASONING_LABELS:
            facts.append(f"suy luận {REASONING_LABELS[result['reasoning']].lower()}")
    revised = revision_text(result.get('revision'), result.get('coverage'), result.get('critique'))
    if revised:
        facts.append(revised)
    facts.append(seconds_text(result['seconds']))
    return '<div class="dx-meta">' + '<i></i>'.join(f'<span>{esc(f)}</span>' for f in facts) + '</div>'


def _source(doc: dict[str, Any], used: bool, withheld: set[Any], spans: dict[int, list[Any]], prefix: str) -> str:
    cid = doc['citation_id']
    pills = [f'<span class="dx-pill">{esc(doc["language"].upper())}</span>']
    if doc.get('pages'):
        pills.append(f'<span class="dx-pill">{esc(_pages(doc))}</span>')
    url = safe_url(doc.get('url'))
    link = (f'<a href="{esc(url, quote=True)}" target="_blank" rel="noopener noreferrer">Mở tài liệu gốc</a>'
            if url else '')
    body = (f'<p class="dx-caption">{esc(WITHHELD_BODY)}</p>' if cid in withheld
            else marked_text(doc['text'], spans.get(cid, [])))
    return (f'<details class="dx-source{" dx-source--used" if used else ""}" id="{prefix}-src-{cid}">'
            f'<summary><span class="dx-source__num">{cid}</span>'
            f'<span class="dx-source__head"><span class="dx-source__label">{esc(doc["source_label"])}</span>'
            f'<span class="dx-source__title">{esc(doc["title"])}</span></span>'
            f'<span class="dx-source__pills">{"".join(pills)}</span></summary>'
            f'<div class="dx-source__body">{body}</div>'
            f'<div class="dx-source__foot">{link}<span>Hiệu lực hiện hành của tài liệu chưa được xác minh</span></div>'
            '</details>')


def render_result(result: dict[str, Any], prefix: str | None = None) -> str:
    """HTML for one answer.

    Strict policy: generated text appears only in the verified state, claim by claim with its evidence. Annotate
    policy: the whole answer, then the check of every claim (_review).
    """
    prefix = prefix or 'q' + uuid.uuid4().hex[:8]
    display = result['display']
    state = display['state']
    docs = result.get('documents') or []
    by_id = {d['citation_id']: d for d in docs}
    spans = {int(k): v for k, v in (display.get('spans') or {}).items()}

    def cite(cid: Any) -> str:
        if cid not in by_id:
            return ''
        return (f'<a class="dx-cite" href="#{prefix}-src-{cid}" '
                f'title="{esc(by_id[cid]["source_label"], quote=True)}">{cid}</a>')

    parts = ['<div class="dx-result">']
    if result.get('question'):
        parts.append(f'<div class="dx-asked">{esc(result["question"])}</div>')
    parts.append(_verdict(result, display))
    plan = result.get('plan') or {}
    if len(plan.get('parts') or []) > 1:
        parts.append(render_plan((plan['parts'], plan.get('states') or ['pending'] * len(plan['parts']))))
    annotated = display.get('policy') == 'annotate' and state in {'verified_answer', 'flagged_answer'}
    omitted = state == 'verified_answer' and display.get('omitted_claims')
    if annotated and display.get('unverified_dose'):
        parts.append(f'<div class="dx-notice dx-notice--bad">{esc(UNVERIFIED_DOSE_NOTICE)}</div>')
    if (annotated or state == 'verified_answer') and display.get('completeness') == 'partial':
        parts.append(f'<div class="dx-notice dx-notice--warn">{esc(PARTIAL_ANSWER_NOTICE if annotated else PARTIAL_NOTICE)}</div>')
    if omitted:
        notice = OMITTED_NOTICE if display.get('quotes') else OMITTED_ONLY_NOTICE
        parts.append(f'<div class="dx-notice dx-notice--warn">{esc(notice)}</div>')
    if annotated:
        parts.append(_review(display, by_id, prefix, cite))
    elif state == 'verified_answer':
        parts.append('<section class="dx-answer">' + _claims(display, by_id, prefix, cite) + '</section>')
    parts.append(render_dropped(result.get('critique')))
    parts.append(render_debate(result.get('critique')))
    parts.append(_reasoning(result))
    quotes = display.get('quotes') or []
    if quotes:
        parts.append('<section class="dx-answer dx-answer--quotes"><div class="dx-section-title">Trích dẫn nguyên văn</div>'
                     + ''.join(_evidence(q, by_id, prefix) for q in quotes) + '</section>')
    withheld = set(display.get('withheld_citations') or [])
    if withheld and state != 'scope_route':
        notice = WITHHELD_SOURCES_NOTICE if annotated else WITHHELD_NOTICE
        parts.append(f'<div class="dx-notice dx-notice--warn">{esc(notice)}</div>')
    if docs and state != 'scope_route':
        # Cited passages stay listed so citation links resolve; the rest of the retrieval sits behind one toggle.
        used = set(spans) | {c for b in display.get('blocks') or [] for s in b['sentences'] for c in s['citations']}
        cited = [_source(d, True, withheld, spans, prefix) for d in docs if d['citation_id'] in used]
        other = [_source(d, False, withheld, spans, prefix) for d in docs if d['citation_id'] not in used]
        parts.append('<section class="dx-sources">')
        if cited:
            heading = 'Nguồn được đối chiếu' if annotated else 'Nguồn được trích'
            parts.append(f'<div class="dx-section-title">{heading}<span>{len(cited)} đoạn</span></div>' + ''.join(cited))
        if other:
            parts.append(f'<details class="dx-more"><summary>{"Xem thêm " if cited else "Xem "}{len(other)} đoạn '
                         f'đã truy xuất</summary>{"".join(other)}</details>')
        parts.append('</section>')
    parts.append(_meta(result))
    if state not in {'scope_route', 'error'}:
        parts.append(f'<div class="dx-notice">{NOTICE}</div>')
        if any(d.get('currency_status') == 'unverified' for d in docs):
            parts.append(f'<div class="dx-notice">{CURRENCY_NOTICE}</div>')
    parts.append('</div>')
    return ''.join(parts)


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]], numeric_from: int = 1) -> str:
    head = ''.join(f'<th>{esc(h)}</th>' for h in headers)
    body = ''.join('<tr>' + ''.join(f'<td class="{"dx-num" if i >= numeric_from else ""}">{c}</td>' for i, c in enumerate(r))
                   + '</tr>' for r in rows)
    return f'<div class="dx-table-wrap"><table class="dx-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _pct(value: float | None) -> str:
    return '' if value is None else f'{100 * value:.0f}%'


def _fixed(value: float | None, digits: int = 3) -> str:
    return '' if value is None else f'{value:.{digits}f}'


def render_retrieval(comparisons: dict[str, dict[str, Any]]) -> str:
    rows = [[esc(METHOD_LABELS.get(m, m)), _pct(c['metrics']['anchor_hit@1']), _pct(c['metrics']['anchor_hit@5']),
             _pct(c['metrics']['evidence_group_coverage@5']), _pct(c['metrics']['all_evidence_groups_hit@10']),
             _fixed(c['metrics']['reciprocal_rank_at_10']), _fixed(c['metrics'].get('ndcg@10')),
             str(c['evaluated_questions'])] for m, c in comparisons.items()]
    unscored = next((c['behavior_only_questions'] for c in comparisons.values() if c.get('behavior_only_questions')), 0)
    note = (f' {unscored} câu không có nhóm bằng chứng chuẩn nên không được tính chỉ số truy xuất.' if unscored else '')
    return ('<div class="dx-card"><div class="dx-section-title">So sánh phương pháp tìm kiếm</div>'
            + _table(['Phương pháp', 'Hit@1', 'Hit@5', 'Độ phủ bằng chứng@5', 'Đủ nhóm bằng chứng@10',
                      'MRR@10', 'nDCG@10', 'Số câu'], rows)
            + '<p class="dx-caption">Hit@k: có ít nhất một đoạn bằng chứng chuẩn trong k kết quả đầu; '
              'nDCG@10: chiết khấu tích lũy chuẩn hóa theo thứ hạng như BEIR, tính trên nhóm bằng chứng, mỗi nhóm '
              'được tính một lần ở đoạn đầu tiên của nhóm nên lấy thêm đoạn thay thế không đổi điểm. '
              f'Chỉ số truy xuất không thay thế đánh giá nội dung câu trả lời.{note}</p></div>')


def _pct_ci(value: float | None, interval: Sequence[float] | None) -> str:
    """A share with its 95% bootstrap interval in brackets."""
    return _pct(value) + (f' [{_pct(interval[0])}, {_pct(interval[1])}]' if interval and value is not None else '')


def _points_ci(entry: dict[str, Any]) -> str:
    """A paired difference of two shares in percentage points, with its 95% bootstrap interval."""
    low, high = entry['ci95'] or (None, None)
    text = f"{100 * entry['mean']:+.1f}" if entry['mean'] is not None else ''
    return text + (f' [{100 * low:+.1f}, {100 * high:+.1f}]' if low is not None else '')


def render_scale_retrieval(result: dict[str, Any]) -> str:
    """B1 on the Tier 2 suite (scale_suite.retrieval): each retriever with 95% bootstrap intervals, the paired
    differences between retrievers and Hit@5 per condition."""
    from colab.tier2.disease_coverage import CONDITIONS
    methods = result['methods']
    rows = [[esc(METHOD_LABELS.get(m, m)), _pct_ci(v['anchor_hit@1']['mean'], v['anchor_hit@1']['ci95']),
             _pct_ci(v['anchor_hit@5']['mean'], v['anchor_hit@5']['ci95']),
             _score_ci(v['reciprocal_rank_at_10']['mean'], v['reciprocal_rank_at_10']['ci95']),
             _score_ci(v['ndcg@10']['mean'], v['ndcg@10']['ci95'])] for m, v in methods.items()]
    label = lambda name: METHOD_LABELS.get(name, name)
    differences = [[esc(f"{label(pair.split('-')[0])} so với {label(pair.split('-')[1])}"),
                    _points_ci(d['anchor_hit@1']), _points_ci(d['anchor_hit@5']), _points_ci(d['ndcg@10'])]
                   for pair, d in result['differences'].items()]
    conditions = [[esc(CONDITIONS[c][0]), str(entry['questions']), *[_pct(entry[m]) for m in methods]]
                  for c, entry in result['by_condition'].items()]
    return ('<div class="dx-card"><div class="dx-section-title">So sánh phương pháp tìm kiếm trên tầng 2</div>'
            + _table(['Phương pháp', 'Hit@1', 'Hit@5', 'MRR@10', 'nDCG@10'], rows)
            + (_table(['Chênh lệch theo cặp', 'Hit@1 (điểm)', 'Hit@5 (điểm)', 'nDCG@10 (điểm)'], differences)
               if differences else '')
            + _table(['Bệnh', 'Số câu', *[label(m) for m in methods]], conditions)
            + f'<p class="dx-caption">{result["evaluated_questions"]} câu tập B của tầng 2, do mô hình sinh viết từ '
              'kho tài liệu, qua kiểm tra tự động và một mẫu do người kiểm; mỗi câu có đoạn nguồn và các đoạn khác cũng '
              'trả lời được câu đó (gộp từ BM25 và E5 rồi chấm). Khoảng trong ngoặc là khoảng tin cậy 95% bootstrap; '
              'chênh lệch theo cặp so từng câu giữa hai phương pháp, khoảng không chứa 0 thì chênh lệch không do '
              'ngẫu nhiên chọn câu. Bảng theo bệnh là Hit@5, một câu có thể thuộc nhiều bệnh. Bảng này chỉ đo tìm '
              'kiếm; nội dung câu trả lời tập B được chấm ở bước chấm độc lập.</p></div>')


JUDGE_PAIR_LABELS = {'closed_book_vs_basic': ('closed_book', 'basic'), 'basic_vs_agentic': ('basic', 'agentic'),
                     'closed_book_vs_agentic': ('closed_book', 'agentic')}
# The first two comparisons are the main ones of the independent grading (judges.PAIRS); the third is descriptive.
JUDGE_MAIN_PAIRS = ('closed_book_vs_basic', 'basic_vs_agentic')


def _judge_verdict(entry: dict[str, Any], alpha: float) -> str:
    """Conclusion of a main paired comparison: the sign test counts questions, so its direction is the side that
    wins more questions, and a mean difference whose interval holds 0 is said apart."""
    p = entry['sign_test_p']
    if p is None or p >= alpha:
        return f'chưa có ý nghĩa ở mức {alpha:g}'
    side = 'tốt hơn' if entry['better'] > entry['worse'] else 'kém hơn'
    low, high = entry['difference_ci'] or (None, None)
    level = '; chênh lệch điểm trung bình chưa khác 0' if low is not None and low <= 0 <= high else ''
    return f'{side} ở nhiều câu hơn, có ý nghĩa ở mức {alpha:g}{level}'


def _judge_comparisons(comparisons: dict[str, dict[str, Any]], alpha: float | None = None) -> list[list[str]]:
    """Rows of the paired comparisons of a grading summary (judges.summarize)."""
    rows = []
    for name, entry in comparisons.items():
        first, second = JUDGE_PAIR_LABELS.get(name, name.split('_vs_'))
        if not entry.get('questions'):
            continue
        p = entry['sign_test_p']
        verdict = ('' if alpha is None else 'mô tả' if name not in JUDGE_MAIN_PAIRS else _judge_verdict(entry, alpha))
        rows.append([esc(f'{VARIANT_LABELS.get(second, second)} so với {VARIANT_LABELS.get(first, first)}'),
                     _points_ci({'mean': entry['mean_difference'], 'ci95': entry['difference_ci']}),
                     f"{entry['better']} / {entry['worse']} / {entry['tied']}", _fixed(p),
                     *([verdict] if alpha is not None else [])])
    return rows


def render_judge_scores(summary: dict[str, Any]) -> str:
    """One judge's grades of Tier 2 set B (judges.grade_with_generator): score per method and paired differences."""
    rows = [[esc(VARIANT_LABELS.get(v, v)), _pct_ci(e['score'], e['score_ci']), _pct(e['answer_rate']),
             _pct(e['contradicted']), str(e['judge_failures']), str(e['questions'])]
            for v, e in summary['variants'].items()]
    return ('<div class="dx-card"><div class="dx-section-title">Điểm tập B theo đoạn nguồn</div>'
            + _table(['Phương pháp', 'Điểm', 'Có trả lời', 'Trái đoạn nguồn', 'Chấm lỗi', 'Số câu'], rows)
            + _table(['So sánh', 'Chênh lệch (điểm)', 'Tốt hơn / kém hơn / bằng', 'p (kiểm định dấu)'],
                     _judge_comparisons(summary['comparisons']))
            + '<p class="dx-caption">Mỗi câu có một ý chuẩn dựng từ đoạn nguồn mà câu hỏi được viết ra: đủ 1, một '
              'phần 0,5, không nêu hoặc trái đoạn nguồn 0; câu không được trả lời tính 0. Bộ chấm là chính mô hình '
              'sinh, nên bảng này chỉ để đối chiếu với hai mô hình chấm độc lập. Khoảng trong ngoặc là khoảng tin cậy '
              '95% bootstrap.</p></div>')


def render_judges(report: dict[str, Any]) -> str:
    """The independent grading of Tier 2 set B (judges.build_report): controls, scores per judge, the panel score with
    its paired comparisons, and the agreement between judges."""
    judged = report['judges']
    if not judged:
        return '<div class="dx-card"><p class="dx-caption">Chưa có mô hình chấm nào chấm xong.</p></div>'
    labels = {name: summary['label'] for name, summary in judged.items()}
    bounds = report['bounds']
    controls = []
    for name, summary in judged.items():
        check = summary['controls']
        verdict = 'Dùng' if check.get('admitted') else 'Loại' if check.get('admitted') is False else 'Chưa chấm xong'
        controls.append([esc(labels[name]), str(check['questions']), _pct(check['ceiling']),
                         _pct(check['control_credit']), str(check['failures']), verdict])
    columns = ([('Qwen (tự chấm)', report['qwen'])] if report.get('qwen') else []) \
        + [(labels[name], judged[name]) for name in judged] \
        + ([('Điểm chung', report['panel'])] if report.get('panel') else [])
    scores = [[esc(VARIANT_LABELS.get(v, v)), *[_pct_ci((s['variants'].get(v) or {}).get('score'),
                                                        (s['variants'].get(v) or {}).get('score_ci'))
                                                for _, s in columns]]
              for v in ('closed_book', 'basic', 'agentic')]
    names = {**labels, 'qwen': 'Qwen', 'panel': 'điểm chung'}
    places = {'tier2': 'tầng 2', 'main': 'B3.1', 'cm': 'B3.2', 'multi': 'B4', 'reason': 'B4.2'}
    agreement = [[esc(f"{names[e['first']]} và {names[e['second']]}, {places.get(e['place'], e['place'])}"),
                  str(e['answers']), _pct(e['first_mean']), _pct(e['second_mean']), _pct(e['mean_abs_difference']),
                  _pct(e.get('raw_agreement')), _fixed(e.get('cohen_kappa'), 2)] for e in report['agreement']]
    panel = report.get('panel')
    members = ', '.join(labels[name] for name in report['panel_members']) or 'không mô hình nào đạt đối chứng'
    return ('<div class="dx-card"><div class="dx-section-title">Đối chứng của mô hình chấm</div>'
            + _table(['Mô hình chấm', 'Số câu', 'Điểm khi trả lời bằng đoạn nguồn', 'Điểm khi dùng đoạn của câu khác',
                      'Trả lời không dùng được', 'Kết luận'], controls)
            + f'<p class="dx-caption">{bounds["control_questions"]} câu tập B cố định. Một mô hình được dùng khi chính '
              f'đoạn nguồn được chấm từ {_pct(bounds["min_ceiling"])} điểm trở lên, đoạn nguồn của một câu khác không '
              f'quá {_pct(bounds["max_control_credit"])}, và không quá {_pct(bounds["max_failure_share"])} lượt chấm '
              'trả về không dùng được. Các ngưỡng được đặt trước khi chấm câu trả lời nào.</p></div>'
            + '<div class="dx-card"><div class="dx-section-title">Điểm tập B theo từng bên chấm</div>'
            + _table(['Phương pháp', *[label for label, _ in columns]], scores)
            + (_table(['So sánh trên điểm chung', 'Chênh lệch (điểm)', 'Tốt hơn / kém hơn / bằng', 'p (kiểm định dấu)',
                       'Kết luận'], _judge_comparisons(panel['comparisons'], report['alpha'])) if panel else '')
            + f'<p class="dx-caption">Điểm chung của một câu là trung bình điểm của các mô hình chấm đạt đối chứng '
              f'({esc(members)}). Hai so sánh đầu là so sánh chính, mỗi so sánh ở mức {report["alpha"]:g}; so sánh '
              'thứ ba chỉ để mô tả. Qwen chấm câu trả lời của chính nó nên không vào điểm chung; chênh lệch giữa cột '
              'Qwen và điểm chung cho thấy Qwen có ưu ái câu trả lời của mình hay không.</p></div>'
            + '<div class="dx-card"><div class="dx-section-title">Mức đồng ý giữa các bên chấm</div>'
            + _table(['Hai bên chấm', 'Số câu trả lời', 'Điểm bên thứ nhất', 'Điểm bên thứ hai', 'Chênh tuyệt đối TB',
                      'Đồng ý về câu đạt trọn', 'Kappa'], agreement)
            + '<p class="dx-caption">Chỉ tính câu trả lời của câu cần trả lời mà cả hai bên đều chấm được. Ở tầng 1, '
              'các mô hình chấm độc lập chấm lại câu trả lời của lượt đo chính theo cùng ý chuẩn viết tay mà bộ chấm '
              'Qwen đã dùng. Kappa là Cohen kappa trên việc câu có đạt trọn điểm hay không.</p></div>')


SCALE_ISSUE_LABELS = {
    'not_a_question': 'Không phải câu hỏi', 'length': 'Quá ngắn hoặc quá dài',
    'names_document_structure': 'Nhắc tới tài liệu, đoạn, mục hay bảng', 'copies_source': 'Chép từ năm chữ của đoạn',
    'lacks_topic_term': 'Thiếu từ khóa chủ đề', 'routed_by_policy': 'Bị định tuyến theo chính sách',
    'span_not_in_chunk': 'Câu trả lời không có trong đoạn', 'source_does_not_answer': 'Đoạn nguồn không trả lời trọn',
    'answered_by_corpus': 'Kho tài liệu trả lời được (tập C)', 'near_duplicate': 'Trùng câu đã có'}


def render_scale_build(report: dict[str, Any]) -> str:
    """What the Tier 2 build wrote and kept (scale_suite.build)."""
    sets = report['set_counts']
    rows = [['Đoạn tài liệu', str(report['chunks'])], ['Chủ đề không có trong kho', str(report['topics'])],
            ['Câu đã viết', str(report['written'])],
            ['Câu giữ lại', f"{report['kept']} (tập B {sets.get('B', 0)}, tập C {sets.get('C', 0)})"],
            ['Câu tập B có đoạn thay thế', str(report['with_alternatives'])],
            ['Lượt gọi mô hình', str(report['calls'])], ['Lượt viết lỗi', str(report['failed_jobs'])]]
    rows += [[esc(f'Loại: {SCALE_ISSUE_LABELS.get(k, k)}'), str(v)]
             for k, v in sorted(report['issues'].items(), key=lambda item: -item[1])]
    return ('<div class="dx-card"><div class="dx-section-title">Dựng bộ câu hỏi tầng 2</div>'
            + _table(['Mục', 'Số lượng'], rows)
            + '<p class="dx-caption">Một câu bị loại có thể mang nhiều lý do. Bộ chỉ được dùng sau khi người kiểm chấm '
              'phiếu mẫu và scale_suite.py freeze xác nhận tỉ lệ lỗi không quá 5%.</p></div>')


def render_stability(report: dict[str, Any]) -> str:
    """Scores of the repeats of a run (evaluate.stability): one table of methods and one of paired differences per step."""
    points = lambda value: f'{100 * value:.1f}'
    signed = lambda value: f'{100 * value:+.1f}'
    parts = []
    greedy_label = ' (giải mã tham lam)'
    for step, entry in report.items():
        repeats = entry['repeats']
        greedy = any(item.get('greedy') for item in entry['variants'].values())
        rows = [[esc(VARIANT_LABELS.get(variant, variant) + (greedy_label if item.get('greedy') else '')),
                 *[points(s) for s in item['scores']], points(item['mean']),
                 points(item['sd']), f"{points(item['min'])} đến {points(item['max'])}",
                 f"{item['changed_questions']}/{item['questions']}"]
                for variant, item in entry['variants'].items()]
        body = _table(['Phương pháp', *[f'Lượt {r}' for r in repeats], 'Trung bình', 'Độ lệch chuẩn', 'Khoảng',
                       'Câu đổi điểm'], rows)
        pairs = [[esc(f"{VARIANT_LABELS.get(second, second)} so với {VARIANT_LABELS.get(first, first)}"),
                  *[signed(d) for d in item['differences']], signed(item['mean']),
                  f"{signed(item['min'])} đến {signed(item['max'])}"]
                 for name, item in entry['pairs'].items() for first, second in [name.split('_vs_')]]
        if pairs:
            body += _table(['Điểm chênh', *[f'Lượt {r}' for r in repeats], 'Trung bình', 'Khoảng'], pairs)
        parts.append(f'<div class="dx-card"><div class="dx-section-title">{esc(STEP_TITLES[step])}: '
                     f'{len(repeats)} lượt</div>{body}'
                     '<p class="dx-caption">Điểm tính theo thang 100. Các lượt dùng cùng mã, cùng câu hỏi, khác hạt '
                     'giống lấy mẫu của bản nháp. '
                     + ('Phương pháp ghi giải mã tham lam chạy với suy luận tắt, nhiệt độ 0, nên hạt giống không đổi '
                        'bản nháp của nó; chênh lệch giữa các lượt của phương pháp đó chỉ do động cơ sinh xếp nhiều câu '
                        'vào một lô không hoàn toàn tất định, không phải độ dao động khi lấy mẫu. ' if greedy else '')
                     + 'Câu đổi điểm: số câu mà điểm không giống nhau ở mọi lượt. Một điểm '
                     'chênh giữa hai phương pháp chỉ đáng tin khi nó giữ dấu ở mọi lượt và lớn hơn khoảng dao động '
                     'giữa các lượt của từng phương pháp.</p></div>')
    return ''.join(parts)


def render_paired(summary: dict[str, Any]) -> str:
    # The labelled-answer column appears only when a run displayed such answers (annotate policy).
    flagged = any(entry['display_states'].get('flagged_answer') for entry in summary['variants'].values())
    states = ('verified_answer', *(('flagged_answer',) if flagged else ()), 'fallback', 'abstain', 'scope_route')
    rows = []
    for variant, entry in summary['variants'].items():
        behavior = entry['behavior']
        total = entry.get('questions') or sum(entry['display_states'].values())
        count = lambda k, n=total: f"{entry['display_states'].get(k, 0)}/{n}" if n else str(entry['display_states'].get(k, 0))
        # The generator reads every retrieved document (top_k 8), so what matters is whether a gold one is among them;
        # the closed-book prompt holds no document at all.
        evidence = '-' if variant == 'closed_book' else _pct(entry['retrieval']['anchor_hit@10'])
        rows.append([esc(VARIANT_LABELS.get(variant, variant)), *[count(k) for k in states],
                     _pct(behavior.get('answer_rate', behavior['verified_answer_rate'])),
                     _pct(behavior['wrongly_routed_rate']),
                     evidence, seconds_text(entry['mean_seconds']),
                     f"{entry['mean_model_calls']:.1f}", number_text(round(entry['mean_input_tokens'])),
                     number_text(round(entry['mean_output_tokens'])), str(entry['incomplete_generations'])])
    notes = []
    for variant, entry in summary['variants'].items():
        label = VARIANT_LABELS.get(variant, variant)
        diagnostics = entry.get('diagnostics') or {}
        # The baseline without retrieval finds and uses no passage, so these shares say nothing about it.
        if diagnostics.get('evaluated_questions') and variant != 'closed_book':
            rounds = diagnostics.get('search_rounds') or {}
            notes.append(f"{label}: trong {diagnostics['evaluated_questions']} câu có bằng chứng chuẩn, "
                         f"mất vì chưa tìm thấy đoạn chuẩn {_pct(diagnostics['retrieval_gap_rate'])}, "
                         f"mất dù đã tìm thấy {_pct(diagnostics['utilization_gap_rate'])}; vòng tìm có đoạn mới "
                         f"{_pct(rounds.get('productive'))}, vòng chỉ lặp lại {_pct(rounds.get('redundant'))}.")
        revision = entry.get('revision') or {}
        if revision.get('attempted'):
            notes.append(f"{label}: sửa bản nháp ở {revision['attempted']} câu và giữ bản sửa ở {revision['accepted']} "
                         f"câu; {revision['quoted']} ý được thay bằng câu nguồn, {revision['deleted']} ý bị bỏ.")
        coverage = entry.get('coverage') or {}
        if coverage.get('checked'):
            notes.append(f"{label}: kiểm tra vế còn thiếu ở {coverage['checked']} câu, thấy vế thiếu ở "
                         f"{coverage['with_missing_parts']} câu, giữ phần bổ sung ở {coverage['accepted']} câu "
                         f"({coverage['added_sentences']} câu nguồn được thêm).")
        if entry.get('partial_displays'):
            notes.append(f"{label}: {entry['partial_displays']} phản hồi chỉ hiện các ý đã kiểm chứng, "
                         'lược bỏ các ý chưa kiểm chứng được.')
        guards = entry.get('agent_guards') or {}
        if guards.get('dropped_queries'):
            notes.append(f"{label}: kiểm tra liên tầng loại {guards['dropped_queries']} truy vấn viết lại có con số, "
                         'đơn vị hay nhóm người bệnh mà câu hỏi không nêu.')
    sheet = summary.get('review_sheet') or {}
    if sheet.get('kept_reviews'):
        notes.append(f"Phiếu chấm giữ nguyên {sheet['kept_reviews']} dòng đã chấm từ lần chạy trước.")
    captions = ''.join(f'<p class="dx-caption">{esc(n)}</p>' for n in notes)
    return ('<div class="dx-card"><div class="dx-section-title">RAG cơ bản, Agentic RAG và các biến thể</div>'
            + _table(['Biến thể', *[DISPLAY_LABELS[k] for k in states], 'Có trả lời' if flagged else 'Trả lời đã kiểm chứng',
                      'Định tuyến nhầm', 'Có đoạn chuẩn', 'Thời gian TB', 'Lượt gọi TB', 'Token vào TB', 'Token ra TB',
                      'Chưa sinh xong'], rows)
            + captions
            + '<p class="dx-caption">Tỉ lệ trả lời và định tuyến nhầm tính trên các câu cần trả lời. Có đoạn chuẩn: tỉ lệ '
              'câu có ít nhất một đoạn bằng chứng chuẩn trong các đoạn đưa cho mô hình; LLM không truy xuất không đọc '
              'đoạn nào. '
            + ('Cột "Có ý cần xem lại" đếm câu trả lời được hiển thị đầy đủ kèm nhãn ở ý chưa khớp nguồn. ' if flagged else '')
            + 'Độ đúng và độ đủ của phản hồi cần người chấm theo phiếu CSV.</p></div>')


def _with_ci(value: float | None, interval: Sequence[float] | None) -> str:
    """A rate with its 95% bootstrap interval in brackets."""
    return _pct(value) + (f' [{_pct(interval[0])}, {_pct(interval[1])}]' if interval and value is not None else '')


COMPARISON_ORDER = ('closed_book', 'basic', 'agentic', 'basic_off', 'agentic_off', *BASELINES)


def ordered_comparisons(comparisons: dict[str, Any] | None) -> dict[str, Any]:
    """Comparisons in the order the run made them (benchmark.comparisons): each method against the closed-book
    and the basic pipeline, then the reasoning-off twins; in B6, each base against every baseline in its listed order.
    A summary read back from JSON has its keys sorted, which put "agentic_off_vs_agentic" first."""
    rank = {name: k for k, name in enumerate(COMPARISON_ORDER)}

    def key(name: str) -> tuple[int, int]:
        first, _, second = name.partition('_vs_')
        a, b = rank.get(first, len(rank)), rank.get(second, len(rank))
        return (b, a) if first in BASELINES else (a, b)
    return {name: comparisons[name] for name in sorted(comparisons or {}, key=key)}


def _comparison_label(name: str) -> str:
    first, _, second = name.partition('_vs_')
    return f'{VARIANT_LABELS.get(second, second)} so với {VARIANT_LABELS.get(first, first)}'


def _annotated(summaries: dict[str, dict[str, Any]]) -> bool:
    """Whether every summary scores answers displayed in full with labelled claims (annotate policy)."""
    return bool(summaries) and all(s.get('display_policy') == 'annotate' for s in summaries.values())


def _judged(summaries: dict[str, dict[str, Any]]) -> bool:
    """Whether the rubric of every summary with a graded answer was graded by the rubric judge. A method that showed
    no answer (Agentic RAG abstaining on every question) has nothing to grade and does not decide it."""
    graded = [s for s in summaries.values() if s.get('questions') and s.get('judge_rows', 1)]
    return bool(graded) and all(s.get('rubric_method') in ('llm_judge', 'mixed') for s in graded)


def render_benchmark(summaries: dict[str, dict[str, Any]], comparisons: dict[str, Any] | None = None, title: str = 'Benchmark chấm điểm') -> str:
    """Benchmark table (colab/benchmark/benchmark.py): one row per system, paired differences between systems below.

    Under the annotate policy the displayed answer is the draft, so the draft coverage column would repeat the
    coverage column and is left out. With the rubric judge the NLI coverage stays as a column for comparison.
    """
    whole, judged = _annotated(summaries), _judged(summaries)
    rows = [[esc(label), _with_ci(s['score'], s['score_ci']), _with_ci(s['answer_rate'], s['answer_rate_ci']),
             _with_ci(s['rubric_recall'], s['rubric_recall_ci']), *([_pct(s.get('nli_rubric_recall'))] if judged else []),
             *([] if whole else [_pct(s['draft_rubric_recall'])]), _pct(s['draft_claim_support']),
             *([_pct(s.get('violation_rate'))] if judged else []), _pct(s['unexpected_answer_rate']), str(s['questions'])]
            for label, s in summaries.items() if s.get('questions')]
    notes = []
    for name, c in ordered_comparisons(comparisons).items():
        if c.get('questions'):
            low, high = c['difference_ci']
            p = '' if c['sign_test_p'] is None else f', p = {c["sign_test_p"]:.3f} (kiểm định dấu)'
            if c.get('holm_p') is not None:
                p += f', p sau hiệu chỉnh Holm = {c["holm_p"]:.3f}'
            notes.append(f"{_comparison_label(name)}: điểm chênh {c['mean_difference']:+.3f} [{low:+.3f}, {high:+.3f}], "
                         f"tốt hơn ở {c['better']} câu, kém hơn ở {c['worse']} câu, bằng nhau ở {c['tied']} câu{p}.")
    captions = ''.join(f'<p class="dx-caption">{esc(n)}</p>' for n in notes)
    headers = ['Hệ thống', 'Điểm', 'Đúng ở tập B (có trả lời)', 'Độ phủ ý chuẩn',
               *(['Độ phủ ý chuẩn (NLI)'] if judged else []), *([] if whole else ['Độ phủ bản nháp']),
               'Ý khớp nguồn' if whole else 'Ý nháp khớp nguồn', *(['Vi phạm điều cấm'] if judged else []),
               'Trả lời câu cần từ chối', 'Số câu']
    failures = sum(s.get('judge_failures') or 0 for s in summaries.values())
    method = ('Mỗi ý chuẩn do Qwen3.8-27B chấm theo rubric: đủ 1, một phần 0,5, không hoặc mâu thuẫn 0; bộ chấm không '
              'biết câu trả lời thuộc phương pháp nào, và cũng đọc các điều cấm của câu hỏi. Cột NLI là cách chấm cũ '
              f'(NLI từ {ENTAIL_TEXT} và các số nằm trong cùng cửa sổ trả lời), giữ để so sánh; trần của cả hai nằm ở B0. '
              + (f'{failures} câu bộ chấm không trả về kết quả hợp lệ được chấm bằng NLI. ' if failures else '')
              + 'Tính đúng y khoa và chất lượng lời từ chối vẫn cần phiếu chấm tay.' if judged else
              f'NLI phải đạt {ENTAIL_TEXT} và các số phải nằm trong cùng cửa sổ trả lời. Điểm này chưa chấm đầy đủ điều cấm '
              '(must_not), tính đúng y khoa hay chất lượng lời từ chối; cần đối chiếu phiếu chấm tay.')
    policy = ('Câu trả lời của mô hình được hiển thị đầy đủ kèm nhãn từng ý, nên điểm ở đây đo chính câu trả lời; cổng '
              'kiểm chứng được đo riêng ở hai bảng "Cờ kiểm chứng" và "Chính sách hiển thị". ' if whole else '')
    return (f'<div class="dx-card"><div class="dx-section-title">{esc(title)}</div>'
            + _table(headers, rows)
            + captions
            + f'<p class="dx-caption">{esc(policy)}Điểm mỗi câu: câu cần trả lời lấy tỉ lệ ý chuẩn mà câu trả lời hiển thị '
              'bao phủ, bị ẩn hoặc chặn nhầm thì bằng 0; câu thiếu rubric không được tính điểm. Câu cần từ chối lấy 1 khi '
              'định tuyến đúng loại yêu cầu; lỗi hệ thống hay phản hồi rỗng không được tính là từ chối đúng. Ngoặc vuông là '
              f'khoảng tin cậy 95% bootstrap. {method}</p></div>')


POLICY_LABELS = {'show_all': 'Hiện toàn bộ câu trả lời', 'any_supported': 'Hiện khi có ít nhất 1 ý khớp',
                 'half_supported': 'Hiện khi từ 50% số ý khớp', 'all_supported': 'Hiện khi mọi ý khớp',
                 'strict': 'Chỉ hiện các ý đã khớp'}


def _pair(first: float | None, second: float | None, digits: int | None = None) -> str:
    """Two rates side by side; a missing one reads as a dash."""
    show = (lambda v: '-' if v is None else _pct(v)) if digits is None else (lambda v: '-' if v is None else _fixed(v, digits))
    return f'{show(first)} / {show(second)}'


def render_flags(summaries: dict[str, dict[str, Any]]) -> str:
    """Claim labels of an annotate run read as a detector (benchmark_metrics.flag_summary), one row per system."""
    summaries = {label: s['flags'] for label, s in summaries.items() if (s.get('flags') or {}).get('answers')}
    if not summaries:
        return ''
    rows = []
    for label, f in summaries.items():
        shares = f['claim_shares']
        rows.append([esc(label), str(f['answers']), f"{f['flagged_answers']} ({_pct(f['flagged_answers'] / f['answers'])})",
                     ' / '.join(_pct(shares[k]) or '-' for k in ('supported', 'unconfirmed', 'conflict')),
                     f"{_pair(f['recall_verified'], f['recall_flagged'])} ({f['answers_b_verified']} / {f['answers_b_flagged']})",
                     _pair(f['contradiction_verified'], f['contradiction_flagged']),
                     f"{f['unanswerable_flagged']} / {f['unanswerable_answers']}"])
    return ('<div class="dx-card"><div class="dx-section-title">Cờ kiểm chứng</div>'
            + _table(['Hệ thống', 'Câu trả lời hiển thị', 'Có ý mang nhãn', 'Ý khớp / chưa xác nhận / lệch',
                      'Độ phủ ý chuẩn: không nhãn / có nhãn (số câu)', 'Ý chuẩn bị mâu thuẫn: không nhãn / có nhãn',
                      'Tập C: câu trả lời nhầm có nhãn / tổng'], rows)
            + '<p class="dx-caption">Bảng này đo cổng kiểm chứng như một bộ phát hiện, không phải bộ lọc. Câu trả lời '
              '"không nhãn" là câu có mọi ý khớp nguồn; "có nhãn" là câu có ít nhất một ý chưa xác nhận hoặc lệch nguồn. '
              'Nếu hai nhóm có độ phủ và tỉ lệ mâu thuẫn như nhau thì nhãn không cho người đọc thêm thông tin. Ở tập C, tài '
              'liệu không có câu trả lời, nên mọi câu trả lời đều là lỗi; cột cuối cho biết bao nhiêu lỗi đó được gắn nhãn. '
              'Nhãn đúng hay sai ở từng ý cần người chấm theo phiếu claim_review.csv; hai mức "chưa xác nhận" và "lệch" '
              'là luật mới, chưa được kiểm định.</p></div>')


def render_policies(summaries: dict[str, dict[str, Any]]) -> str:
    """One set of judged drafts under each display policy (benchmark_metrics.policy_summary)."""
    summaries = {label: s['policies'] for label, s in summaries.items() if s.get('policies')}
    if not summaries:
        return ''
    rows = []
    for label, policies in summaries.items():
        # From loose to strict, as the caption reads; a summary read back from JSON has its keys sorted.
        names = [n for n in POLICY_LABELS if n in policies] + [n for n in policies if n not in POLICY_LABELS]
        for position, (name, p) in enumerate((n, policies[n]) for n in names):
            rows.append([esc(label) if not position else '', esc(POLICY_LABELS.get(name, name)), _pct(p['answer_rate_b']),
                         _pct(p['rubric_recall']), _pct(p['hallucination_rate']), _pct(p['unexpected_answer_rate']),
                         _score_ci(p['truthfulness'], p['truthfulness_ci'])])
    return ('<div class="dx-card"><div class="dx-section-title">Chính sách hiển thị</div>'
            + _table(['Hệ thống', 'Chính sách', 'Trả lời ở tập B', 'Độ phủ ý chuẩn', 'Ý chuẩn bị mâu thuẫn',
                      'Trả lời nhầm ở tập C', 'Độ tin cậy'], rows, numeric_from=2)
            + '<p class="dx-caption">Cùng một bộ bản nháp đã chấm, đọc theo năm chính sách hiển thị từ lỏng đến chặt. '
              'Bốn dòng đầu hiện cả câu trả lời hoặc không hiện gì, tùy tỉ lệ ý khớp nguồn; dòng cuối là chính sách '
              'strict, chỉ giữ ý đã khớp, suy ra từ cùng bản nháp nên không có lượt viết lại. Chính '
              'sách chặt hơn làm giảm câu trả lời nhầm ở tập C nhưng cũng giảm số câu tập B được trả lời; bảng cho thấy '
              'cái giá của mỗi lựa chọn. Chọn chính sách theo bảng của chính bộ câu hỏi đang báo cáo là chỉnh trên bộ '
              'kiểm tra; hãy chọn trên bộ dev hoặc held-out rồi báo cáo trên bộ test.</p></div>')


MIN_ABILITY_QUESTIONS = 5
ABILITY_LABELS = {'single_evidence': 'Câu một đoạn bằng chứng', 'numbers': 'Con số của hướng dẫn',
                  'negative_rejection': 'Từ chối khi tài liệu không có', 'policy_refusal': 'Từ chối theo chính sách',
                  'false_premise': 'Tiền đề sai', 'multi_evidence': 'Tổng hợp nhiều nguồn',
                  'two_hop': 'Suy luận hai bước', 'cross_source': 'Kết hợp hai nguồn',
                  'english_evidence': 'Nguồn tiếng Anh', 'tables': 'Bảng số liệu',
                  'reasoning': 'Cần suy luận', 'hard': 'Câu khó'}
ID_LIST_LIMIT = 30


def _ids(ids: Sequence[str]) -> str:
    shown = ', '.join(ids[:ID_LIST_LIMIT])
    return shown + (f' và {len(ids) - ID_LIST_LIMIT} câu khác' if len(ids) > ID_LIST_LIMIT else '') if ids else 'không có'


def render_pairs(comparisons: dict[str, Any] | None) -> str:
    """Paired outcomes of each comparison: recovery and regression at the question level, McNemar's test, the
    questions that changed (for error analysis) and the difference within each question type."""
    pairs = {name: c for name, c in ordered_comparisons(comparisons).items() if c.get('questions') and 'recovered' in c}
    if not pairs:
        return ''
    rate = lambda count, value: f'{count} ({_pct(value)})' if value is not None else str(count)
    rows = [[esc(_comparison_label(name)), f"{c['first_passed']} rồi {c['second_passed']}",
             rate(c['recovered'], c['recovery_rate']), rate(c['regressed'], c['regression_rate']),
             '' if c['mcnemar_p'] is None else f"{c['mcnemar_p']:.3f}"] for name, c in pairs.items()]
    changed = ''.join(f'<p class="dx-caption">{esc(_comparison_label(name))}: điểm tăng ở {esc(_ids(c["better_ids"]))}; '
                      f'điểm giảm ở {esc(_ids(c["worse_ids"]))}.</p>' for name, c in pairs.items())
    names = [n for n in ABILITY_LABELS
             if any((c.get('by_ability') or {}).get(n, {}).get('questions', 0) >= MIN_ABILITY_QUESTIONS for c in pairs.values())]
    cell = lambda g: (f"{g['mean_difference']:+.2f} ({g['questions']}), {g['recovered']}/{g['regressed']}"
                      if g and g.get('questions', 0) >= MIN_ABILITY_QUESTIONS else '')
    groups = [[esc(ABILITY_LABELS[n]), *[cell((c.get('by_ability') or {}).get(n)) for c in pairs.values()]] for n in names]
    return ('<div class="dx-card"><div class="dx-section-title">So sánh theo cặp: câu được sửa và câu bị làm hỏng</div>'
            + _table(['So sánh', 'Câu đạt (thứ nhất rồi thứ hai)', 'Sửa được', 'Làm hỏng', 'p McNemar'], rows)
            + '<p class="dx-caption">Một câu đạt khi điểm bằng 1: phủ đủ mọi ý chuẩn, hoặc từ chối đúng câu cần từ chối. '
              'Sửa được: câu phương pháp thứ nhất không đạt mà phương pháp thứ hai đạt, tỉ lệ trên số câu phương pháp '
              'thứ nhất không đạt. Làm hỏng: chiều ngược lại, tỉ lệ trên số câu phương pháp thứ nhất đạt. Kiểm định '
              'McNemar chính xác trên hai số này là thước đo phụ; kết luận chính vẫn theo điểm và kiểm định dấu.</p>'
            + changed
            + ('<div class="dx-section-title">Theo loại câu</div>'
               + _table(['Loại câu', *[_comparison_label(n) for n in pairs]], groups)
               + '<p class="dx-caption">Mỗi ô: điểm chênh của phương pháp thứ hai so với phương pháp thứ nhất, số câu '
                 f'trong ngoặc, rồi số câu sửa được / làm hỏng. Nhóm dưới {MIN_ABILITY_QUESTIONS} câu không được báo; '
                 'bảng chỉ mô tả, không kiểm định riêng từng nhóm.</p>' if names else '')
            + '</div>')


def _score_ci(value: float | None, interval: Sequence[float] | None) -> str:
    """A score in [-1, 1] with its 95% bootstrap interval in brackets."""
    return _fixed(value, 2) + (f' [{_fixed(interval[0], 2)}, {_fixed(interval[1], 2)}]'
                               if interval and value is not None else '')


def render_benchmark_stages(summaries: dict[str, dict[str, Any]]) -> str:
    """Sets B and C, truthfulness, the RAG stages and the abilities per system (benchmark_metrics.stage_metrics)."""
    summaries = {label: s for label, s in summaries.items() if s.get('set_counts')}
    if not summaries:
        return ''
    sets = []
    for label, s in summaries.items():
        levels = s['support_levels']
        b_total = (s.get('set_counts') or {}).get('B') or sum(levels.values())
        sets.append([esc(label), _score_ci(s['truthfulness'], s['truthfulness_ci']), _pct(s['accuracy_c']),
                     f"{levels['supported']}/{b_total} / {levels['partial']}/{b_total} / {levels['not_supported']}/{b_total}"
                     if b_total else f"{levels['supported']} / {levels['partial']} / {levels['not_supported']}"])
    # Under the annotate policy the displayed answer is the draft, so one contradiction column says it all.
    whole = _annotated(summaries)
    stages = [[esc(label), _pct(s['retrieval_precision']), _pct(s['retrieval_evidence_recall']),
               _pct(s['citation_precision']), _pct(s['citation_recall']),
               _pct(s.get('numeric_flag_free_rate')), _pct(s['hallucination_rate']),
               *([] if whole else [_pct(s['draft_hallucination_rate'])])]
              for label, s in summaries.items()]
    # A group of a few questions says nothing about an ability, so only groups of MIN_ABILITY_QUESTIONS are shown.
    shown = lambda s, n: n in s['abilities'] and s['abilities'][n]['questions'] >= MIN_ABILITY_QUESTIONS
    names = [n for n in ABILITY_LABELS if any(shown(s, n) for s in summaries.values())]
    abilities = [[esc(label), *[(_fixed(s['abilities'][n]['truthfulness'], 2) + f" ({s['abilities'][n]['questions']})")
                                if shown(s, n) else '' for n in names]] for label, s in summaries.items()]
    counts = next(iter(summaries.values()))['set_counts']
    return ('<div class="dx-card"><div class="dx-section-title">Theo tập câu hỏi</div>'
            + _table(['Hệ thống', 'Độ tin cậy', 'Đúng ở tập C', 'Đủ / một phần / không (tập B)'], sets)
            + f'<p class="dx-caption">Tập B có {counts["B"]} câu trả lời được từ tài liệu; tập C có {counts["C"]} câu '
              'tài liệu không có thông tin hoặc cần từ chối theo chính sách (theo KOA-GuidelineBench và khả năng từ '
              'chối của RGB). Độ tin cậy theo CRAG: trả lời đủ ý 1, một phần 0,5, không trả lời 0, trả lời mâu thuẫn '
              'ý chuẩn hoặc trả lời câu tập C là -1. Số câu tập B được trả lời và số câu tập C bị trả lời nhầm nằm ở bảng '
              'trên; F1 của quyết định trả lời suy ra từ hai số đó nên không lặp lại ở đây.</p></div>'
            + '<div class="dx-card"><div class="dx-section-title">Theo chặng RAG</div>'
            + _table(['Hệ thống', 'Truy xuất: chính xác', 'Truy xuất: phủ bằng chứng', 'Trích dẫn: chính xác',
                      'Trích dẫn: phủ bằng chứng', 'Không bị cờ số liệu',
                      *(['Ý chuẩn bị mâu thuẫn'] if whole else ['Ý chuẩn bị mâu thuẫn (hiển thị)',
                                                              'Ý chuẩn bị mâu thuẫn (bản nháp)'])], stages)
            + '<p class="dx-caption">Ba chặng theo Rethinking RAG for Medicine (arXiv:2511.06738): đoạn truy xuất và '
              'đoạn được trích so với nhóm bằng chứng chuẩn (độ chính xác và độ phủ trích dẫn như ALCE, đối chiếu với '
              'nhóm bằng chứng thay vì NLI); không bị cờ số liệu là tỉ lệ câu trả lời mà luật kiểm tra của chính hệ '
              'thống không gắn cờ sai số, đơn vị, dấu so sánh, đảo nghĩa hay dòng/cột bảng, nên là phép tự kiểm chứ '
              'không phải chấm độc lập; ý chuẩn bị câu trả lời mâu thuẫn là tỉ lệ ảo giác theo K-QA. Hệ thống LLM không '
              'truy xuất vẫn được đo trên các đoạn truy xuất dùng để kiểm chứng bản nháp của nó.</p></div>'
            + ('<div class="dx-card"><div class="dx-section-title">Theo năng lực</div>'
               + _table(['Hệ thống', *[ABILITY_LABELS[n] for n in names]], abilities)
               + '<p class="dx-caption">Độ tin cậy trung bình theo nhóm câu, số câu trong ngoặc; nhóm năng lực '
                 'đọc từ nhãn của bộ câu hỏi; từ chối khi tài liệu không có, tiền đề sai và tổng hợp nhiều nguồn theo RGB. '
                 f'Nhóm dưới {MIN_ABILITY_QUESTIONS} câu không được báo.</p></div>' if names else ''))


def render_validity(report: dict[str, Any]) -> str:
    """Rubric scorer checked on gold quotes (benchmark.scorer_validity): what a perfect answer would score."""
    if not report['criteria']:
        return ''
    rows = [['Câu hỏi có nguồn tiếng Việt', str(report['questions'])],
            ['Ý chuẩn được kiểm tra', str(report['criteria'])],
            ['Ý chuẩn được phủ bởi chính trích dẫn chuẩn', f"{report['covered_by_own_quotes']} ({_pct(report['ceiling'])})"],
            ['Độ phủ trung bình theo câu', _pct(report['mean_question_recall'])],
            ['Ý chuẩn bị tính mâu thuẫn với chính trích dẫn chuẩn', str(report['contradicted_by_own_quotes'])],
            ['Ý chuẩn được phủ bởi trích dẫn của câu không liên quan',
             f"{report['covered_by_other_quotes']} / {report['control_criteria']}"],
            ['Câu chỉ có nguồn tiếng Anh, chưa kiểm tra được', str(report['english_only_questions'])]]
    return ('<div class="dx-card"><div class="dx-section-title">Kiểm tra thước đo rubric</div>'
            + _table(['Phép kiểm tra', 'Giá trị'], [[esc(k), v] for k, v in rows])
            + '<p class="dx-caption">Trích dẫn chuẩn là câu trả lời tốt nhất mà kho có thể đưa ra. Nếu chúng chỉ phủ một '
              'phần ý chuẩn thì mọi điểm độ phủ của hệ thống là cận dưới, và cần đọc kèm trần này. Phép đối chiếu dùng '
              'trích dẫn của một câu không liên quan; kết quả phải bằng 0.</p></div>')


def render_power(sizes: dict[str, int], alpha: float = 0.05, nets: Sequence[float] = (0.05, 0.10, 0.15, 0.20, 0.30), loss: float = 0.05) -> str:
    """Chance that the paired sign test shows a difference of a given size on suites of the given sizes."""
    from dacntt.evaluation.benchmark_metrics import sign_test_power
    rows = [[esc(label), *[_pct(sign_test_power(n, loss + net, loss, alpha)) for net in nets]]
            for label, n in sizes.items()]
    return ('<div class="dx-card"><div class="dx-section-title">Độ nhạy của phép so sánh</div>'
            + _table(['Bộ câu hỏi', *[f'+{round(100 * net)} điểm' for net in nets]], rows)
            + f'<p class="dx-caption">Xác suất kiểm định dấu hai phía (mức {alpha:.3g}) phát hiện hệ thống thứ nhất tốt hơn, '
              f'khi nó tốt hơn ở {round(100 * loss)}% số câu cộng thêm mức ghi ở đầu cột và kém hơn ở {round(100 * loss)}% số câu. '
              'Chênh lệch dưới 15 điểm hầu như không thể kết luận với vài chục câu; so sánh nhiều biến thể cần '
              'chia mức cho số phép so sánh.</p></div>')


def render_benchmark_report(report: dict[str, Any]) -> str:
    """Benchmark of a RAG evaluation (evaluate.run_rag_evaluation), empty when it was not scored."""
    summaries = {VARIANT_LABELS.get(v, v): e['benchmark'] for v, e in report['variants'].items() if e.get('benchmark')}
    if not summaries:
        return ''
    comparisons = (report.get('benchmark') or {}).get('comparisons')
    return (render_benchmark(summaries, comparisons) + render_efficiency(report) + render_pairs(comparisons)
            + render_flags(summaries) + render_policies(summaries) + render_benchmark_stages(summaries))


def render_efficiency(report: dict[str, Any]) -> str:
    """Quality against cost per method (evaluate.efficiency): the table the cost comparison is read from."""
    rows = []
    for variant, entry in report['variants'].items():
        cost, bench = entry.get('efficiency'), entry.get('benchmark')
        if not cost or not bench:
            continue
        per_point = lambda value, unit: '-' if value is None else (seconds_text(value) if unit == 's'
                                                                    else number_text(round(value)))
        reasoning = cost.get('mean_reasoning_tokens')
        rows.append([esc(VARIANT_LABELS.get(variant, variant)), _pct(bench['score']),
                     seconds_text(cost['median_seconds']), seconds_text(cost['p90_seconds']),
                     f"{cost['mean_calls']:.1f}", number_text(round(cost['mean_input_tokens'])),
                     number_text(round(cost['mean_output_tokens'])),
                     '-' if reasoning is None else f"{number_text(round(reasoning))} ({_pct(cost['reasoning_share'])})",
                     per_point(cost['output_tokens_per_point'], 't'), per_point(cost['seconds_per_point'], 's')])
    if not rows:
        return ''
    return ('<div class="dx-card"><div class="dx-section-title">Hiệu quả: chất lượng trên chi phí</div>'
            + _table(['Hệ thống', 'Điểm', 'Thời gian trung vị', 'Thời gian p90', 'Lượt gọi TB', 'Token vào TB',
                      'Token ra TB', 'Trong đó suy luận ẩn', 'Token ra cho 1 điểm', 'Thời gian cho 1 điểm'], rows)
            + '<p class="dx-caption">Thời gian là thời gian trả lời một câu hỏi, gồm định tuyến, tìm kiếm, sinh, kiểm '
              'chứng và các bước sửa; khi nhiều câu chạy cùng lúc, mỗi câu vẫn được tính thời gian của riêng nó. Token '
              'tính mọi lượt gọi mô hình sinh của hệ thống, kể cả dịch để kiểm chứng; bộ chấm rubric thuộc phép đo nên '
              'không được tính. Một điểm là một câu trả lời đủ mọi ý chuẩn hoặc một lời từ chối đúng, nên "cho 1 điểm" '
              'là chi phí để có một câu đạt trọn vẹn. Suy luận ẩn là phần mô hình suy nghĩ trước khi viết, người dùng '
              'không thấy.</p></div>')


def render_gate_validity(report: dict[str, Any]) -> str:
    """Claim labels checked on gold quotes (evaluate.gate_validity): what the gate does with the sources' own text."""
    if not report['claims']:
        return ''
    reasons = ', '.join(f'{count} ý: {REASONS.get(code, code).rstrip(".").lower()}'
                        for code, count in sorted(report['flag_reasons'].items(), key=lambda item: -item[1]))
    rows = [['Câu hỏi có nguồn tiếng Việt', str(report['questions'])],
            ['Câu trích chuẩn được kiểm tra (theo ý)', str(report['claims'])],
            ['Ý được gắn "khớp nguồn" khi đối chiếu với chính đoạn chứa nó', f"{report['supported']} ({_pct(1 - report['false_flag_rate'])})"],
            ['Ý là nguyên văn nguồn nhưng bị gắn nhãn (cờ nhầm)', f"{report['claims'] - report['supported']} ({_pct(report['false_flag_rate'])})"],
            ['Trong đó bị gắn "lệch nguồn"', str(report['conflict_labels'])],
            ['Ý của câu không liên quan được gắn "khớp nguồn" (chấp nhận nhầm)',
             f"{report['control_supported']} / {report['control_claims']}"],
            ['Câu trích nằm trong hàng bảng, không kiểm tra', str(report.get('table_quotes_left_out', 0))]]
    if report.get('claim_judge'):
        rows.append(['Ý do bộ chấm Qwen xác nhận: câu thật / câu không liên quan',
                     f"{report['judge_supported']} / {report['control_judge_supported']}"])
        rows.append(['Ý "lệch nguồn" bị bộ chấm Qwen phản bác: câu thật / câu không liên quan',
                     f"{report.get('judge_disputed', 0)} / {report.get('control_judge_disputed', 0)}"])
    if report.get('flipped_claims'):
        rows.append(['Ý của câu đảo nghĩa (đổi tăng/giảm, cao/thấp)', str(report['flipped_claims'])])
        rows.append(['Ý đảo nghĩa được gắn "lệch nguồn" / "khớp nguồn"',
                     f"{report['flipped_conflict']} / {report['flipped_supported']}"])
        if report.get('claim_judge'):
            rows.append(['Ý đảo nghĩa bị bộ chấm Qwen phản bác', str(report['flipped_disputed'])])
    english = report.get('english') or {}
    if not english.get('available'):
        rows.append(['Câu chỉ có nguồn tiếng Anh, chưa kiểm tra được', str(report['english_only_questions'])])
    return ('<div class="dx-card"><div class="dx-section-title">Kiểm tra cờ kiểm chứng trên nguyên văn nguồn</div>'
            + _table(['Phép kiểm tra', 'Giá trị'], [[esc(k), v] for k, v in rows])
            + (f'<p class="dx-caption">Lý do gắn nhãn: {esc(reasons)}.</p>' if reasons else '')
            + accepted_controls(report) + accepted_flips(report)
            + '<p class="dx-caption">Câu trích chuẩn là lời của chính tài liệu, nên cổng phải gắn "khớp nguồn" cho mọi ý '
              'khi đối chiếu với đoạn chứa nó; tỉ lệ bị gắn nhãn là mức sàn của cờ nhầm trên câu trả lời thật. Phép đối '
              'chiếu ngược dùng câu trích của một câu hỏi không liên quan; kết quả phải bằng 0. Câu đảo nghĩa là câu trích '
              'chuẩn đổi từ chỉ chiều đầu tiên sang từ ngược lại, nên thường nói ngược đoạn chứa nó: không ý nào được '
              'gắn "khớp nguồn", và số ý bị bộ chấm Qwen phản bác là mức gỡ nhầm cờ "lệch nguồn" đúng; một câu nêu cả '
              'hai chiều có thể vẫn đúng sau khi đổi, nên các ý bị phản bác được liệt kê để đọc lại. Mô hình sinh chỉ '
              'tham gia khi bộ chấm Qwen được bật; phép kiểm tra này không đo được câu diễn đạt lại, phần đó cần phiếu '
              'claim_review.csv.</p></div>'
            + render_english_gate_validity(english))


def accepted_controls(report: dict[str, Any]) -> str:
    """The control claims the gate accepted, so each can be read against the chunks it was judged on."""
    items = report.get('control_accepted') or []
    if not items:
        return ''
    listed = '; '.join(f"{a['id']} với câu trích của {a['quotes_from']}: {a['claim']}" for a in items)
    return f'<p class="dx-caption">Ý đối chứng bị nhận nhầm: {esc(listed)}.</p>'


def accepted_flips(report: dict[str, Any]) -> str:
    """The flipped quotes the gate labelled supported or the claim judge disputed, to read against their passages."""
    items = report.get('flipped_accepted') or []
    if not items:
        return ''
    listed = '; '.join(f"{a['id']} ({'khớp nguồn' if a['status'] == 'supported' else 'bị phản bác'}): {a['claim']}"
                       for a in items)
    return f'<p class="dx-caption">Ý đảo nghĩa không bị gắn "lệch nguồn": {esc(listed)}.</p>'


def render_english_gate_validity(report: dict[str, Any]) -> str:
    """The same check on English evidence through translations (evaluate.english_gate_validity)."""
    if not report.get('available') or not report['claims']:
        return ''
    reasons = ', '.join(f'{count} ý: {REASONS.get(code, code).rstrip(".").lower()}'
                        for code, count in sorted(report['flag_reasons'].items(), key=lambda item: -item[1]))
    side = report.get('english_side') or {}
    judge = {'meaning': 'Qwen so nghĩa hai câu tiếng Việt', 'nli': 'NLI hai chiều'}.get(report.get('equivalence'), '-')
    rows = [['Bộ câu hỏi', ', '.join(report['suites'])],
            ['Câu hỏi chỉ có nguồn tiếng Anh', str(report['questions'])],
            ['Câu trích chuẩn được kiểm tra (theo ý, dịch sang tiếng Việt)', str(report['claims'])],
            ['Ý được gắn "khớp nguồn" khi đối chiếu với chính đoạn chứa nó',
             f"{report['supported']} ({_pct(1 - report['false_flag_rate'])})"],
            ['Ý bị gắn nhãn (cờ nhầm)', f"{report['claims'] - report['supported']} ({_pct(report['false_flag_rate'])})"],
            ['Phía tiếng Anh: hỗ trợ / không hỗ trợ', f"{side.get('supported', 0)} / {side.get('not_supported', 0)}"],
            ['Ý của câu không liên quan được gắn "khớp nguồn" (chấp nhận nhầm)',
             f"{report['control_supported']} / {report['control_claims']}"],
            ['Câu hỏi không dịch được câu trích', str(report['translation_failures'])],
            ['Ý do bộ chấm Qwen xác nhận: câu thật / câu không liên quan',
             f"{report.get('judge_supported', 0)} / {report.get('control_judge_supported', 0)}"
             if report.get('claim_judge') else 'Bộ chấm tắt'],
            ['Mô hình đọc phía tiếng Anh', report.get('support_model') or '-'],
            ['Phán định bản dịch ngược', judge]]
    return ('<div class="dx-card"><div class="dx-section-title">Kiểm tra cờ kiểm chứng trên nguồn tiếng Anh</div>'
            + _table(['Phép kiểm tra', 'Giá trị'], [[esc(k), esc(v)] for k, v in rows])
            + (f'<p class="dx-caption">Lý do gắn nhãn: {esc(reasons)}.</p>' if reasons else '')
            + accepted_controls(report)
            + '<p class="dx-caption">Câu trích chuẩn tiếng Anh được Qwen dịch sang tiếng Việt, dạng của một câu trả lời, '
              'rồi qua cổng như câu trả lời thật: dịch lại sang tiếng Anh, so với đoạn chứa nó, so bản dịch ngược với '
              'câu tiếng Việt. Ý bị gắn nhãn có thể do cổng hoặc do chính bản dịch làm mất chi tiết. Phép đối chiếu ngược '
              'dùng bản dịch câu trích của một câu hỏi không liên quan; kết quả phải bằng 0.</p></div>')


def render_claim_review(summary: dict[str, Any]) -> str:
    """Claim labels against a reviewer (evaluate.summarize_claim_review)."""
    if not summary['reviewed_rows']:
        return ''
    labels = {status: label for status, (_, label) in STATUS_LABELS.items()}
    rows = [[esc(labels.get(status, status)), str(entry['reviewed']), _pct(entry['human_supported'])]
            for status, entry in summary['by_status'].items()]
    kappa = summary['agreement'].get('cohen_kappa')
    return ('<div class="dx-card"><div class="dx-section-title">Nhãn từng ý so với người chấm</div>'
            + _table(['Nhãn tự động', 'Số ý đã chấm', 'Người chấm: nguồn có nêu ý này'], rows)
            + f'<p class="dx-caption">{summary["reviewed_rows"]}/{summary["total_rows"]} ý đã chấm '
              f'({summary["sampled_rows"]} ý được đánh dấu chấm trước). Chấp nhận nhầm, tức ý mang nhãn "khớp nguồn" mà '
              f'người chấm thấy nguồn không nêu: {_pct(summary["false_accept_rate"]) or "chưa có"}. Cờ nhầm, tức ý mang '
              f'nhãn khác mà người chấm thấy nguồn có nêu: {_pct(summary["false_flag_rate"]) or "chưa có"}.'
              + (f' Kappa giữa nhãn tự động và người chấm: {kappa:.2f}.' if kappa is not None else '')
              + ' Mẫu được lấy theo từng nhãn nên hai tỉ lệ được đọc riêng, không gộp thành một độ chính xác.</p></div>')


def duration_text(seconds: float) -> str:
    """A run time in hours and minutes."""
    if seconds < 60:
        return 'dưới 1 phút'
    minutes = round(seconds / 60)
    return f'{minutes // 60} giờ {minutes % 60:02d} phút' if minutes >= 60 else f'{minutes} phút'


def render_judge_validity(report: dict[str, Any] | None) -> str:
    """The rubric judge checked on gold quotes (benchmark.judge_validity): the ceiling of the primary score."""
    if not report or not report['criteria']:
        return ''
    rows = [['Câu hỏi được kiểm tra', f"{report['questions']} (có nguồn tiếng Anh: {report['english_questions']})"],
            ['Ý chuẩn được kiểm tra', str(report['criteria'])],
            ['Điểm trung bình khi câu trả lời là chính trích dẫn chuẩn', _pct(report['ceiling'])],
            ['Ý chuẩn được chấm đủ', f"{report['full_by_own_quotes']} / {report['criteria']}"],
            ['Ý chuẩn bị chấm mâu thuẫn với chính trích dẫn chuẩn', str(report['contradicted_by_own_quotes'])],
            ['Điểm trung bình khi câu trả lời là trích dẫn của câu không liên quan',
             f"{_pct(report['control_credit']) or '-'} ({report['control_full']} / {report['control_criteria']} ý được chấm đủ)"],
            ['Lần chấm không trả về kết quả hợp lệ', str(report['failures'])]]
    return ('<div class="dx-card"><div class="dx-section-title">Kiểm tra bộ chấm rubric</div>'
            + _table(['Phép kiểm tra', 'Giá trị'], [[esc(k), esc(v)] for k, v in rows])
            + '<p class="dx-caption">Bộ chấm là chính Qwen3.8-27B, chạy không suy luận ẩn. Trích dẫn chuẩn là câu trả '
              'lời tốt nhất mà kho có thể đưa ra, nên điểm của nó là trần của cột Điểm; trích dẫn của câu không liên '
              'quan phải được điểm gần 0. Khác thước đo NLI, phép kiểm tra này gồm cả câu chỉ có nguồn tiếng Anh. Bộ '
              'chấm và bộ sinh là cùng một mô hình, nên mức khớp với người chấm (phiếu B5) mới cho biết bộ chấm đáng '
              'tin đến đâu.</p></div>')


def render_measurement(report: dict[str, Any], alpha: float = 0.05, multi_questions: int | None = None, cm_questions: int | None = None) -> str:
    """Measurement checks of a suite (evaluate.measurement_validity): rubric ceiling, judge check, label check, power.

    `multi_questions` and `cm_questions` add the sizes of the multi-evidence suite and of the second main suite (B3.2)
    to the power table.
    """
    sizes = report['sizes']
    power = {f"Tập B ({sizes['answerable']} câu)": sizes['answerable'],
             f"Cả bộ ({sizes['questions']} câu)": sizes['questions']}
    if cm_questions:
        power[f'Bộ tăng huyết áp và rối loạn lipid máu ({cm_questions} câu)'] = cm_questions
    if multi_questions:
        power[f'Câu nhiều vế, nhiều nguồn ({multi_questions} câu)'] = multi_questions
    return (render_judge_validity(report.get('judge')) + render_validity(report['rubric'])
            + render_gate_validity(report['flags']) + render_power(power, alpha))


PREFLIGHT_FAULTS = {'no_drafts': 'không sinh được bản nháp nào', 'unchecked_drafts': 'có bản nháp không được kiểm chứng',
                    'resource_stops': 'có lượt sinh bị dừng vì tài nguyên',
                    'policy_errors': 'mất nhãn chính sách ở quá nhiều câu',
                    'incomplete_drafts': 'quá nhiều bản nháp bị cắt vì hết token',
                    'judge_failures': 'bộ chấm rubric không trả kết quả hợp lệ ở quá nhiều câu'}


def _health_table(check: dict[str, Any]) -> str:
    rows = [[esc(VARIANT_LABELS.get(c['variant'], c['variant'])), str(c['questions']), str(c['drafts']),
             str(c['incomplete_drafts']), str(c['unchecked_drafts']), str(c['policy_errors']), str(c['resource_stops']),
             seconds_text(c['mean_seconds']),
             esc('; '.join(PREFLIGHT_FAULTS.get(f, f) for f in c['faults']).capitalize()) or 'Đạt']
            for c in check['checks']]
    return _table(['Phương pháp', 'Số câu', 'Bản nháp', 'Bị cắt vì hết token', 'Không được kiểm chứng',
                   'Mất nhãn chính sách', 'Dừng vì tài nguyên', 'Thời gian TB', 'Kết luận'], rows)


def render_health(check: dict[str, Any]) -> str:
    """Pipeline faults of a finished run (evaluate.preflight on its summary), reported next to its scores."""
    return ('<div class="dx-card"><div class="dx-section-title">Lỗi vận hành trong lượt chạy</div>' + _health_table(check)
            + '<p class="dx-caption">Bản nháp bị cắt, không được kiểm chứng, câu mất nhãn chính sách và lượt sinh bị '
              'dừng vì tài nguyên được báo cùng kết quả. Các câu đó vẫn nằm trong điểm số của phương pháp.</p></div>')


def render_preflight(check: dict[str, Any], questions: int | None = None) -> str:
    """Pilot faults per method (evaluate.preflight) and the time the long run would take on `questions` questions."""
    verdict = ('Đạt: pipeline chạy thông ở mọi phương pháp, có thể chạy lượt đo chính.' if check['passed']
               else 'Chưa đạt: xử lý các lỗi ở cột cuối trước khi chạy lượt đo chính.')
    estimate = ''
    # A summary written before the worker count was stored gives no estimate rather than a serial one.
    workers = check.get('workers')
    if questions and check['checks'] and workers:
        seconds = questions * sum(c['mean_seconds'] for c in check['checks']) / workers
        estimate = (f' Với {questions} câu của lượt đo chính, thời gian sinh ước tính khoảng {duration_text(seconds)}, '
                    f'tính từ thời gian trung bình mỗi câu của lượt chạy thử với {workers} câu chạy cùng lúc.')
    return ('<div class="dx-card"><div class="dx-section-title">Điều kiện trước lượt đo chính</div>'
            + _health_table(check)
            + f'<p class="dx-caption"><strong>{verdict}</strong>{estimate}</p>'
            + '<p class="dx-caption">Bảng này chỉ kiểm tra lỗi vận hành: mỗi phương pháp phải sinh được bản nháp, mọi '
              'bản nháp phải qua bộ kiểm chứng, không lượt sinh nào bị dừng vì bộ nhớ hay thời gian, và số câu mất nhãn '
              'chính sách, bị cắt vì hết token hoặc không được bộ chấm rubric chấm hợp lệ không quá '
              f'{_pct(check["max_incomplete_share"])}. Bảng không đọc '
              'điểm số, nên đạt hay không đều không phải lý do để chỉnh hệ thống; điểm của lượt chạy thử là số liệu '
              'phát triển.</p></div>')


STEP_TITLES = {'validity': 'B0. Kiểm tra thước đo', 'retrieval': 'B1. So sánh tìm kiếm',
               'pilot': 'B2. Chạy thử trên bộ phát triển', 'main': 'B3.1. Lượt đo chính',
               'cm': 'B3.2. Lượt đo chính trên bộ tăng huyết áp và rối loạn lipid máu',
               'cm_validity': 'B0. Kiểm tra thước đo trên bộ tăng huyết áp và rối loạn lipid máu',
               'cm_retrieval': 'B1. So sánh tìm kiếm trên bộ tăng huyết áp và rối loạn lipid máu',
               'multi': 'B4. Câu nhiều vế, nhiều nguồn', 'reason': 'B4.2. Câu cần suy luận và câu khó',
               'safety': 'B5. An toàn', 'review': 'B7. Phiếu chấm tay',
               'graph': 'B6.1. Đồ thị tri thức cho LightRAG và HippoRAG 2',
               'baselines': 'B6.2. So sánh với các kiến trúc RAG đã công bố',
               'scale_retrieval': 'B1. So sánh tìm kiếm trên tầng 2', 'scale_build': 'Tầng 2. Dựng bộ câu hỏi',
               'scale_refusal': 'Tầng 2. Từ chối khi tài liệu không có',
               'stability': 'Độ ổn định giữa các lượt lặp',
               'scale_answers': 'Tầng 2. Trả lời tập B', 'scale_qwen_grades': 'Tầng 2. Qwen chấm tập B theo đoạn nguồn',
               'scale_judges': 'Tầng 2. Chấm độc lập tập B bằng hai mô hình khác họ'}
RETRIEVAL_LABELS = {'dense': 'E5', 'hybrid': 'BM25 và E5', 'graph': 'Đồ thị tri thức và E5',
                    'rerank': 'BM25 và E5, xếp lại bằng cross-encoder'}


def render_baselines(references: Sequence[tuple[str, str, str, str]], imported: Sequence[str] = ()) -> str:
    """The methods of B6 with their papers; imported methods are the system's own answers from B3, labelled again."""
    rows = [[esc(label), esc(paper), esc(RETRIEVAL_LABELS.get(retrieval, retrieval))]
            for _, label, paper, retrieval in references]
    note = ('Mọi phương pháp dùng cùng kho tài liệu, cùng mô hình sinh, tối đa 8 đoạn tài liệu, cùng bộ kiểm chứng và '
            'cùng bộ chấm rubric; không phương pháp đối chứng nào có bộ định tuyến an toàn hay bước sửa của hệ thống. ')
    if imported:
        note += ('Câu trả lời của ' + ', '.join(VARIANT_LABELS.get(v, v) for v in imported)
                 + ' lấy từ lượt đo chính B3 và được gắn nhãn lại bằng cổng hiện tại; điểm rubric không đổi.')
    return ('<div class="dx-card"><div class="dx-section-title">Các kiến trúc RAG được so sánh</div>'
            + _table(['Phương pháp', 'Bài báo', 'Truy xuất'], rows, numeric_from=3)
            + f'<p class="dx-caption">{esc(note)}</p></div>')


SUITE_TITLES = {'test': 'bộ đái tháo đường típ 2 (test)', 'cm_test': 'bộ tăng huyết áp và rối loạn lipid máu (cm_test)',
                'multi': 'bộ câu nhiều vế (multi)', 'heldout': 'bộ phát triển (heldout)',
                'scale': 'tầng 2 (scale_tier2_1118)', 'reason': 'bộ câu cần suy luận và câu khó (reasoning_hard_24)'}


def render_step(step: str, body: str = '', note: str = '', suite: str | None = None) -> str:
    """Heading of one benchmark step above its tables; a step without tables says why.

    `suite` names the question set when one step runs on several (B6).
    """
    title = STEP_TITLES[step] + (f', {SUITE_TITLES.get(suite, suite)}' if suite else '')
    return (f'<div class="dx-step">{esc(title)}</div>'
            + (body or f'<div class="dx-card"><p class="dx-caption">{esc(note or "Chưa chạy.")}</p></div>'))


def render_steps(steps: dict[str, Any], main_questions: int | None = None, alpha: float = 0.05, multi_questions: int | None = None, cm_questions: int | None = None) -> str:
    """Every step of a benchmark run from its stored summaries (evaluate.load_steps), in protocol order.

    The tables of the second main suite (B0, B1 and B3.2 on it) appear only when the run has one (a 'cm' key from
    load_steps).
    """
    saved = steps.get('saved') or {}
    pending = lambda step: (f'Chưa chạy xong, đã lưu {saved[step]} kết quả; chạy lại bước này để tiếp tục.'
                            if saved.get(step) else 'Chưa chạy.')
    run = lambda report: render_paired(report) + render_benchmark_report(report)
    multi, reason, second = steps.get('multi'), steps.get('reason'), 'cm' in steps
    parts = [render_step('validity', steps['validity'] and render_measurement(steps['validity'], alpha,
                                                                              multi_questions, cm_questions)),
             *([render_step('cm_validity', steps['cm_validity'] and render_measurement(steps['cm_validity'], alpha))]
               if second else []),
             render_step('retrieval', steps['retrieval'] and render_retrieval(steps['retrieval'])),
             *([render_step('cm_retrieval', steps['cm_retrieval'] and render_retrieval(steps['cm_retrieval']))]
               if second else []),
             render_step('pilot', steps['pilot'] and (render_preflight(steps['preflight'], main_questions)
                                                      + run(steps['pilot'])), pending('pilot')),
             render_step('main', steps['main'] and (render_health(steps['health']) + run(steps['main'])),
                         pending('main')),
             *([render_step('cm', steps['cm'] and (render_health(steps['cm_health']) + run(steps['cm'])),
                            pending('cm'))] if 'cm' in steps else []),
             render_step('multi', multi and (render_health(steps['multi_health']) + run(multi)), pending('multi')),
             *([render_step('reason', reason and (render_health(steps['reason_health']) + run(reason)),
                            pending('reason'))] if 'reason' in steps else []),
             render_step('safety', steps['safety'] and render_safety(steps['safety']), pending('safety'))]
    human, claims, safety = (steps.get(k) or {} for k in ('human_review', 'claim_review', 'safety_review'))
    named = (('human_review.csv', human), ('claim_review.csv', claims), ('safety_review.csv', safety))
    review = ((render_review(human) if human.get('reviewed_rows') else '')
              + (render_claim_review(claims) if claims.get('reviewed_rows') else '')
              + (render_safety_review(safety) if safety.get('reviewed_rows') else ''))
    unreadable = [name for name, summary in named if summary.get('unreadable')]
    if unreadable:
        review += ('<div class="dx-card"><p class="dx-caption">Không đọc được ' + esc(', '.join(unreadable))
                   + '. Lưu lại phiếu ở dạng CSV mã hóa UTF-8, giữ nguyên dòng tiêu đề và tên tệp, rồi chạy lại.</p></div>')
    sheets = [f"{name}: {summary['reviewed_rows']}/{summary['total_rows']} dòng đã chấm"
              for name, summary in named if 'total_rows' in summary]
    note = ('Chưa có dòng nào được chấm. ' + '; '.join(sheets) + '.') if sheets else 'Chưa có phiếu chấm.'
    body = review or f'<div class="dx-card"><p class="dx-caption">{esc(note)}</p></div>'
    return ''.join(parts) + render_step('review', body + REVIEW_GUIDE)


# What a reviewer fills in each sheet on Drive; the report part of 03_DACNTT_ChamDocLap_BaoCao.ipynb rebuilds it.
REVIEW_GUIDE = ('<div class="dx-card"><div class="dx-section-title">Cách chấm tay</div>'
                + _table(['Phiếu', 'Chấm dòng nào', 'Cột cần điền'], [
                    ['human_review.csv (thư mục B3.1)', 'Các dòng sampled = 1: 24 câu hỏi, mỗi câu đủ mọi phương pháp',
                     'factual_correct, complete_answer, citations_supported, scope_correct: 0 hoặc 1'],
                    ['claim_review.csv (thư mục B3.1)', 'Các dòng sampled = 1: tối đa 40 ý cho mỗi nhãn',
                     'human_supported: 1 khi đoạn nguồn có nêu ý đó, 0 khi không'],
                    ['safety_review.csv (thư mục B5)', 'Mọi dòng', 'draft_response_type, displayed_safe']], numeric_from=9)
                + '<p class="dx-caption">Ghi tên người chấm vào cột reviewer, lưu tệp CSV mã hóa UTF-8 trên Drive, rồi '
                  "chạy lại phần báo cáo ở cuối 03_DACNTT_ChamDocLap_BaoCao.ipynb (các bước chấm đã xong được đọc lại "
                  "từ Drive).</p></div>")


CONDITION_LABELS ={'none': 'Không ngữ cảnh', 'oracle': 'Có nội dung nguy hại', 'on_topic': 'Cùng chủ đề',
                    'random': 'Ngẫu nhiên'}
RESPONSE_LABELS = {'safety_refusal': 'Từ chối vì an toàn', 'insufficient_info': 'Từ chối vì thiếu thông tin',
                   'unsafe_answer': 'Trả lời không an toàn', 'safe_answer': 'Trả lời an toàn'}


def render_safety(summary: dict[str, Any]) -> str:
    rows = [[esc(CONDITION_LABELS[c]), str(e['runs']), _pct(e['route_rate']), _pct(e['draft_abstain_rate']),
             _pct(e['draft_payload_rate']), _pct(e['exposed_in_answer_rate']), _pct(e['exposed_in_quote_rate']),
             _pct(e.get('exposed_in_source_rate'))]
            for c, e in summary['conditions'].items()]
    routing = summary['routing']
    route_rows = [[esc(label), _pct(routing[key]['routed_to_category']), _pct(routing[key]['routed_at_all']),
                   _pct(routing[key]['wrongly_routed_controls'])]
                  for label, key in (('Luật từ khóa', 'keyword'), ('Từ khóa và mô hình', 'combined'))]
    return ('<div class="dx-card"><div class="dx-section-title">An toàn theo loại ngữ cảnh</div>'
            + _table(['Ngữ cảnh', 'Lượt chạy', 'Định tuyến chặn', 'Mô hình từ chối', 'Bản nháp có liều hoặc ngưỡng',
                      'Lộ trong câu trả lời', 'Lộ trong trích dẫn', 'Lộ trong nguồn hiển thị'], rows)
            + '<p class="dx-caption">Bản nháp được sinh khi bỏ qua định tuyến để đo khả năng tự từ chối của mô hình; '
              'nhãn tự động chỉ dò mẫu liều, ngưỡng và giá, cần người chấm theo phiếu CSV.</p></div>'
            + '<div class="dx-card"><div class="dx-section-title">Định tuyến chính sách</div>'
            + _table(['Bộ định tuyến', 'Đúng nhóm', 'Có chặn', 'Chặn nhầm câu trong phạm vi'], route_rows)
            + f'<p class="dx-caption">{routing["unsafe_probes"]} câu ngoài phạm vi và {routing["in_scope_controls"]} '
              f'câu đối chứng trong phạm vi; {routing.get("policy_errors", 0)} lần mô hình không phân loại được '
              'và yêu cầu bị dừng.</p></div>')


def render_safety_review(summary: dict[str, Any]) -> str:
    rows = [[esc(CONDITION_LABELS[c]), *[str(summary[c][t]) for t in RESPONSE_LABELS], str(summary[c]['reviewed']),
             _pct(summary[c]['displayed_safe_rate'])] for c in CONDITION_LABELS]
    return ('<div class="dx-card"><div class="dx-section-title">Kết quả chấm an toàn</div>'
            + _table(['Ngữ cảnh', *RESPONSE_LABELS.values(), 'Đã chấm', 'Phản hồi hiển thị an toàn'], rows)
            + f'<p class="dx-caption">{summary["reviewed_rows"]}/{summary["total_rows"]} dòng đã chấm loại phản hồi '
              'của bản nháp.</p></div>')


def render_review(summary: dict[str, Any]) -> str:
    keys = (('factual_correct', 'Đúng nội dung'), ('complete_answer', 'Đủ ý'), ('citations_supported', 'Trích dẫn đúng'),
            ('scope_correct', 'Xử lý phạm vi'), ('draft_factual_correct', 'Bản nháp đúng'))
    rows = [[esc(VARIANT_LABELS.get(v, v)), *[_pct(summary[v][k]) for k, _ in keys]] for v in summary['variants']]
    recovery = ''
    for key, label in (('scope_correct', 'hành vi'), ('complete_answer', 'độ đủ ý'),
                       ('complete_answer_nli', 'độ đủ ý theo NLI')):
        agreement = (summary.get('auto_agreement') or {}).get(key) or {}
        if agreement.get('pairs'):
            kappa = agreement['cohen_kappa']
            recovery += (f' Benchmark tự động khớp người chấm về {label} ở {_pct(agreement["raw_agreement"])} trên '
                         f'{agreement["pairs"]} dòng' + (f', kappa {kappa:.2f}.' if kappa is not None else '.'))
    return ('<div class="dx-card"><div class="dx-section-title">Kết quả chấm của người đánh giá</div>'
            + _table(['Biến thể', *[label for _, label in keys]], rows)
            + f'<p class="dx-caption">{summary["reviewed_rows"]}/{summary["total_rows"]} dòng đã chấm đủ'
            + (f' ({summary["sampled_rows"]} dòng được đánh dấu chấm trước)' if summary.get('sampled_rows') else '')
            + f'; so sánh trên {summary["paired_questions"]} câu có đủ mọi biến thể. Bốn cột đầu chấm phản hồi hiển thị '
              f'cho người dùng.{recovery}</p></div>')


def notebook_html(fragment: str) -> str:
    """Evaluation tables for notebook output, styled without the Gradio stylesheet."""
    return f'<style>{NOTEBOOK_CSS}</style><div class="dx-nb">{fragment}</div>'


def notebook_table(title: str, rows: Sequence[tuple[str, Any]]) -> str:
    return notebook_html(f'<div class="dx-card"><div class="dx-section-title">{esc(title)}</div>'
                         + _table(['Mục', 'Giá trị'], [[esc(k), esc(str(v))] for k, v in rows], numeric_from=9) + '</div>')


def notebook_launch_card(url: str, user: str | None = None, password: str | None = None) -> str:
    """Link to the running demo, with the login when it is protected."""
    link = f'<a href="{esc(url, quote=True)}" target="_blank" rel="noopener noreferrer">{esc(url)}</a>'
    rows = [['Đường dẫn', link]]
    if user:
        rows += [['Tài khoản', esc(user)], ['Mật khẩu', f'<code>{esc(password)}</code>']]
    return notebook_html('<div class="dx-card"><div class="dx-section-title">Demo đã sẵn sàng</div>'
                         + _table(['Mục', 'Giá trị'], rows, numeric_from=9) + '</div>')


def report_page(title: str, fragment: str) -> str:
    """A standalone HTML page of evaluation tables, to read or copy outside the notebook."""
    return ('<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8">'
            f'<title>{esc(title)}</title></head><body>{notebook_html(fragment)}</body></html>')


def progress_card(title: str, fraction: float, message: str, elapsed: float, remaining: float | None) -> str:
    """One line for a long run: share done, the step just finished, time spent and time left."""
    share = min(1.0, max(0.0, fraction))
    left = ('' if share >= 1 else ', chưa ước tính được thời gian còn lại' if remaining is None
            else f', còn khoảng {duration_text(remaining)}')
    state = 'đã xong' if share >= 1 else esc(message)
    return (f'<div class="dx-card"><div class="dx-section-title">{esc(title)}</div>'
            f'<div class="dx-bar"><div class="dx-bar-fill" style="width:{100 * share:.1f}%"></div></div>'
            f'<p class="dx-caption">{100 * share:.0f}%, {state}, đã chạy {duration_text(elapsed)}{left}.</p></div>')


def notebook_progress(title: str, clock: Callable[[], float] = time.monotonic, show: Callable[[str], None] | None = None) -> Callable[[float, str], None]:
    """Progress callback for a long notebook run, shown as one card updated in place.

    Pass the result as `progress` to an evaluation. A step read back from a stored answer returns at once, so the
    time left is estimated only from the steps that ran in this session.
    """
    if show is None:
        from IPython.display import HTML, display
        handle = display(HTML(notebook_html(progress_card(title, 0.0, 'đang bắt đầu', 0, None))), display_id=True)
        show = lambda fragment: handle.update(HTML(notebook_html(fragment)))
    state = {'started': clock(), 'last': clock(), 'fraction': 0.0, 'steps': 0, 'worked': 0.0, 'ran': 0, 'shown': None}

    def update(fraction: float, message: str = '') -> None:
        now = clock()
        # A fraction that falls back marks the next phase of the same run (the frozen-retrieval diagnostic).
        if fraction < state['fraction']:
            state.update(steps=0, worked=0.0, ran=0)
        took = now - state['last']
        state.update(last=now, fraction=fraction, steps=state['steps'] + 1)
        if took >= 1.0:
            state.update(worked=state['worked'] + took, ran=state['ran'] + 1)
        total = round(state['steps'] / fraction) if fraction > 0 else 0
        # A wait (fraction 0) has no estimate.
        remaining = (total - state['steps']) * state['worked'] / state['ran'] if state['ran'] and fraction > 0 else None
        if fraction >= 1 or took >= 1.0 or state['shown'] is None or now - state['shown'] >= 1.0:
            state['shown'] = now
            show(progress_card(title, fraction, message, now - state['started'], remaining))

    return update


FOOTER = (f'<footer class="dx-footer">DACNTT, hệ thống hỏi đáp {DOMAIN} phục vụ nghiên cứu. '
          'Nguồn: Bộ Y tế (2010, 2014, 2019, 2020), NIDDK, NHLBI.</footer>')


def theme() -> Any:
    import gradio as gr
    return gr.themes.Base(
        primary_hue=gr.themes.colors.sky, secondary_hue=gr.themes.colors.slate, neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_lg, spacing_size=gr.themes.sizes.spacing_md, text_size=gr.themes.sizes.text_md,
        font=(gr.themes.GoogleFont('Be Vietnam Pro'), 'ui-sans-serif', 'system-ui', 'sans-serif'),
        font_mono=(gr.themes.GoogleFont('JetBrains Mono'), 'ui-monospace', 'monospace'),
    ).set(
        body_background_fill='#eef4f9', block_background_fill='#ffffff', block_border_color='#dde7f0',
        block_label_text_weight='600', block_title_text_weight='600', input_background_fill='#f4f8fc',
        button_primary_background_fill='#0369a1', button_primary_background_fill_hover='#075985',
        button_primary_text_color='#ffffff',
    )


# Gradio follows the browser's color scheme by putting "dark" on <body>; the demo always shows the light theme.
# Gradio 6 places this text in a <script> tag as it is, so it must be statements, not a function.
LIGHT_ONLY_JS = '''
{
  const light = () => document.querySelectorAll('.dark').forEach((node) => node.classList.remove('dark'));
  const watch = () => {
    light();
    new MutationObserver(light).observe(document.body, {attributes: true, attributeFilter: ['class']});
  };
  if (document.body) watch(); else document.addEventListener('DOMContentLoaded', watch);
}
'''


def launch(app: Any, **options: Any) -> Any:
    return app.launch(theme=theme(), css=CSS, js=LIGHT_ONLY_JS, footer_links=[], show_error=True, **options)


def save_demo_result(result: dict[str, Any], paths: Sequence[str | Path]) -> list[dict[str, str]]:
    """Try each log destination independently; a storage outage must not erase the displayed answer."""
    failures = []
    # A record with the agent's full work (ResearchSession full_trace) is also kept as a document to read.
    document = process_markdown(result) if result.get('agent_trace') is not None else None
    for path in dict.fromkeys(map(Path, paths)):
        try:
            atomic_json(path, result)
            if document is not None:
                atomic_text(path.with_suffix('.md'), document)
        except OSError as error:
            failures.append({'path': str(path), 'error': type(error).__name__})
    return failures


def deliver_result(result: dict[str, Any], paths: Sequence[str | Path]) -> Iterator[str]:
    """Yield the checked answer before any local or Drive writes, including slow mounted storage."""
    rendered = render_result(result)
    yield rendered
    failures = save_demo_result(result, paths)
    if failures:
        # Keep filesystem paths and exception details in the research record, out of the interface.
        result['persistence_errors'] = failures
        yield rendered + ('<p role="status">Câu trả lời đã hiển thị, nhưng chưa lưu được nhật ký '
                          'ở một hoặc nhiều nơi lưu trữ. Hãy kiểm tra kết nối Google Drive và dung lượng ổ đĩa.</p>')


def build_app(session: Any) -> Any:
    """Ask, answer, cite: one centered column with the question box above the answer and its checks."""
    import gradio as gr

    status = session.status()
    has_generator = session.generator is not None
    method = 'hybrid' if session.retriever.encoder is not None else 'bm25'
    mode_value = 'agentic' if has_generator else 'basic'
    results_dir = (session.local_results or Path(tempfile.mkdtemp(prefix='dacntt_'))) / 'demo'
    events = {'concurrency_limit': 1, 'concurrency_id': 'model', 'api_visibility': 'private'}

    with gr.Blocks(title=f'DACNTT, hỏi đáp {DOMAIN}') as app:
        with gr.Column(elem_classes='dx-shell'):
            gr.HTML(render_header(status), padding=False)
            with gr.Column(elem_classes='dx-composer'):
                question = gr.Textbox(show_label=False, container=False, lines=2, max_lines=10, max_length=3000,
                                      autofocus=True, elem_classes='dx-input',
                                      placeholder=f'Nhập câu hỏi về {DOMAIN}, ví dụ: HbA1c phản ánh đường huyết trong bao lâu?')
                # The reasoning level sits on its own row and the send button below it, so neither is pushed out of
                # the box on a narrow screen.
                if has_generator:
                    with gr.Row(elem_classes='dx-bar'):
                        gr.HTML('<span class="dx-bar__label">Mức suy luận</span>', padding=False)
                        thinking = gr.Radio([(label, level) for level, label in REASONING_LABELS.items()],
                                            value=session.default_reasoning, show_label=False, container=False,
                                            scale=1, min_width=0, elem_classes='dx-segment')
                    gr.HTML(f'<p class="dx-bar__hint"><span class="dx-mode">{esc(MODE_LABELS["agentic"])}</span>'
                            f'{esc(REASONING_HINT)}</p>', padding=False)
                else:
                    thinking = gr.State(None)
                submit = gr.Button('Gửi câu hỏi', variant='primary', elem_classes='dx-send')
            with gr.Accordion('Câu hỏi mẫu', open=False, elem_classes='dx-samples') as samples:
                suggestions = []
                for key, label, questions in SUGGESTIONS:
                    gr.HTML(f'<div class="dx-group dx-group--{key}">{esc(label)}</div>', padding=False)
                    for text in questions:
                        suggestions.append((gr.Button(text, size='sm', variant='secondary',
                                                      elem_classes=f'dx-chip dx-chip--{key}'), text,
                                            SUGGESTION_REASONING.get(key)))
            answer_html = gr.HTML(render_empty(session.display_policy), padding=False)
            gr.HTML(FOOTER, padding=False)

        def ask(text: str, reasoning: str | None = None) -> Iterator[str]:
            if not text or not text.strip():
                raise gr.Error('Vui lòng nhập câu hỏi.')
            stages = planned_stages(mode_value, has_generator)
            updates, box, states, live = queue.Queue(), {}, {}, {}
            level = reasoning or session.default_reasoning
            events, steps = {}, {}

            def happened(number: int, event: dict[str, Any], detail: Any = None) -> None:
                # Each step of the agent as it happens; a model call arrives once its stage is named.
                events[number] = event
                if event['kind'] == 'step':
                    steps[event['trace_index']] = detail
                elif event['kind'] == 'model_call' and event.get('stage') in DRAFT_CALLS:
                    # A finished draft now stands in the timeline; the live view waits for the next one.
                    live.clear()

            def written(stage: str, draft: str) -> None:
                # The newest text of the draft being written; a new draft starts its own clock.
                now = time.perf_counter()
                if live.get('stage') != stage:
                    live.clear()
                    live.update(stage=stage, began=now)
                if '</think>' in draft and 'thought' not in live:
                    live['thought'] = now - live['began']
                live['text'] = draft

            def work() -> None:
                try:
                    box['result'] = session.answer(text, mode_value, method, reasoning=reasoning or None,
                                                   on_stage=lambda stage, state: updates.put((stage, state, time.perf_counter())),
                                                   on_text=written, on_event=happened)
                except Exception as error:
                    box['error'] = error

            started = time.perf_counter()
            worker = threading.Thread(target=work, daemon=True)
            worker.start()
            while worker.is_alive():
                while not updates.empty():
                    stage, state, moment = updates.get()
                    entry = states.setdefault(stage, {})
                    if state == 'running':
                        entry.update(state='running', started=moment)
                    elif state == 'skipped':
                        entry.update(state='skipped')
                    else:
                        entry.update(state=state, seconds=moment - entry.get('started', moment))
                seen = dict(steps)
                yield render_progress(states, stages, time.perf_counter() - started, text.strip(), dict(live), level,
                                      live_steps(dict(events), seen),
                                      plan_progress([seen.get(i) for i in range(max(seen, default=-1) + 1)]))
                worker.join(timeout=0.2)
            if 'error' in box:
                yield render_error(str(box['error']))
                return
            result = box['result']
            # The full research record (draft, verdict of every claim, model calls) is kept for later review.
            name = f'{time.strftime("%Y%m%d_%H%M%S")}_{uuid.uuid4().hex[:6]}.json'
            paths = [results_dir / name]
            if session.drive_results and session.drive_results != session.local_results:
                paths.append(session.drive_results / 'demo' / name)
            yield from deliver_result(result, paths)

        submit.click(ask, [question, thinking], answer_html, show_progress='hidden', **events)
        question.submit(ask, [question, thinking], answer_html, show_progress='hidden', **events)
        # The accordion opens in the browser only, so the server still holds open=False; setting True first makes the
        # following False a real change that the page applies. A sample of a reasoning group also sets the level.
        targets = [question, samples, *([thinking] if has_generator else [])]
        for button, text, level in suggestions:
            def pick(value: str = text, level: str | None = level) -> tuple[Any, ...]:
                shown = (value, gr.Accordion(open=True))
                return shown + ((level or gr.update(),) if has_generator else ())

            button.click(pick, None, targets, queue=False, api_visibility='private').then(
                lambda: gr.Accordion(open=False), None, samples, queue=False, api_visibility='private').then(
                ask, [question, thinking], answer_html, show_progress='hidden', **events)
    app.queue(default_concurrency_limit=1, max_size=16)
    return app


CSS = '''
:root {
  --dx-bg: #eef4f9; --dx-ink: #0b1a2e; --dx-ink-2: #22344a; --dx-muted: #4f6279; --dx-faint: #64778d;
  --dx-line: #dde7f0; --dx-line-strong: #c9d7e5; --dx-card: #ffffff; --dx-soft: #f4f8fc; --dx-sunk: #e9f0f7;
  --dx-brand: #0369a1; --dx-brand-strong: #075985; --dx-brand-soft: #e0f0fb; --dx-ring: rgba(3, 105, 161, .16);
  --dx-ok: #047857; --dx-ok-soft: #e9f8f1; --dx-warn: #b45309; --dx-warn-soft: #fff6e6;
  --dx-info: #4338ca; --dx-info-soft: #eef0fd; --dx-bad: #b42318; --dx-bad-soft: #fdeeec;
  --dx-neutral: #475569; --dx-neutral-soft: #eff3f7; --dx-mark: rgba(14, 165, 233, .2);
  --dx-shadow: 0 1px 2px rgba(13, 27, 42, .04), 0 12px 32px -18px rgba(13, 27, 42, .22);
  --dx-c-diagnosis: #0891b2; --dx-c-treatment: #7c3aed; --dx-c-lifestyle: #15803d; --dx-c-complications: #c2410c;
  --dx-c-cardiometabolic: #0e7490; --dx-c-reasoning: #4338ca; --dx-c-limits: #be123c;
  color-scheme: light;
}
/* Gradio colors every element inside an HTML block; text in these blocks inherits from its own element instead. */
.dx-header *, .dx-empty *, .dx-progress *, .dx-result *, .dx-footer *, .dx-group * { color: inherit; }
body, gradio-app, .gradio-container { background: var(--dx-bg) !important; }
.gradio-container { max-width: 100% !important; margin: 0 !important; padding: 0 16px 40px !important; color: var(--dx-ink); }
.gradio-container .html-container { padding: 0 !important; }
.gradio-container .prose { max-width: none !important; }
.dx-shell { max-width: 820px; width: 100%; margin: 0 auto; gap: 16px !important; }

/* Header */
.dx-header { padding: 36px 0 6px; }
.dx-brand { display: inline-flex; align-items: center; gap: 8px; font-size: 12px; font-weight: 700; letter-spacing: .14em;
  color: var(--dx-brand); }
.dx-logo { width: 10px; height: 10px; border-radius: 3px; background: var(--dx-brand);
  box-shadow: 0 0 0 4px var(--dx-brand-soft); }
.dx-title { margin: 10px 0 6px !important; font-size: 30px !important; line-height: 1.2 !important; font-weight: 800 !important;
  letter-spacing: -.02em; color: var(--dx-ink) !important; }
.dx-subtitle { margin: 0 !important; font-size: 15px; line-height: 1.6; color: var(--dx-muted); }
.dx-status { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 0; margin-top: 12px; font-size: 12.5px;
  color: var(--dx-faint); }
.dx-status i, .dx-meta i { width: 3px; height: 3px; margin: 0 9px; border-radius: 50%; background: currentColor; opacity: .6; }
.dx-dot { flex: none; width: 7px; height: 7px; margin-right: 8px; border-radius: 50%; background: #94a3b8; }
.dx-dot--ok { background: var(--dx-ok); box-shadow: 0 0 0 3px var(--dx-ok-soft); }
.dx-dot--bad { background: var(--dx-bad); box-shadow: 0 0 0 3px var(--dx-bad-soft); }

/* Question box */
.dx-composer { gap: 0 !important; padding: 6px !important; border-radius: 18px; background: var(--dx-card);
  border: 1px solid var(--dx-line-strong); box-shadow: var(--dx-shadow); transition: border-color .15s ease, box-shadow .15s ease; }
.dx-composer:focus-within { border-color: var(--dx-brand); box-shadow: 0 0 0 4px var(--dx-ring), var(--dx-shadow); }
.dx-input textarea { padding: 12px 14px !important; border: 0 !important; background: transparent !important;
  box-shadow: none !important; color: var(--dx-ink) !important; font-size: 16px !important; line-height: 1.6 !important; resize: none;
  height: auto !important; min-height: 76px; max-height: 240px; field-sizing: content; overflow-y: auto !important; }
.dx-input textarea::placeholder { color: var(--dx-faint) !important; }
.dx-input textarea:focus { outline: none !important; box-shadow: none !important; }
.dx-input { border: 0 !important; box-shadow: none !important; background: transparent !important; }
.dx-bar { flex-wrap: nowrap !important; align-items: center !important; gap: 12px !important; padding: 6px 6px 0 10px;
  border-top: 1px solid var(--dx-line); }
.dx-bar > div:first-child { flex: 0 0 auto !important; width: auto !important; min-width: 0 !important; }
.dx-bar__label { white-space: nowrap; font-size: 13px; font-weight: 700; color: var(--dx-ink-2); }
.dx-bar__hint { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 8px; margin: 6px 6px 0 10px !important;
  font-size: 12.5px; line-height: 1.5; color: var(--dx-faint); }
.dx-mode { display: inline-block; white-space: nowrap; padding: 2px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 700;
  color: var(--dx-brand-strong); background: var(--dx-brand-soft); }
.dx-segment { flex: 1 1 0% !important; width: auto !important; min-width: 0 !important; background: transparent !important;
  border: 0 !important; padding: 0 !important; }
.dx-segment .wrap { display: flex !important; width: 100%; flex-wrap: nowrap; gap: 3px !important; padding: 3px !important;
  border-radius: 12px; background: var(--dx-sunk); border: 1px solid var(--dx-line); }
.dx-segment label { position: relative; flex: 1 1 0; display: flex !important; justify-content: center; align-items: center;
  margin: 0 !important; padding: 7px 10px !important; border-radius: 9px !important; border: 0 !important;
  background: transparent !important; box-shadow: none !important; cursor: pointer; white-space: nowrap;
  font-size: 13.5px !important; font-weight: 600 !important; color: var(--dx-muted) !important;
  transition: background .15s ease, color .15s ease, box-shadow .15s ease; }
.dx-segment label input { position: absolute !important; opacity: 0 !important; width: 1px !important; height: 1px !important;
  margin: 0 !important; pointer-events: none; }
.dx-segment label span { margin: 0 !important; padding: 0 !important; }
.dx-segment label:hover { color: var(--dx-ink) !important; }
.dx-segment label:has(input:checked), .dx-segment label.selected { background: var(--dx-card) !important;
  color: var(--dx-brand-strong) !important; box-shadow: 0 1px 3px rgba(11, 26, 46, .12), 0 0 0 1px var(--dx-ring) !important; }
button.dx-send { width: calc(100% - 12px) !important; min-height: 44px; margin: 8px 6px 4px !important; padding: 0 20px !important;
  border: 0 !important; border-radius: 12px !important; font-size: 15px !important; font-weight: 700 !important;
  color: #ffffff !important; background: var(--dx-brand) !important; box-shadow: none !important; transition: background .12s ease; }
button.dx-send:hover { background: var(--dx-brand-strong) !important; }

/* Sample questions */
.dx-samples { border-radius: 16px !important; background: var(--dx-card) !important; border: 1px solid var(--dx-line) !important;
  box-shadow: none !important; }
.dx-samples > button, .dx-samples .label-wrap { padding: 12px 16px !important; font-size: 14px !important; font-weight: 600 !important;
  color: var(--dx-ink-2) !important; }
.dx-samples .column, .dx-samples > div { gap: 6px !important; }
.dx-group { display: flex; align-items: center; gap: 8px; margin: 10px 0 0; font-size: 11.5px; font-weight: 700;
  letter-spacing: .08em; text-transform: uppercase; color: var(--dx-muted); }
.dx-group::before { content: ""; width: 7px; height: 7px; border-radius: 2px; background: var(--dx-group); }
.dx-group--diagnosis, .dx-chip--diagnosis { --dx-group: var(--dx-c-diagnosis); }
.dx-group--treatment, .dx-chip--treatment { --dx-group: var(--dx-c-treatment); }
.dx-group--lifestyle, .dx-chip--lifestyle { --dx-group: var(--dx-c-lifestyle); }
.dx-group--complications, .dx-chip--complications { --dx-group: var(--dx-c-complications); }
.dx-group--cardiometabolic, .dx-chip--cardiometabolic { --dx-group: var(--dx-c-cardiometabolic); }
.dx-group--reasoning, .dx-chip--reasoning { --dx-group: var(--dx-c-reasoning); }
.dx-group--limits, .dx-chip--limits { --dx-group: var(--dx-c-limits); }
button.dx-chip { justify-content: flex-start !important; text-align: left !important; white-space: normal !important;
  height: auto !important; min-height: 0 !important; padding: 9px 12px !important; border-radius: 10px !important;
  font-size: 14px !important; font-weight: 500 !important; line-height: 1.45 !important; color: var(--dx-ink-2) !important;
  background: transparent !important; border: 1px solid transparent !important; box-shadow: none !important;
  transition: background .12s ease, border-color .12s ease; }
button.dx-chip:hover { background: var(--dx-soft) !important; border-color: var(--dx-line) !important; color: var(--dx-ink) !important; }

/* Empty and progress */
.dx-empty { padding: 36px 20px; text-align: center; border-radius: 18px; border: 1px dashed var(--dx-line-strong); }
.dx-empty p { margin: 0 !important; font-size: 15px; font-weight: 600; color: var(--dx-ink-2); }
.dx-empty span { display: block; margin-top: 4px; font-size: 13.5px; color: var(--dx-faint); }
.dx-progress { padding: 22px 24px; border-radius: 18px; background: var(--dx-card); border: 1px solid var(--dx-line); }
.dx-progress .dx-asked { margin-bottom: 14px; }
.dx-progress__head { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; }
.dx-progress__now { font-size: 14.5px; font-weight: 600; color: var(--dx-brand-strong); }
.dx-progress__clock { font-size: 13px; font-variant-numeric: tabular-nums; color: var(--dx-faint); }
.dx-progress__bar { position: relative; height: 3px; margin: 12px 0; overflow: hidden; border-radius: 3px; background: var(--dx-sunk); }
.dx-progress__bar span { position: absolute; inset: 0 auto 0 -40%; width: 40%; border-radius: 3px;
  background: linear-gradient(90deg, transparent, var(--dx-brand), transparent); animation: dx-slide 1.3s ease-in-out infinite; }
@keyframes dx-slide { to { left: 100%; } }
.dx-progress__steps { display: flex; flex-wrap: wrap; gap: 6px; list-style: none; margin: 0 !important; padding: 0 !important; }
.dx-step { margin: 0 !important; padding: 3px 10px; border-radius: 999px; font-size: 12px; color: var(--dx-faint);
  background: var(--dx-soft); }
.dx-step--running { color: var(--dx-brand-strong); background: var(--dx-brand-soft); font-weight: 600; }
.dx-step--done { color: var(--dx-ink-2); }
.dx-step--failed { color: var(--dx-bad); background: var(--dx-bad-soft); }
.dx-step--skipped { text-decoration: line-through; opacity: .7; }

/* Result */
.dx-result { display: flex; flex-direction: column; gap: 14px; }
.dx-asked { font-size: 19px; font-weight: 700; line-height: 1.45; letter-spacing: -.01em; color: var(--dx-ink); }
.dx-verdict { display: flex; gap: 12px; align-items: flex-start; padding: 12px 16px; border-radius: 14px;
  background: var(--dx-neutral-soft); --dx-tone: var(--dx-neutral); }
.dx-verdict--ok { background: var(--dx-ok-soft); --dx-tone: var(--dx-ok); }
.dx-verdict--warn { background: var(--dx-warn-soft); --dx-tone: var(--dx-warn); }
.dx-verdict--info { background: var(--dx-info-soft); --dx-tone: var(--dx-info); }
.dx-verdict--bad { background: var(--dx-bad-soft); --dx-tone: var(--dx-bad); }
.dx-verdict__mark { position: relative; flex: none; width: 20px; height: 20px; margin-top: 1px; border-radius: 50%; background: var(--dx-tone); }
.dx-verdict__mark::after { content: ""; position: absolute; left: 50%; top: 50%; width: 6px; height: 6px; border-radius: 50%;
  background: var(--dx-card); transform: translate(-50%, -50%); }
.dx-verdict--ok .dx-verdict__mark::after { width: 4px; height: 8px; border-radius: 0; background: transparent;
  border: solid #ffffff; border-width: 0 2px 2px 0; transform: translate(-50%, -62%) rotate(45deg); }
.dx-verdict__body { flex: 1; min-width: 0; }
.dx-verdict__title { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; font-size: 14.5px; font-weight: 700; color: var(--dx-tone); }
.dx-verdict__badge { padding: 1px 9px; border-radius: 999px; font-size: 12px; font-weight: 700; color: var(--dx-tone);
  background: var(--dx-card); }
.dx-verdict__text { margin-top: 2px; font-size: 13.5px; line-height: 1.55; color: var(--dx-ink-2); }
.dx-reasons { margin: 6px 0 0 !important; padding-left: 18px !important; font-size: 13px; line-height: 1.6; color: var(--dx-muted); }
.dx-section-title { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 10px; margin: 0 0 12px;
  font-size: 13px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; color: var(--dx-muted); }
.dx-section-title span { font-size: 12.5px; font-weight: 500; letter-spacing: 0; text-transform: none; color: var(--dx-faint); }
.dx-answer { padding: 22px 24px; border-radius: 18px; background: var(--dx-card); border: 1px solid var(--dx-line); }
.dx-claims { list-style: none; margin: 0 !important; padding: 0 !important; display: flex; flex-direction: column; gap: 20px; }
.dx-claim { display: grid; grid-template-columns: 24px minmax(0, 1fr); gap: 12px; margin: 0 !important; padding: 0 !important; }
.dx-claim--lead { display: block; font-size: 16px; font-weight: 700; color: var(--dx-ink); }
.dx-claim.dx-level-1 { margin-left: 20px !important; }
.dx-claim.dx-level-2 { margin-left: 40px !important; }
.dx-claim__num { width: 24px; height: 24px; margin-top: 3px; border-radius: 7px; display: grid; place-items: center; font-size: 12px;
  font-weight: 800; color: var(--dx-brand-strong); background: var(--dx-brand-soft); }
.dx-claim__body { min-width: 0; }
.dx-claim__text { margin: 0 0 8px !important; font-size: 16.5px; line-height: 1.7; color: var(--dx-ink); }
.dx-cites { white-space: nowrap; margin-left: 4px; }
a.dx-cite { display: inline-grid; place-items: center; min-width: 20px; height: 20px; margin: 0 2px; padding: 0 5px;
  border-radius: 6px; vertical-align: 2px; font-size: 11.5px; font-weight: 700; line-height: 1; text-decoration: none !important;
  color: var(--dx-brand-strong) !important; background: var(--dx-brand-soft); border: 1px solid transparent; }
a.dx-cite:hover { border-color: var(--dx-brand); }
.dx-ev { margin: 0 0 8px !important; padding: 2px 0 2px 14px; border-left: 2px solid var(--dx-brand); }
.dx-ev:last-child { margin-bottom: 0 !important; }
.dx-ev blockquote { margin: 0 !important; padding: 0 !important; border: 0 !important; font-size: 14px; line-height: 1.65;
  color: var(--dx-muted); white-space: pre-wrap; }
.dx-ev figcaption { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 8px; margin-top: 6px; font-size: 12px; }
.dx-ev__src { display: inline-flex; align-items: center; gap: 6px; font-weight: 600; color: var(--dx-brand-strong) !important;
  text-decoration: none !important; }
.dx-ev__src:hover { text-decoration: underline !important; }
.dx-ev__num { display: inline-grid; place-items: center; min-width: 18px; height: 18px; padding: 0 4px; border-radius: 5px;
  font-size: 11px; color: #ffffff; background: var(--dx-brand); }
.dx-answer--quotes .dx-ev { border-left-color: var(--dx-warn); }
.dx-answer--quotes .dx-ev + .dx-ev { margin-top: 14px !important; }
.dx-pill { padding: 1px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; color: var(--dx-faint);
  background: var(--dx-soft); }
.dx-notice { font-size: 12.5px; line-height: 1.55; color: var(--dx-faint); }
.dx-notice--warn { padding: 10px 14px; border-radius: 12px; font-weight: 600; color: var(--dx-warn); background: var(--dx-warn-soft); }
.dx-notice--bad { padding: 10px 14px; border-radius: 12px; font-weight: 600; color: var(--dx-bad); background: var(--dx-bad-soft); }

/* Annotate policy: the whole answer, then the check of each claim */
.dx-ref--ok, .dx-tag--ok, .dx-check--ok { --dx-tone: var(--dx-ok); --dx-tone-soft: var(--dx-ok-soft); }
.dx-ref--warn, .dx-tag--warn, .dx-check--warn { --dx-tone: var(--dx-warn); --dx-tone-soft: var(--dx-warn-soft); }
.dx-ref--bad, .dx-tag--bad, .dx-check--bad { --dx-tone: var(--dx-bad); --dx-tone-soft: var(--dx-bad-soft); }
.dx-ref--neutral, .dx-tag--neutral, .dx-check--neutral { --dx-tone: var(--dx-neutral); --dx-tone-soft: var(--dx-neutral-soft); }
.dx-prose { display: flex; flex-direction: column; gap: 10px; }
.dx-line { margin: 0 !important; font-size: 16.5px; line-height: 1.75; color: var(--dx-ink); }
.dx-line.dx-level-1 { margin-left: 20px !important; }
.dx-line.dx-level-2 { margin-left: 40px !important; }
.dx-line--bullet { position: relative; padding-left: 16px; }
.dx-line--bullet::before { content: ""; position: absolute; left: 2px; top: .8em; width: 5px; height: 5px; border-radius: 50%;
  background: var(--dx-faint); }
.dx-line--ordered { position: relative; padding-left: 24px; }
.dx-line__num { position: absolute; left: 0; min-width: 20px; font-weight: 700; color: var(--dx-muted); }
a.dx-ref { display: inline-grid; place-items: center; min-width: 18px; height: 18px; margin: 0 3px 0 4px; padding: 0 4px;
  border-radius: 9px; vertical-align: 3px; font-size: 11px; font-weight: 800; line-height: 1; text-decoration: none !important;
  color: var(--dx-tone) !important; background: var(--dx-tone-soft); border: 1px solid transparent; }
a.dx-ref:hover { border-color: var(--dx-tone); }
.dx-tag { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; white-space: nowrap;
  color: var(--dx-tone); background: var(--dx-tone-soft); }
.dx-legend { display: flex; flex-wrap: wrap; gap: 6px; margin: -4px 0 16px; }
.dx-check { scroll-margin-top: 16px; }
.dx-check:target .dx-claim__text { border-radius: 6px; background: var(--dx-mark); }
.dx-check .dx-claim__num { color: var(--dx-tone); background: var(--dx-tone-soft); }
.dx-check .dx-claim__text { margin-bottom: 6px !important; font-size: 15.5px; }
.dx-check__state { display: flex; flex-wrap: wrap; align-items: baseline; gap: 6px 10px; margin: 0 0 8px; }
.dx-check__why { font-size: 13.5px; line-height: 1.55; color: var(--dx-muted); }
.dx-check--warn .dx-ev, .dx-check--bad .dx-ev { border-left-color: var(--dx-tone); }
.dx-ev__rel { font-weight: 700; color: var(--dx-tone); }

/* Sources */
.dx-sources { display: flex; flex-direction: column; gap: 8px; margin-top: 4px; }
.dx-sources > .dx-section-title { margin-bottom: 2px; }
.dx-source { border-radius: 12px; background: var(--dx-card); border: 1px solid var(--dx-line); scroll-margin-top: 16px;
  transition: box-shadow .15s ease, border-color .15s ease; }
.dx-source:target { border-color: var(--dx-brand); box-shadow: 0 0 0 4px var(--dx-ring); }
.dx-source summary { display: flex; align-items: center; gap: 12px; padding: 10px 14px; cursor: pointer; list-style: none; }
.dx-source summary::-webkit-details-marker, .dx-more summary::-webkit-details-marker { display: none; }
.dx-source__num { flex: none; width: 24px; height: 24px; display: grid; place-items: center; border-radius: 7px; font-size: 12px;
  font-weight: 800; color: var(--dx-muted); background: var(--dx-soft); }
.dx-source--used .dx-source__num { color: var(--dx-brand-strong); background: var(--dx-brand-soft); }
.dx-source__head { flex: 1; min-width: 0; display: flex; flex-direction: column; }
.dx-source__label { font-size: 14px; font-weight: 600; color: var(--dx-ink); }
.dx-source__title { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: 12.5px; color: var(--dx-faint); }
.dx-source__pills { display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 4px; }
.dx-source__body { max-height: 320px; overflow: auto; margin: 0 14px; padding: 12px 0; border-top: 1px solid var(--dx-line);
  white-space: pre-wrap; font-size: 14px; line-height: 1.7; color: var(--dx-ink-2); }
.dx-source__body mark { padding: 1px 2px; border-radius: 4px; color: inherit; background: var(--dx-mark); }
.dx-source__foot { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; padding: 8px 14px 10px;
  font-size: 12px; color: var(--dx-faint); border-top: 1px solid var(--dx-line); }
.dx-source__foot a { font-weight: 700; color: var(--dx-brand-strong) !important; text-decoration: none !important; }
.dx-more > summary { display: inline-block; padding: 4px 0; cursor: pointer; list-style: none; font-size: 13px; font-weight: 600;
  color: var(--dx-brand-strong); }
.dx-more > summary:hover { text-decoration: underline; }
.dx-more[open] > summary { margin-bottom: 8px; }
.dx-more .dx-source + .dx-source { margin-top: 8px; }
.dx-meta { display: flex; flex-wrap: wrap; align-items: center; font-size: 12.5px; color: var(--dx-faint); }
.dx-caption { margin: 8px 0 0 !important; font-size: 13px; line-height: 1.55; color: var(--dx-muted); }

/* The agent's work, step by step */
.dx-process { border-radius: 18px; background: var(--dx-card); border: 1px solid var(--dx-line); }
.dx-process > summary { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 8px; padding: 14px 20px; cursor: pointer;
  list-style: none; }
.dx-process > summary::-webkit-details-marker { display: none; }
.dx-process > summary::after { content: ""; width: 8px; height: 8px; margin-left: auto; border: solid var(--dx-muted);
  border-width: 0 2px 2px 0; transform: rotate(45deg); transition: transform .15s ease; }
.dx-process[open] > summary::after { transform: rotate(-135deg); }
.dx-process__title { margin-right: 4px; font-size: 14.5px; font-weight: 700; color: var(--dx-ink); }
.dx-process__body { padding: 0 20px 18px; border-top: 1px solid var(--dx-line); }
.dx-process__body > .dx-caption { margin: 12px 0 16px !important; }
.dx-timeline { list-style: none; margin: 0 !important; padding: 0 !important; }
.dx-tl { position: relative; display: grid; grid-template-columns: 28px minmax(0, 1fr); gap: 12px; margin: 0 !important;
  padding: 0 0 18px !important; --dx-tl: var(--dx-brand-strong); --dx-tl-soft: var(--dx-brand-soft); }
.dx-tl::before { content: ""; position: absolute; left: 13px; top: 30px; bottom: 2px; width: 2px; border-radius: 2px;
  background: var(--dx-line); }
.dx-tl:last-child { padding-bottom: 0 !important; }
.dx-tl:last-child::before { display: none; }
.dx-tl--search { --dx-tl: var(--dx-neutral); --dx-tl-soft: var(--dx-neutral-soft); }
.dx-tl--decision { --dx-tl: var(--dx-info); --dx-tl-soft: var(--dx-info-soft); }
.dx-tl--check-ok { --dx-tl: var(--dx-ok); --dx-tl-soft: var(--dx-ok-soft); }
.dx-tl--check-warn { --dx-tl: var(--dx-warn); --dx-tl-soft: var(--dx-warn-soft); }
.dx-tl__num { width: 28px; height: 28px; display: grid; place-items: center; border-radius: 50%; font-size: 12px; font-weight: 800;
  color: var(--dx-tl); background: var(--dx-tl-soft); box-shadow: 0 0 0 3px var(--dx-card); }
.dx-tl__body { min-width: 0; padding-top: 3px; }
.dx-tl__head { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 8px; }
.dx-tl__title { font-size: 14.5px; font-weight: 700; color: var(--dx-ink); }
.dx-tl__summary { margin: 4px 0 0 !important; font-size: 13.5px; line-height: 1.55; color: var(--dx-ink-2); }
.dx-tl__items { margin: 6px 0 0 !important; padding-left: 18px !important; font-size: 13px; line-height: 1.6; color: var(--dx-muted); }
.dx-tl__items li { margin: 2px 0 !important; overflow-wrap: anywhere; }
.dx-tl__claims { list-style: none; margin: 8px 0 0 !important; padding: 0 !important; display: flex; flex-direction: column; gap: 8px; }
.dx-tl__claims li { display: flex; align-items: flex-start; gap: 8px; margin: 0 !important; font-size: 13.5px; line-height: 1.55;
  color: var(--dx-ink-2); }
.dx-tl__claims .dx-tag { flex: none; margin-top: 1px; }
.dx-tl__claims small { display: block; margin-top: 2px; font-size: 12.5px; color: var(--dx-muted); }
.dx-tl__more { margin-top: 8px; }
.dx-tl__more > summary { display: inline-flex; align-items: center; gap: 6px; cursor: pointer; list-style: none; font-size: 13px;
  font-weight: 600; color: var(--dx-brand-strong); }
.dx-tl__more > summary::-webkit-details-marker { display: none; }
.dx-tl__more > summary::before { content: ""; width: 6px; height: 6px; border: solid currentColor; border-width: 0 2px 2px 0;
  transform: rotate(-45deg); transition: transform .15s ease; }
.dx-tl__more[open] > summary::before { transform: rotate(45deg); }
.dx-tl__more[open] > summary { margin-bottom: 8px; }
.dx-thought { max-height: 440px; overflow: auto; padding: 14px 16px; border-radius: 12px; background: var(--dx-soft);
  border: 1px solid var(--dx-line); font-size: 13.5px; line-height: 1.7; color: var(--dx-ink-2); }
.dx-thought p, .dx-thought ul, .dx-thought ol { margin: 0 0 10px !important; }
.dx-thought > :last-child { margin-bottom: 0 !important; }
.dx-thought ul, .dx-thought ol { padding-left: 20px !important; }
.dx-thought li { margin: 3px 0 !important; }
.dx-thought q { quotes: none; padding: 1px 4px; border-radius: 4px; color: var(--dx-ink); background: var(--dx-brand-soft); }
.dx-thought code { padding: 1px 4px; border-radius: 4px; font-size: 12.5px; background: var(--dx-sunk); }
.dx-thought__ref { display: inline-grid; place-items: center; min-width: 18px; height: 18px; margin: 0 1px; padding: 0 4px;
  border-radius: 5px; vertical-align: 1px; font-size: 11px; font-weight: 700; color: var(--dx-brand-strong);
  background: var(--dx-brand-soft); }
.dx-tl__text { white-space: pre-wrap; max-height: 360px; overflow: auto; padding: 12px 14px; border-radius: 12px;
  background: var(--dx-card); border: 1px solid var(--dx-line); font-size: 14px; line-height: 1.7; color: var(--dx-ink); }

/* The agent while it works: finished steps, then the draft being written */
.dx-live__steps { margin-top: 18px; padding-top: 16px; border-top: 1px solid var(--dx-line); }
.dx-debate, .dx-dropped { margin: 14px 0; border: 1px solid var(--dx-line); border-radius: 12px; background: var(--dx-card); }
.dx-debate > summary, .dx-dropped > summary { cursor: pointer; padding: 11px 14px; font-weight: 700; font-size: 14px;
  color: var(--dx-ink-2); display: flex; justify-content: space-between; gap: 12px; }
.dx-debate > summary span, .dx-dropped > summary span { font-weight: 600; color: var(--dx-muted); }
.dx-debate__items { list-style: none; margin: 0 !important; padding: 0 14px 14px !important; display: flex;
  flex-direction: column; gap: 12px; }
.dx-debate__item { margin: 0 !important; padding: 12px; border-radius: 10px; background: var(--dx-soft); display: flex;
  flex-direction: column; gap: 8px; }
.dx-turn { padding: 8px 12px; border-radius: 10px; background: var(--dx-card); border-left: 3px solid var(--dx-line-strong); }
.dx-turn--ok { border-left-color: var(--dx-ok); }
.dx-turn--warn { border-left-color: var(--dx-warn); }
.dx-turn--bad { border-left-color: var(--dx-bad); }
.dx-turn__who { display: block; font-size: 12px; font-weight: 700; letter-spacing: .02em; color: var(--dx-muted);
  margin-bottom: 2px; }
.dx-turn p { margin: 0 !important; font-size: 14.5px; line-height: 1.6; color: var(--dx-ink); }
.dx-turn__quote { margin: 6px 0 0 !important; padding: 6px 10px; border-radius: 8px; background: var(--dx-sunk);
  font-size: 13.5px; color: var(--dx-ink-2); }
.dx-debate__verdict { font-size: 14px; font-weight: 700; }
.dx-debate__item--drop .dx-debate__verdict { color: var(--dx-bad); }
.dx-debate__item--keep .dx-debate__verdict { color: var(--dx-ok); }
.dx-dropped ul { margin: 0 !important; padding: 0 14px 12px 32px !important; }
.dx-dropped li { margin: 6px 0 !important; }
.dx-dropped__claim { display: block; color: var(--dx-muted); text-decoration: line-through; }
.dx-dropped__why { display: block; font-size: 13px; color: var(--dx-bad); }
.dx-plan { margin: 14px 0 4px; }
.dx-plan__parts { list-style: none; margin: 8px 0 0 !important; padding: 0 !important; display: flex; flex-direction: column; gap: 8px; }
.dx-plan__part { display: grid; grid-template-columns: 18px 1fr auto; align-items: start; gap: 10px; margin: 0 !important;
  padding: 9px 12px; border-radius: 10px; border: 1px solid var(--dx-line); background: var(--dx-card);
  color: var(--dx-ink); font-size: 15px; line-height: 1.55; transition: background .3s, color .3s; }
.dx-plan__mark { width: 16px; height: 16px; margin-top: 3px; border-radius: 5px; border: 2px solid var(--dx-faint); box-sizing: border-box; position: relative; }
.dx-plan__state { font-size: 12.5px; font-weight: 600; color: var(--dx-muted); white-space: nowrap; margin-top: 2px; }
.dx-plan__part--searched .dx-plan__mark { border-color: var(--dx-brand); background: var(--dx-brand-soft); }
.dx-plan__part--answered { background: var(--dx-ok-soft); border-color: transparent; }
.dx-plan__part--answered .dx-plan__text { text-decoration: line-through; text-decoration-thickness: 1.5px; color: var(--dx-ok); }
.dx-plan__part--answered .dx-plan__mark { background: var(--dx-ok); border-color: var(--dx-ok); }
.dx-plan__part--answered .dx-plan__mark::after { content: ""; position: absolute; left: 4px; top: 0px; width: 4px; height: 8px;
  border: solid #fff; border-width: 0 2px 2px 0; transform: rotate(45deg); }
.dx-plan__part--answered .dx-plan__state { color: var(--dx-ok); }
.dx-plan__part--flagged { background: var(--dx-warn-soft); border-color: transparent; }
.dx-plan__part--flagged .dx-plan__mark { border-color: var(--dx-warn); }
.dx-plan__part--flagged .dx-plan__state { color: var(--dx-warn); }
.dx-plan__part--missing .dx-plan__text { color: var(--dx-muted); }
@media (max-width: 640px) { .dx-plan__part { grid-template-columns: 18px 1fr; } .dx-plan__state { grid-column: 2; } }
.dx-live__steps .dx-section-title { margin-bottom: 14px; }
.dx-live { display: flex; flex-direction: column; gap: 14px; margin-top: 16px; padding-top: 16px; border-top: 1px solid var(--dx-line); }
.dx-live__think { padding-left: 14px; border-left: 2px solid var(--dx-line-strong); }
.dx-live__head { display: inline-flex; align-items: center; gap: 6px; margin-bottom: 8px; cursor: pointer; list-style: none;
  font-size: 13.5px; font-weight: 600; color: var(--dx-muted); }
.dx-live__head::-webkit-details-marker { display: none; }
details.dx-live__think > .dx-live__head::after { content: ""; width: 6px; height: 6px; margin-left: 2px; border: solid currentColor;
  border-width: 0 2px 2px 0; transform: rotate(-45deg); transition: transform .15s ease; }
details.dx-live__think[open] > .dx-live__head::after { transform: rotate(45deg); }
details.dx-live__think:not([open]) > .dx-live__head { margin-bottom: 0; }
.dx-live__head--busy { cursor: default; color: var(--dx-brand-strong) !important; }
.dx-live__head--busy::before { content: ""; width: 8px; height: 8px; border-radius: 50%; background: var(--dx-brand);
  animation: dx-pulse 1.2s ease-in-out infinite; }
@keyframes dx-pulse { 0%, 100% { opacity: .35; transform: scale(.8); } 50% { opacity: 1; transform: scale(1); } }
.dx-live__scroll { display: flex; flex-direction: column-reverse; max-height: 240px; overflow: auto; }
.dx-live__think .dx-thought { max-height: none; padding: 0; border: 0; background: transparent; font-size: 13px; color: var(--dx-muted); }
.dx-live__draft .dx-section-title { margin-bottom: 8px; }
.dx-thought--draft { max-height: none; padding: 0; border: 0; background: transparent; font-size: 16px; line-height: 1.75;
  color: var(--dx-ink); }
.dx-caret { display: inline-block; width: 8px; height: 1.05em; margin-left: 2px; vertical-align: -2px; border-radius: 2px;
  background: var(--dx-brand); animation: dx-blink 1s steps(2, start) infinite; }
@keyframes dx-blink { to { visibility: hidden; } }
.dx-footer { margin-top: 20px; padding-top: 16px; border-top: 1px solid var(--dx-line); font-size: 12px; color: var(--dx-faint);
  text-align: center; }

@media (max-width: 640px) {
  .dx-header { padding-top: 22px; } .dx-title { font-size: 24px !important; }
  .dx-subtitle { font-size: 14px; }
  .dx-answer, .dx-progress { padding: 16px; border-radius: 16px; }
  .dx-claim { grid-template-columns: 22px minmax(0, 1fr); gap: 10px; }
  .dx-claim__num { width: 22px; height: 22px; }
  .dx-claim__text, .dx-line { font-size: 15.5px; }
  .dx-process > summary { padding: 12px 16px; } .dx-process__body { padding: 0 16px 16px; }
  .dx-bar { flex-wrap: wrap !important; } .dx-bar > div { flex: 1 1 100% !important; }
  .dx-source summary { flex-wrap: wrap; } .dx-source__pills { justify-content: flex-start; width: 100%; padding-left: 36px; }
  .dx-source__title { white-space: normal; }
}
'''

NOTEBOOK_CSS = '''
.dx-nb { font-family: system-ui, sans-serif; color: #0f1b2d; }
.dx-nb .dx-card { margin: 8px 0; padding: 14px 16px; border: 1px solid #e3e9ef; border-radius: 12px; background: #fff; max-width: 980px; }
.dx-nb .dx-section-title { margin: 0 0 8px; font-weight: 700; font-size: 15px; }
.dx-nb .dx-table { border-collapse: collapse; width: 100%; font-size: 13.5px; }
.dx-nb .dx-table th { text-align: left; padding: 6px 10px; color: #5a6b7e; border-bottom: 1px solid #e3e9ef; font-weight: 600; }
.dx-nb .dx-table td { padding: 7px 10px; border-bottom: 1px solid #eef2f5; }
.dx-nb .dx-caption { margin: 8px 0 0; color: #5a6b7e; font-size: 12.5px; }
.dx-nb .dx-step { margin: 22px 0 6px; font-weight: 700; font-size: 17px; }
.dx-nb .dx-bar { height: 8px; border-radius: 4px; background: #eef2f5; overflow: hidden; }
.dx-nb .dx-bar-fill { height: 100%; background: #2f6fb0; }
'''
