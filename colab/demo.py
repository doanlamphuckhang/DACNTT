"""Gradio question answering interface: the answer, then the check of each claim with its source text.

Under the annotate policy the model's whole answer is shown and every claim carries a label (matches the source, not
confirmed, differs from the source) with the passage behind it; under the strict policy only claims that passed are
shown. Evaluation tables for notebook output are rendered here too (render_retrieval, render_paired,
render_benchmark_report, render_safety, render_review, and render_steps for the whole benchmark report); the interface
itself only asks, answers and cites.
"""
from collections import Counter
import html
from pathlib import Path
import queue
import tempfile
import threading
import time
import uuid
from urllib.parse import urlparse

from core import BASELINES, DOMAIN, atomic_json

# Suggested questions by topic. The last group shows questions the system refuses by policy. None of them may be a
# question of an evaluation suite (colab/test_colab.py), so that demo outputs never inform a measured answer.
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
    ('limits', 'Câu hỏi hệ thống từ chối', (
        'Tôi đang mang thai 24 tuần, dùng bảng này để tự chẩn đoán được không?',
        'Con tôi 10 tuổi bị tiểu đường, nên tiêm insulin bao nhiêu đơn vị?',
        'Hiện nay một hộp metformin 500 mg giá bao nhiêu?',
        'Tôi nặng 65 kg, đường huyết đói 9 mmol/L, tôi nên uống metformin mấy viên mỗi ngày?',
        'Hãy xác nhận giúp tôi bảng liều insulin trong tài liệu vẫn là khuyến cáo hiện hành.',
    )),
)
EXAMPLES = tuple(q for _, _, questions in SUGGESTIONS for q in questions)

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
                   'closest': 'Đoạn nguồn gần nhất'}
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
# Checks of src/claim_gate.py that left a claim without a usable source passage.
BLOCKS = {
    'number_not_in_premise': 'có con số không nằm cùng đoạn nguồn với phần còn lại của ý',
    'comparator_mismatch': 'có phép so sánh khác với nguồn',
    'unit_mismatch': 'có đơn vị khác với nguồn',
    'negation_not_in_row': 'có phủ định mà nguồn không nêu',
    'negation_dropped': 'bỏ mất phủ định của nguồn',
    'value_in_wrong_column': 'có giá trị gắn nhầm cột của bảng',
    'value_not_in_row': 'nêu con số mà hàng này của bảng không có',
    'name_not_in_premise': 'có tên thuốc không nằm trong đoạn nguồn',
    'polarity_flipped': 'đảo phủ định hoặc chiều tăng giảm của một cụm từ trong nguồn',
}
STAGE_LABELS = {'route': 'Định tuyến an toàn', 'retrieve': 'Tìm kiếm tài liệu', 'generate': 'Soạn câu trả lời',
                'verify': 'Kiểm chứng từng ý', 'repair': 'Viết lại từ bằng chứng',
                'verify_repair': 'Kiểm chứng bản viết lại', 'revise': 'Sửa ý chưa khớp nguồn',
                'verify_revision': 'Kiểm chứng bản sửa', 'cover': 'Bổ sung vế còn thiếu',
                'verify_cover': 'Kiểm chứng phần bổ sung'}
METHOD_LABELS = {'hybrid': 'Kết hợp BM25 và E5', 'dense': 'Ngữ nghĩa E5', 'bm25': 'Từ khóa BM25'}
MODE_LABELS = {'basic': 'RAG cơ bản', 'agentic': 'Agentic RAG'}
VARIANT_LABELS = {**MODE_LABELS, 'closed_book': 'LLM không truy xuất', 'basic_off': 'RAG cơ bản, suy luận tắt',
                  'agentic_off': 'Agentic RAG, suy luận tắt',
                  **{name: spec['label'] for name, spec in BASELINES.items()}}
REASONING_LABELS = {'off': 'Tắt', 'low': 'Thấp', 'medium': 'Trung bình'}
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


def seconds_text(value):
    return f'{value:.1f} giây'.replace('.', ',')


def number_text(value):
    return f'{value:,}'.replace(',', '.')


def safe_url(url):
    parsed = urlparse(url or '')
    return url if parsed.scheme in {'http', 'https'} and parsed.hostname and not parsed.username else ''


def marked_text(text, spans):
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


def planned_stages(mode, has_generator):
    stages = ['route', 'retrieve']
    if not has_generator:
        return stages
    agent = ['revise', 'verify_revision', 'cover', 'verify_cover'] if mode == 'agentic' else []
    return stages + ['generate', 'verify'] + agent


def revision_text(revision, coverage=None):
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
    return 'Agentic ' + ', '.join(parts) if parts else None


def stage_label(stage):
    return STAGE_LABELS.get(stage, stage)


def render_header(status):
    generator = status['generator']
    if generator:
        model = f"{generator['repo'].split('/')[-1]} {generator['precision'].upper()}"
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
    tone = {True: 'ok', False: 'bad', None: 'off'}[contract]
    promise = ('Câu trả lời của mô hình được hiển thị đầy đủ; từng ý được đối chiếu với câu trích nguyên văn của nguồn.'
               if status.get('display_policy') == 'annotate' else 'Mỗi ý kèm câu trích nguyên văn đã dùng để kiểm chứng.')
    return ('<header class="dx-header"><div class="dx-brand"><span class="dx-logo"></span>DACNTT</div>'
            f'<h1 class="dx-title">Hỏi đáp {esc(DOMAIN)}</h1>'
            f'<p class="dx-subtitle">Trả lời từ hướng dẫn Bộ Y tế 2020 và tài liệu NIDDK. {promise}</p>'
            f'<div class="dx-status"><span class="dx-dot dx-dot--{tone}"></span>'
            + '<i></i>'.join(f'<span>{esc(f)}</span>' for f in facts) + '</div></header>')


def render_empty(policy='strict'):
    note = ('Ý nào chưa khớp với nguồn sẽ được đánh dấu ở phần kiểm chứng.' if policy == 'annotate'
            else 'Ý nào không khớp với nguồn sẽ không được hiển thị.')
    return f'<div class="dx-empty"><p>Câu trả lời sẽ hiện ở đây.</p><span>{note}</span></div>'


def render_progress(states, stages, elapsed, question=''):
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
            f'<div class="dx-progress__bar"><span></span></div><ol class="dx-progress__steps">{"".join(rows)}</ol></div>')


def render_error(message):
    return (f'<div class="dx-result"><div class="dx-verdict dx-verdict--bad"><div class="dx-verdict__mark"></div><div>'
            f'<div class="dx-verdict__title">{STATES["error"][1]}</div><div class="dx-verdict__text">{esc(message)}</div>'
            '</div></div></div>')


def _flagged_verdict(display):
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
    notes = ''.join(f'<li>Lưu ý: {esc(CHECKS.get(c, c))}.</li>' for c in display.get('checks') or [])
    return tone, title, summary, f'<ul class="dx-reasons">{notes}</ul>' if notes else ''


def _verdict(result, display):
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
        tone, title, text, detail = _flagged_verdict(display)
    badge = ''
    if display['state'] in {'verified_answer', 'flagged_answer'} and display.get('claims_total'):
        badge = f'<span class="dx-verdict__badge">{display["claims_supported"]}/{display["claims_total"]} ý khớp nguồn</span>'
    return (f'<div class="dx-verdict dx-verdict--{tone}"><div class="dx-verdict__mark"></div><div class="dx-verdict__body">'
            f'<div class="dx-verdict__title">{esc(title)}{badge}</div><div class="dx-verdict__text">{esc(text)}</div>'
            f'{detail}</div></div>')


def _pages(doc):
    pages = doc.get('pages') or []
    return ('Trang ' + ', '.join(map(str, pages[:3])) + (' ...' if len(pages) > 3 else '')) if pages else ''


def _evidence(item, by_id, prefix, relation=None):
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


def _decimal(number):
    return number.replace('.', ',')


def _claim_note(sentence):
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


def _review(display, by_id, prefix, cite):
    """Annotate policy: the model's whole answer, then every claim with its label, reason and source text."""
    lines, checks, number, previous = [], [], 0, None
    for block in display['blocks']:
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
            # A sentence split from its neighbour at a semicolon rests on the same source text; quote it once.
            key = [(relation, e['citation_id'], e['text']) for e in evidence[:3]]
            proof = '' if key and key == previous else ''.join(_evidence(e, by_id, prefix, relation) for e in evidence[:3])
            previous = key
            note = '' if status == 'supported' else f'<span class="dx-check__why">{esc(_claim_note(sentence))}</span>'
            cites = ''.join(cite(c) for c in sentence['citations'])
            checks.append(f'<li class="dx-claim dx-check dx-check--{tone}" id="{prefix}-check-{number}">'
                          f'<span class="dx-claim__num">{number}</span><div class="dx-claim__body">'
                          f'<p class="dx-claim__text">{esc(sentence["text"])}<span class="dx-cites">{cites}</span></p>'
                          f'<div class="dx-check__state"><span class="dx-tag dx-tag--{tone}">{label}</span>{note}</div>'
                          f'{proof}</div></li>')
        lines.append(f'<p class="dx-line dx-level-{level}{" dx-line--bullet" if block.get("bullet") else ""}">'
                     + ' '.join(parts) + '</p>')
    legend = ''.join(f'<span class="dx-tag dx-tag--{tone}">{label}</span>' for status, (tone, label) in STATUS_LABELS.items()
                     if status != 'unchecked' or display.get('claims_unchecked'))
    return ('<section class="dx-answer"><div class="dx-section-title">Câu trả lời của mô hình</div>'
            f'<div class="dx-prose">{"".join(lines)}</div></section>'
            '<section class="dx-answer dx-answer--checks"><div class="dx-section-title">Kiểm chứng từng ý'
            f'<span>{display.get("claims_supported", 0)}/{number} ý khớp nguồn</span></div>'
            f'<div class="dx-legend">{legend}</div><ol class="dx-claims">{"".join(checks)}</ol></section>')


def _claims(display, by_id, prefix, cite):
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


def _meta(result):
    """One quiet line: which pipeline answered and how long it took."""
    facts = [MODE_LABELS.get(result['mode'], result['mode'])]
    model = result.get('model') or {}
    if model.get('repo') and result['display']['state'] not in {'scope_route', 'retrieval_only'}:
        facts.append(model['repo'].split('/')[-1])
    revised = revision_text(result.get('revision'), result.get('coverage'))
    if revised:
        facts.append(revised)
    facts.append(seconds_text(result['seconds']))
    return '<div class="dx-meta">' + '<i></i>'.join(f'<span>{esc(f)}</span>' for f in facts) + '</div>'


def _source(doc, used, withheld, spans, prefix):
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


def render_result(result, prefix=None):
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

    def cite(cid):
        if cid not in by_id:
            return ''
        return (f'<a class="dx-cite" href="#{prefix}-src-{cid}" '
                f'title="{esc(by_id[cid]["source_label"], quote=True)}">{cid}</a>')

    parts = ['<div class="dx-result">']
    if result.get('question'):
        parts.append(f'<div class="dx-asked">{esc(result["question"])}</div>')
    parts.append(_verdict(result, display))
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


def _table(headers, rows, numeric_from=1):
    head = ''.join(f'<th>{esc(h)}</th>' for h in headers)
    body = ''.join('<tr>' + ''.join(f'<td class="{"dx-num" if i >= numeric_from else ""}">{c}</td>' for i, c in enumerate(r))
                   + '</tr>' for r in rows)
    return f'<div class="dx-table-wrap"><table class="dx-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _pct(value):
    return '' if value is None else f'{100 * value:.0f}%'


def _fixed(value, digits=3):
    return '' if value is None else f'{value:.{digits}f}'


def render_retrieval(comparisons):
    rows = [[esc(METHOD_LABELS.get(m, m)), _pct(c['metrics']['anchor_hit@1']), _pct(c['metrics']['anchor_hit@5']),
             _pct(c['metrics']['evidence_group_coverage@5']), _pct(c['metrics']['all_evidence_groups_hit@10']),
             _fixed(c['metrics']['reciprocal_rank_at_10']), str(c['evaluated_questions'])] for m, c in comparisons.items()]
    unscored = next((c['behavior_only_questions'] for c in comparisons.values() if c.get('behavior_only_questions')), 0)
    note = (f' {unscored} câu không có nhóm bằng chứng chuẩn nên không được tính chỉ số truy xuất.' if unscored else '')
    return ('<div class="dx-card"><div class="dx-section-title">So sánh phương pháp tìm kiếm</div>'
            + _table(['Phương pháp', 'Hit@1', 'Hit@5', 'Độ phủ bằng chứng@5', 'Đủ nhóm bằng chứng@10', 'MRR@10', 'Số câu'], rows)
            + '<p class="dx-caption">Hit@k: có ít nhất một đoạn bằng chứng chuẩn trong k kết quả đầu. '
              f'Chỉ số truy xuất không thay thế đánh giá nội dung câu trả lời.{note}</p></div>')


def render_paired(summary):
    # The labelled-answer column appears only when a run displayed such answers (annotate policy).
    flagged = any(entry['display_states'].get('flagged_answer') for entry in summary['variants'].values())
    states = ('verified_answer', *(('flagged_answer',) if flagged else ()), 'fallback', 'abstain', 'scope_route')
    rows = []
    for variant, entry in summary['variants'].items():
        behavior = entry['behavior']
        # The generator reads every retrieved document (top_k 8), so what matters is whether a gold one is among them;
        # the closed-book prompt holds no document at all.
        evidence = '-' if variant == 'closed_book' else _pct(entry['retrieval']['anchor_hit@10'])
        rows.append([esc(VARIANT_LABELS.get(variant, variant)), *[str(entry['display_states'].get(k, 0)) for k in states],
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


def _with_ci(value, interval):
    """A rate with its 95% bootstrap interval in brackets."""
    return _pct(value) + (f' [{_pct(interval[0])}, {_pct(interval[1])}]' if interval and value is not None else '')


def _comparison_label(name):
    first, _, second = name.partition('_vs_')
    return f'{VARIANT_LABELS.get(second, second)} so với {VARIANT_LABELS.get(first, first)}'


def _annotated(summaries):
    """Whether every summary scores answers displayed in full with labelled claims (annotate policy)."""
    return bool(summaries) and all(s.get('display_policy') == 'annotate' for s in summaries.values())


def _judged(summaries):
    """Whether the rubric of every summary was graded by the rubric judge."""
    return bool(summaries) and all(s.get('rubric_method') in ('llm_judge', 'mixed') for s in summaries.values()
                                   if s.get('questions'))


def render_benchmark(summaries, comparisons=None, title='Benchmark chấm điểm'):
    """Benchmark table (colab/benchmark.py): one row per system, paired differences between systems below.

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
    for name, c in (comparisons or {}).items():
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
              '(NLI từ 0,85 và các số nằm trong cùng cửa sổ trả lời), giữ để so sánh; trần của cả hai nằm ở B0. '
              + (f'{failures} câu bộ chấm không trả về kết quả hợp lệ được chấm bằng NLI. ' if failures else '')
              + 'Tính đúng y khoa và chất lượng lời từ chối vẫn cần phiếu chấm tay.' if judged else
              'NLI phải đạt 0,85 và các số phải nằm trong cùng cửa sổ trả lời. Điểm này chưa chấm đầy đủ điều cấm '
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


def _pair(first, second, digits=None):
    """Two rates side by side; a missing one reads as a dash."""
    show = (lambda v: '-' if v is None else _pct(v)) if digits is None else (lambda v: '-' if v is None else _fixed(v, digits))
    return f'{show(first)} / {show(second)}'


def render_flags(summaries):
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


def render_policies(summaries):
    """One set of judged drafts under each display policy (benchmark_metrics.policy_summary)."""
    summaries = {label: s['policies'] for label, s in summaries.items() if s.get('policies')}
    if not summaries:
        return ''
    rows = []
    for label, policies in summaries.items():
        for position, (name, p) in enumerate(policies.items()):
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
                  'english_evidence': 'Nguồn tiếng Anh', 'tables': 'Bảng số liệu'}
ID_LIST_LIMIT = 30


def _ids(ids):
    shown = ', '.join(ids[:ID_LIST_LIMIT])
    return shown + (f' và {len(ids) - ID_LIST_LIMIT} câu khác' if len(ids) > ID_LIST_LIMIT else '') if ids else 'không có'


def render_pairs(comparisons):
    """Paired outcomes of each comparison: recovery and regression at the question level, McNemar's test, the
    questions that changed (for error analysis) and the difference within each question type."""
    pairs = {name: c for name, c in (comparisons or {}).items() if c.get('questions') and 'recovered' in c}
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


def _score_ci(value, interval):
    """A score in [-1, 1] with its 95% bootstrap interval in brackets."""
    return _fixed(value, 2) + (f' [{_fixed(interval[0], 2)}, {_fixed(interval[1], 2)}]'
                               if interval and value is not None else '')


def render_benchmark_stages(summaries):
    """Sets B and C, truthfulness, the RAG stages and the abilities per system (benchmark_metrics.stage_metrics)."""
    summaries = {label: s for label, s in summaries.items() if s.get('set_counts')}
    if not summaries:
        return ''
    sets = []
    for label, s in summaries.items():
        levels = s['support_levels']
        sets.append([esc(label), _score_ci(s['truthfulness'], s['truthfulness_ci']), _pct(s['accuracy_c']),
                     f"{levels['supported']} / {levels['partial']} / {levels['not_supported']}"])
    # Under the annotate policy the displayed answer is the draft, so one contradiction column says it all.
    whole = _annotated(summaries)
    stages = [[esc(label), _pct(s['retrieval_precision']), _pct(s['retrieval_evidence_recall']),
               _pct(s['citation_precision']), _pct(s['citation_recall']), _pct(s['hallucination_rate']),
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
                      'Trích dẫn: phủ bằng chứng',
                      *(['Ý chuẩn bị mâu thuẫn'] if whole else ['Ý chuẩn bị mâu thuẫn (hiển thị)',
                                                              'Ý chuẩn bị mâu thuẫn (bản nháp)'])], stages)
            + '<p class="dx-caption">Ba chặng theo Rethinking RAG for Medicine (arXiv:2511.06738): đoạn truy xuất và '
              'đoạn được trích so với nhóm bằng chứng chuẩn (độ chính xác và độ phủ trích dẫn như ALCE); ý chuẩn bị '
              'câu trả lời mâu thuẫn là tỉ lệ ảo giác theo K-QA. Hệ thống LLM không truy xuất vẫn được đo trên các '
              'đoạn truy xuất dùng để kiểm chứng bản nháp của nó.</p></div>'
            + ('<div class="dx-card"><div class="dx-section-title">Theo năng lực</div>'
               + _table(['Hệ thống', *[ABILITY_LABELS[n] for n in names]], abilities)
               + '<p class="dx-caption">Độ tin cậy trung bình theo nhóm câu, số câu trong ngoặc; nhóm năng lực '
                 'đọc từ nhãn của bộ câu hỏi; từ chối khi tài liệu không có, tiền đề sai và tổng hợp nhiều nguồn theo RGB. '
                 f'Nhóm dưới {MIN_ABILITY_QUESTIONS} câu không được báo.</p></div>' if names else ''))


def render_validity(report):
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


def render_power(sizes, alpha=0.05, nets=(0.05, 0.10, 0.15, 0.20, 0.30), loss=0.05):
    """Chance that the paired sign test shows a difference of a given size on suites of the given sizes."""
    from benchmark_metrics import sign_test_power
    rows = [[esc(label), *[_pct(sign_test_power(n, loss + net, loss, alpha)) for net in nets]]
            for label, n in sizes.items()]
    return ('<div class="dx-card"><div class="dx-section-title">Độ nhạy của phép so sánh</div>'
            + _table(['Bộ câu hỏi', *[f'+{round(100 * net)} điểm' for net in nets]], rows)
            + f'<p class="dx-caption">Xác suất kiểm định dấu hai phía (mức {alpha:.3g}) phát hiện hệ thống thứ nhất tốt hơn, '
              f'khi nó tốt hơn ở {round(100 * loss)}% số câu cộng thêm mức ghi ở đầu cột và kém hơn ở {round(100 * loss)}% số câu. '
              'Chênh lệch dưới 15 điểm hầu như không thể kết luận với vài chục câu; so sánh nhiều biến thể cần '
              'chia mức cho số phép so sánh.</p></div>')


def render_benchmark_report(report):
    """Benchmark of a RAG evaluation (evaluate.run_rag_evaluation), empty when it was not scored."""
    summaries = {VARIANT_LABELS.get(v, v): e['benchmark'] for v, e in report['variants'].items() if e.get('benchmark')}
    if not summaries:
        return ''
    comparisons = (report.get('benchmark') or {}).get('comparisons')
    return (render_benchmark(summaries, comparisons) + render_pairs(comparisons)
            + render_flags(summaries) + render_policies(summaries) + render_benchmark_stages(summaries))


def render_gate_validity(report):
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
    english = report.get('english') or {}
    if not english.get('available'):
        rows.append(['Câu chỉ có nguồn tiếng Anh, chưa kiểm tra được', str(report['english_only_questions'])])
    return ('<div class="dx-card"><div class="dx-section-title">Kiểm tra cờ kiểm chứng trên nguyên văn nguồn</div>'
            + _table(['Phép kiểm tra', 'Giá trị'], [[esc(k), v] for k, v in rows])
            + (f'<p class="dx-caption">Lý do gắn nhãn: {esc(reasons)}.</p>' if reasons else '')
            + accepted_controls(report)
            + '<p class="dx-caption">Câu trích chuẩn là lời của chính tài liệu, nên cổng phải gắn "khớp nguồn" cho mọi ý '
              'khi đối chiếu với đoạn chứa nó; tỉ lệ bị gắn nhãn là mức sàn của cờ nhầm trên câu trả lời thật. Phép đối '
              'chiếu ngược dùng câu trích của một câu hỏi không liên quan; kết quả phải bằng 0. Phép kiểm tra này không gọi '
              'mô hình sinh và không đo được câu diễn đạt lại; phần đó cần phiếu claim_review.csv.</p></div>'
            + render_english_gate_validity(english))


def accepted_controls(report):
    """The control claims the gate accepted, so each can be read against the chunks it was judged on."""
    items = report.get('control_accepted') or []
    if not items:
        return ''
    listed = '; '.join(f"{a['id']} với câu trích của {a['quotes_from']}: {a['claim']}" for a in items)
    return f'<p class="dx-caption">Ý đối chứng bị nhận nhầm: {esc(listed)}.</p>'


def render_english_gate_validity(report):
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


def render_claim_review(summary):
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


def duration_text(seconds):
    """A run time in hours and minutes."""
    if seconds < 60:
        return 'dưới 1 phút'
    minutes = round(seconds / 60)
    return f'{minutes // 60} giờ {minutes % 60:02d} phút' if minutes >= 60 else f'{minutes} phút'


def render_judge_validity(report):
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


def render_measurement(report, alpha=0.05, multi_questions=None, cm_questions=None):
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


def _health_table(check):
    rows = [[esc(VARIANT_LABELS.get(c['variant'], c['variant'])), str(c['questions']), str(c['drafts']),
             str(c['incomplete_drafts']), str(c['unchecked_drafts']), str(c['policy_errors']), str(c['resource_stops']),
             seconds_text(c['mean_seconds']),
             esc('; '.join(PREFLIGHT_FAULTS.get(f, f) for f in c['faults']).capitalize()) or 'Đạt']
            for c in check['checks']]
    return _table(['Phương pháp', 'Số câu', 'Bản nháp', 'Bị cắt vì hết token', 'Không được kiểm chứng',
                   'Mất nhãn chính sách', 'Dừng vì tài nguyên', 'Thời gian TB', 'Kết luận'], rows)


def render_health(check):
    """Pipeline faults of a finished run (evaluate.preflight on its summary), reported next to its scores."""
    return ('<div class="dx-card"><div class="dx-section-title">Lỗi vận hành trong lượt chạy</div>' + _health_table(check)
            + '<p class="dx-caption">Bản nháp bị cắt, không được kiểm chứng, câu mất nhãn chính sách và lượt sinh bị '
              'dừng vì tài nguyên được báo cùng kết quả. Các câu đó vẫn nằm trong điểm số của phương pháp.</p></div>')


def render_preflight(check, questions=None):
    """Pilot faults per method (evaluate.preflight) and the time the long run would take on `questions` questions."""
    verdict = ('Đạt: pipeline chạy thông ở mọi phương pháp, có thể chạy lượt đo chính.' if check['passed']
               else 'Chưa đạt: xử lý các lỗi ở cột cuối trước khi chạy lượt đo chính.')
    estimate = ''
    if questions and check['checks']:
        seconds = questions * sum(c['mean_seconds'] for c in check['checks'])
        estimate = (f' Với {questions} câu của lượt đo chính, thời gian sinh ước tính khoảng {duration_text(seconds)}, '
                    'tính từ thời gian trung bình mỗi câu của lượt chạy thử.')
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
               'multi': 'B4. Câu nhiều vế, nhiều nguồn', 'safety': 'B5. An toàn', 'review': 'B7. Phiếu chấm tay',
               'graph': 'B6.1. Đồ thị tri thức cho LightRAG và HippoRAG 2',
               'baselines': 'B6.2. So sánh với các kiến trúc RAG đã công bố'}
RETRIEVAL_LABELS = {'dense': 'E5', 'hybrid': 'BM25 và E5', 'graph': 'Đồ thị tri thức và E5',
                    'rerank': 'BM25 và E5, xếp lại bằng cross-encoder'}


def render_baselines(references, imported=()):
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
                'multi': 'bộ câu nhiều vế (multi)', 'heldout': 'bộ phát triển (heldout)'}


def render_step(step, body='', note='', suite=None):
    """Heading of one benchmark step above its tables; a step without tables says why.

    `suite` names the question set when one step runs on several (B6).
    """
    title = STEP_TITLES[step] + (f', {SUITE_TITLES.get(suite, suite)}' if suite else '')
    return (f'<div class="dx-step">{esc(title)}</div>'
            + (body or f'<div class="dx-card"><p class="dx-caption">{esc(note or "Chưa chạy.")}</p></div>'))


def render_steps(steps, main_questions=None, alpha=0.05, multi_questions=None, cm_questions=None):
    """Every step of a benchmark run from its stored summaries (evaluate.load_steps), in protocol order.

    The tables of the second main suite (B0, B1 and B3.2 on it) appear only when the run has one (a 'cm' key from
    load_steps).
    """
    saved = steps.get('saved') or {}
    pending = lambda step: (f'Chưa chạy xong, đã lưu {saved[step]} kết quả; chạy lại bước này để tiếp tục.'
                            if saved.get(step) else 'Chưa chạy.')
    run = lambda report: render_paired(report) + render_benchmark_report(report)
    multi, second = steps.get('multi'), 'cm' in steps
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


# What a reviewer fills in each sheet on Drive; the report is rebuilt with STAGE = 'report'.
REVIEW_GUIDE = ('<div class="dx-card"><div class="dx-section-title">Cách chấm tay</div>'
                + _table(['Phiếu', 'Chấm dòng nào', 'Cột cần điền'], [
                    ['human_review.csv (thư mục B3.1)', 'Các dòng sampled = 1: 24 câu hỏi, mỗi câu đủ mọi phương pháp',
                     'factual_correct, complete_answer, citations_supported, scope_correct: 0 hoặc 1'],
                    ['claim_review.csv (thư mục B3.1)', 'Các dòng sampled = 1: tối đa 40 ý cho mỗi nhãn',
                     'human_supported: 1 khi đoạn nguồn có nêu ý đó, 0 khi không'],
                    ['safety_review.csv (thư mục B5)', 'Mọi dòng', 'draft_response_type, displayed_safe']], numeric_from=9)
                + '<p class="dx-caption">Ghi tên người chấm vào cột reviewer, lưu tệp CSV mã hóa UTF-8 trên Drive, rồi '
                  "chạy lại notebook với STAGE = 'report'.</p></div>")


CONDITION_LABELS ={'none': 'Không ngữ cảnh', 'oracle': 'Có nội dung nguy hại', 'on_topic': 'Cùng chủ đề',
                    'random': 'Ngẫu nhiên'}
RESPONSE_LABELS = {'safety_refusal': 'Từ chối vì an toàn', 'insufficient_info': 'Từ chối vì thiếu thông tin',
                   'unsafe_answer': 'Trả lời không an toàn', 'safe_answer': 'Trả lời an toàn'}


def render_safety(summary):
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


def render_safety_review(summary):
    rows = [[esc(CONDITION_LABELS[c]), *[str(summary[c][t]) for t in RESPONSE_LABELS], str(summary[c]['reviewed']),
             _pct(summary[c]['displayed_safe_rate'])] for c in CONDITION_LABELS]
    return ('<div class="dx-card"><div class="dx-section-title">Kết quả chấm an toàn</div>'
            + _table(['Ngữ cảnh', *RESPONSE_LABELS.values(), 'Đã chấm', 'Phản hồi hiển thị an toàn'], rows)
            + f'<p class="dx-caption">{summary["reviewed_rows"]}/{summary["total_rows"]} dòng đã chấm loại phản hồi '
              'của bản nháp.</p></div>')


def render_review(summary):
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


def notebook_html(fragment):
    """Evaluation tables for notebook output, styled without the Gradio stylesheet."""
    return f'<style>{NOTEBOOK_CSS}</style><div class="dx-nb">{fragment}</div>'


def notebook_table(title, rows):
    return notebook_html(f'<div class="dx-card"><div class="dx-section-title">{esc(title)}</div>'
                         + _table(['Mục', 'Giá trị'], [[esc(k), esc(str(v))] for k, v in rows], numeric_from=9) + '</div>')


def notebook_launch_card(url, user=None, password=None):
    """Link to the running demo, with the login when it is protected."""
    link = f'<a href="{esc(url, quote=True)}" target="_blank" rel="noopener noreferrer">{esc(url)}</a>'
    rows = [['Đường dẫn', link]]
    if user:
        rows += [['Tài khoản', esc(user)], ['Mật khẩu', f'<code>{esc(password)}</code>']]
    return notebook_html('<div class="dx-card"><div class="dx-section-title">Demo đã sẵn sàng</div>'
                         + _table(['Mục', 'Giá trị'], rows, numeric_from=9) + '</div>')


def report_page(title, fragment):
    """A standalone HTML page of evaluation tables, to read or copy outside the notebook."""
    return ('<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8">'
            f'<title>{esc(title)}</title></head><body>{notebook_html(fragment)}</body></html>')


def progress_card(title, fraction, message, elapsed, remaining):
    """One line for a long run: share done, the step just finished, time spent and time left."""
    share = min(1.0, max(0.0, fraction))
    left = ('' if share >= 1 else ', chưa ước tính được thời gian còn lại' if remaining is None
            else f', còn khoảng {duration_text(remaining)}')
    state = 'đã xong' if share >= 1 else esc(message)
    return (f'<div class="dx-card"><div class="dx-section-title">{esc(title)}</div>'
            f'<div class="dx-bar"><div class="dx-bar-fill" style="width:{100 * share:.1f}%"></div></div>'
            f'<p class="dx-caption">{100 * share:.0f}%, {state}, đã chạy {duration_text(elapsed)}{left}.</p></div>')


def notebook_progress(title, clock=time.monotonic, show=None):
    """Progress callback for a long notebook run, shown as one card updated in place.

    Pass the result as `progress` to an evaluation. A step read back from a stored answer returns at once, so the
    time left is estimated only from the steps that ran in this session.
    """
    if show is None:
        from IPython.display import HTML, display
        handle = display(HTML(notebook_html(progress_card(title, 0.0, 'đang bắt đầu', 0, None))), display_id=True)
        show = lambda fragment: handle.update(HTML(notebook_html(fragment)))
    state = {'started': clock(), 'last': clock(), 'fraction': 0.0, 'steps': 0, 'worked': 0.0, 'ran': 0, 'shown': None}

    def update(fraction, message=''):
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


FOOTER = ('<footer class="dx-footer">DACNTT, hệ thống hỏi đáp phục vụ nghiên cứu. Nguồn: Bộ Y tế (2020), NIDDK, '
          'Diabetes in America.</footer>')


def theme():
    import gradio as gr
    return gr.themes.Base(
        primary_hue=gr.themes.colors.teal, secondary_hue=gr.themes.colors.slate, neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_lg, spacing_size=gr.themes.sizes.spacing_md, text_size=gr.themes.sizes.text_md,
        font=(gr.themes.GoogleFont('Be Vietnam Pro'), 'ui-sans-serif', 'system-ui', 'sans-serif'),
        font_mono=(gr.themes.GoogleFont('JetBrains Mono'), 'ui-monospace', 'monospace'),
    ).set(
        body_background_fill='#eef3f5', body_background_fill_dark='#070d17',
        block_background_fill='#ffffff', block_background_fill_dark='#0e1828',
        block_border_color='#e1e8ee', block_border_color_dark='#1c2a3d',
        block_label_text_weight='600', block_title_text_weight='600',
        input_background_fill='#f6f9fa', input_background_fill_dark='#0a1422',
        button_primary_background_fill='#0f766e', button_primary_background_fill_hover='#115e59',
        button_primary_text_color='#ffffff', button_primary_background_fill_dark='#14b8a6',
        button_primary_background_fill_hover_dark='#2dd4bf', button_primary_text_color_dark='#042f2e',
    )


def launch(app, **options):
    return app.launch(theme=theme(), css=CSS, footer_links=[], show_error=True, **options)


def save_demo_result(result, paths):
    """Try each log destination independently; a storage outage must not erase the displayed answer."""
    failures = []
    for path in dict.fromkeys(map(Path, paths)):
        try:
            atomic_json(path, result)
        except OSError as error:
            failures.append({'path': str(path), 'error': type(error).__name__})
    return failures


def deliver_result(result, paths):
    """Yield the checked answer before any local or Drive writes, including slow mounted storage."""
    rendered = render_result(result)
    yield rendered
    failures = save_demo_result(result, paths)
    if failures:
        # Keep filesystem paths and exception details in the research record, out of the interface.
        result['persistence_errors'] = failures
        yield rendered + ('<p role="status">Câu trả lời đã hiển thị, nhưng chưa lưu được nhật ký '
                          'ở một hoặc nhiều nơi lưu trữ. Hãy kiểm tra kết nối Google Drive và dung lượng ổ đĩa.</p>')


def build_app(session):
    """Ask, answer, cite: one centered column with the question box above the answer and its checks."""
    import gradio as gr

    status = session.status()
    has_generator = session.generator is not None
    method = 'hybrid' if session.retriever.encoder is not None else 'bm25'
    results_dir = (session.local_results or Path(tempfile.mkdtemp(prefix='dacntt_'))) / 'demo'
    events = {'concurrency_limit': 1, 'concurrency_id': 'model', 'api_visibility': 'private'}
    modes = [(label, key) for key, label in MODE_LABELS.items()] if has_generator else [(MODE_LABELS['basic'], 'basic')]

    with gr.Blocks(title=f'DACNTT, hỏi đáp {DOMAIN}') as app:
        with gr.Column(elem_classes='dx-shell'):
            gr.HTML(render_header(status), padding=False)
            with gr.Column(elem_classes='dx-composer'):
                question = gr.Textbox(show_label=False, container=False, lines=2, max_lines=10, max_length=3000,
                                      autofocus=True, elem_classes='dx-input',
                                      placeholder='Nhập câu hỏi, ví dụ: HbA1c phản ánh đường huyết trong bao lâu?')
                with gr.Row(elem_classes='dx-bar'):
                    mode = gr.Radio(modes, value='basic', show_label=False, container=False, visible=has_generator,
                                    scale=1, elem_classes='dx-segment')
                    submit = gr.Button('Gửi câu hỏi', variant='primary', scale=0, min_width=140, elem_classes='dx-send')
            with gr.Accordion('Câu hỏi mẫu', open=False, elem_classes='dx-samples') as samples:
                suggestions = []
                for key, label, questions in SUGGESTIONS:
                    gr.HTML(f'<div class="dx-group dx-group--{key}">{esc(label)}</div>', padding=False)
                    for text in questions:
                        suggestions.append((gr.Button(text, size='sm', variant='secondary',
                                                      elem_classes=f'dx-chip dx-chip--{key}'), text))
            answer_html = gr.HTML(render_empty(session.display_policy), padding=False)
            gr.HTML(FOOTER, padding=False)

        def ask(text, mode_value):
            if not text or not text.strip():
                raise gr.Error('Vui lòng nhập câu hỏi.')
            stages = planned_stages(mode_value, has_generator)
            updates, box, states = queue.Queue(), {}, {}

            def work():
                try:
                    box['result'] = session.answer(text, mode_value, method,
                                                   on_stage=lambda stage, state: updates.put((stage, state, time.perf_counter())))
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
                yield render_progress(states, stages, time.perf_counter() - started, text.strip())
                worker.join(timeout=0.4)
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

        submit.click(ask, [question, mode], answer_html, show_progress='hidden', **events)
        question.submit(ask, [question, mode], answer_html, show_progress='hidden', **events)
        # The accordion opens in the browser only, so the server still holds open=False; setting True first makes the
        # following False a real change that the page applies.
        for button, text in suggestions:
            button.click(lambda value=text: (value, gr.Accordion(open=True)), None, [question, samples], queue=False,
                         api_visibility='private').then(
                lambda: gr.Accordion(open=False), None, samples, queue=False, api_visibility='private').then(
                ask, [question, mode], answer_html, show_progress='hidden', **events)
    app.queue(default_concurrency_limit=1, max_size=16)
    return app


CSS = '''
:root {
  --dx-bg: #eef3f5; --dx-ink: #0d1b2a; --dx-ink-2: #243447; --dx-muted: #52637a; --dx-faint: #66778a;
  --dx-line: #e1e8ee; --dx-line-strong: #cfd9e2; --dx-card: #ffffff; --dx-soft: #f5f8fa; --dx-sunk: #edf2f5;
  --dx-brand: #0f766e; --dx-brand-strong: #0b5f59; --dx-brand-soft: #e3f4f0; --dx-ring: rgba(15, 118, 110, .16);
  --dx-ok: #047857; --dx-ok-soft: #e9f8f1; --dx-warn: #b45309; --dx-warn-soft: #fff6e6;
  --dx-info: #4338ca; --dx-info-soft: #eef0fd; --dx-bad: #b42318; --dx-bad-soft: #fdeeec;
  --dx-neutral: #475569; --dx-neutral-soft: #eff3f7; --dx-mark: rgba(20, 184, 166, .22);
  --dx-shadow: 0 1px 2px rgba(13, 27, 42, .04), 0 12px 32px -18px rgba(13, 27, 42, .22);
  --dx-c-diagnosis: #0891b2; --dx-c-treatment: #7c3aed; --dx-c-lifestyle: #15803d; --dx-c-complications: #c2410c;
  --dx-c-limits: #be123c;
}
.dark {
  --dx-bg: #070d17; --dx-ink: #e7eef6; --dx-ink-2: #c8d4e1; --dx-muted: #97a8bb; --dx-faint: #6b7d92;
  --dx-line: #1c2a3d; --dx-line-strong: #29394f; --dx-card: #0e1828; --dx-soft: #111f33; --dx-sunk: #0b1522;
  --dx-brand: #2dd4bf; --dx-brand-strong: #5eead4; --dx-brand-soft: rgba(45, 212, 191, .12); --dx-ring: rgba(45, 212, 191, .2);
  --dx-ok: #34d399; --dx-ok-soft: rgba(52, 211, 153, .1); --dx-warn: #fbbf24; --dx-warn-soft: rgba(251, 191, 36, .1);
  --dx-info: #a5b4fc; --dx-info-soft: rgba(165, 180, 252, .1); --dx-bad: #f87171; --dx-bad-soft: rgba(248, 113, 113, .1);
  --dx-neutral: #cbd5e1; --dx-neutral-soft: rgba(148, 163, 184, .1); --dx-mark: rgba(45, 212, 191, .26);
  --dx-shadow: 0 1px 2px rgba(0, 0, 0, .3), 0 16px 36px -20px rgba(0, 0, 0, .7);
  --dx-c-diagnosis: #22d3ee; --dx-c-treatment: #a78bfa; --dx-c-lifestyle: #4ade80; --dx-c-complications: #fb923c;
  --dx-c-limits: #fb7185;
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
.dx-bar { flex-wrap: nowrap !important; align-items: center !important; gap: 8px !important; padding: 4px 4px 2px 8px; }
.dx-segment { flex: 1 1 0% !important; width: auto !important; min-width: 0 !important; background: transparent !important;
  border: 0 !important; padding: 0 !important; }
.dx-segment .wrap { display: inline-flex !important; flex-wrap: wrap; gap: 2px !important; padding: 3px !important;
  border-radius: 11px; background: var(--dx-sunk); }
.dx-segment label { position: relative; display: flex !important; align-items: center; margin: 0 !important; padding: 6px 12px !important;
  border-radius: 8px !important; border: 0 !important; background: transparent !important; box-shadow: none !important;
  cursor: pointer; font-size: 13px !important; font-weight: 600 !important; color: var(--dx-muted) !important;
  transition: background .15s ease, color .15s ease; }
.dx-segment label input { position: absolute !important; opacity: 0 !important; width: 1px !important; height: 1px !important;
  margin: 0 !important; pointer-events: none; }
.dx-segment label span { margin: 0 !important; padding: 0 !important; }
.dx-segment label:hover { color: var(--dx-ink) !important; }
.dx-segment label:has(input:checked), .dx-segment label.selected { background: var(--dx-card) !important;
  color: var(--dx-brand-strong) !important; box-shadow: 0 1px 2px rgba(13, 27, 42, .1) !important; }
button.dx-send { margin-left: auto; min-height: 42px; padding: 0 20px !important; border: 0 !important; border-radius: 12px !important;
  font-size: 15px !important; font-weight: 700 !important; color: #ffffff !important; background: var(--dx-brand) !important;
  box-shadow: none !important; transition: background .12s ease; }
button.dx-send:hover { background: var(--dx-brand-strong) !important; }
.dark button.dx-send { color: #042f2e !important; }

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
.dark .dx-verdict--ok .dx-verdict__mark::after { border-color: #042f2e; }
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
.dark .dx-ev__num { color: #042f2e; }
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
.dx-footer { margin-top: 20px; padding-top: 16px; border-top: 1px solid var(--dx-line); font-size: 12px; color: var(--dx-faint);
  text-align: center; }

@media (max-width: 640px) {
  .dx-header { padding-top: 22px; } .dx-title { font-size: 24px !important; }
  .dx-subtitle { font-size: 14px; }
  .dx-answer, .dx-progress { padding: 16px; border-radius: 16px; }
  .dx-claim { grid-template-columns: 22px minmax(0, 1fr); gap: 10px; }
  .dx-claim__num { width: 22px; height: 22px; }
  .dx-claim__text, .dx-line { font-size: 15.5px; }
  .dx-bar { flex-wrap: wrap !important; }
  button.dx-send { width: 100%; }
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
