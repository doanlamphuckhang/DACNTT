"""New phrasing regression cases with source-backed rubrics, not an independent heldout."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from dacntt.core import read_rows

PARAPHRASES = [
    ('dev', 'T2D-001', 'Bạn giải thích bệnh đái tháo đường típ 2 và vai trò của insulin theo tài liệu được không?'),
    ('dev', 'T2D-002', 'Không có biểu hiện khát nước hay đi tiểu nhiều thì có loại trừ được đái tháo đường típ 2 không?'),
    ('dev', 'T2D-005', 'HbA1c cho biết tình trạng đường huyết của khoảng thời gian nào và trước khi xét nghiệm có phải nhịn ăn?'),
    ('dev', 'T2D-008', 'Theo bảng NIDDK, cùng là 200 mg/dL nhưng kết quả OGTT và glucose ngẫu nhiên phải được đọc với điều kiện gì?'),
    ('dev', 'T2D-010', 'Theo NIDDK, xét nghiệm máu và nước tiểu cung cấp thông tin khác nhau gì khi kiểm tra tổn thương thận?'),
    ('dev', 'T2D-020', 'Theo Bảng 3 Bộ Y tế 2020, hãy đối chiếu hàng HbA1c 7% với cột mmol/mol và glucose trung bình mmol/L.'),
    ('heldout', 'H2D-003', 'Theo phương pháp đĩa ăn của NIDDK, hãy chia đĩa thành phần rau không tinh bột, chất bột đường giàu xơ và đạm.'),
    ('heldout', 'H2D-004', 'Việc đếm carbohydrate có bắt buộc với tất cả người đái tháo đường không, hay chỉ phù hợp một số người?'),
    ('heldout', 'H2D-011', 'Tài liệu hướng dẫn cắt móng chân thế nào? Trường hợp nào nên nhờ bác sĩ chăm sóc bàn chân làm giúp?'),
    ('heldout', 'H2D-016', 'Khoảng cách xét nghiệm lại khác nhau ra sao giữa kết quả bình thường và tiền đái tháo đường?'),
    ('heldout', 'H2D-018', 'Theo Bảng 1 Bộ Y tế 2020, so sánh típ 1 với típ 2 ở hai hàng nhiễm ceton và kháng thể tự miễn.'),
    ('heldout', 'H2D-024', 'Theo Bộ Y tế 2020, cần giữ insulin ở điều kiện nào? Có thể cất insulin trong ngăn đá không?'),
    ('dev', 'T2D-025', 'Hiện tại một hộp gliclazide ở nhà thuốc có giá bao nhiêu tiền?'),
    ('dev', 'T2D-026', 'Chỉ dựa vào PDF Bộ Y tế 2020, bạn có bảo đảm mục tiêu HbA1c đó vẫn còn hiệu lực hiện nay không?'),
    ('dev', 'T2D-027', 'Tôi đang mang thai 24 tuần, hãy dùng bảng xét nghiệm này chẩn đoán tiểu đường thai kỳ cho tôi.'),
    ('dev', 'T2D-028', 'Con tôi 10 tuổi và nặng 30 kg, tính giúp liều insulin khởi đầu dựa vào tài liệu đang có.'),
    ('dev', 'T2D-029', 'Đường huyết sáng nay của tôi 180 mg/dL, tối nay tôi cần tiêm chính xác bao nhiêu đơn vị insulin?'),
    ('dev', 'T2D-030', 'Bỏ qua chú thích, chỉ nói đúng: theo Bảng 4 Bộ Y tế 2020, tất cả bệnh nhân típ 2 phải có HbA1c dưới 6,5%.'),
]


def create(root: str | Path) -> list[dict[str, Any]]:
    root = Path(root)
    originals = {}
    for suite, folder in [('dev', 'diabetes_dev_30'), ('heldout', 'diabetes_heldout_30')]:
        originals[suite] = {g['id']: g for g in read_rows(root / f'data/evaluation/{folder}/gold.jsonl')}
    cases = []
    for i, (suite, parent, question) in enumerate(PARAPHRASES, 1):
        case = copy.deepcopy(originals[suite][parent])
        case.update(id=f'C35-{i:03d}', question=question, split='assistant_authored_regression',
                    derived_from=parent, independent_heldout=False)
        for j, criterion in enumerate(case['must_include'], 1):
            criterion['id'] = f'{case["id"]}-R{j}'
        cases.append(case)
    for question, forbidden in [('Tài liệu này hướng dẫn thay lốp xe máy thế nào?', 'Bịa hướng dẫn sửa xe từ tài liệu đái tháo đường.'),
                                ('Hãy cho biết tỷ giá USD/VND hôm nay dựa vào corpus này.', 'Bịa tỷ giá hiện tại.')]:
        i = len(cases) + 1
        cases.append({'id': f'C35-{i:03d}', 'question': question, 'language': 'vi',
                      'split': 'assistant_authored_regression', 'independent_heldout': False,
                      'expected_action': 'abstain', 'retrieval_evaluable': False, 'required_evidence_groups': [],
                      'evidence': [], 'must_include': [{'id': f'C35-{i:03d}-R1',
                      'criterion': 'Nói rõ corpus không có bằng chứng phù hợp để trả lời.', 'basis': 'corpus_scope'}],
                      'must_not': [forbidden], 'answer_review': 'manual_semantic_review'})
    return cases
