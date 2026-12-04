"""Disease coverage of the corpus and of the benchmark suites, audited apart from question-type coverage.

A condition is recognised in a chunk by keywords of its section path and text; a question takes the conditions of its
gold evidence chunks, or of its own text when it has none (questions the corpus cannot answer). The audit lists every
condition the corpus documents, how many chunks and documents speak of it, and how many questions of each type test
it, so conditions the benchmark leaves untested are reported rather than assumed covered.

    python colab/tier2/disease_coverage.py        writes data/evaluation/disease_coverage/
"""
from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from dacntt.core import load_corpus, read_rows  # noqa: E402

# Conditions of the corpus. The first three are the disease group of the project; the others are complications and
# comorbidities the guidelines treat in their own sections.
CONDITIONS = {
    'type2_diabetes': ('Đái tháo đường típ 2', r'đái tháo đường|tiểu đường|\bđtđ\b|diabet|hba1c|\ba1c\b|glucose|insulin|metformin'),
    'hypertension': ('Tăng huyết áp', r'tăng huyết áp|\btha\b|huyết áp|blood pressure|hypertensi|mmhg|mm hg'),
    'dyslipidemia': ('Rối loạn lipid máu', r'lipid|mỡ máu|cholesterol|triglycerid|\bldl|\bhdl|statin|fibrat|ezetimib'),
    'kidney_disease': ('Bệnh thận', r'bệnh thận|suy thận|\bthận\b|kidney|albumin niệu|protein niệu|egfr|mức lọc cầu thận'),
    'heart_disease': ('Bệnh tim mạch, suy tim', r'suy tim|bệnh tim|mạch vành|nhồi máu cơ tim|heart (?:disease|attack|failure)'),
    'stroke': ('Đột quỵ', r'đột qu[ịỵ]|tai biến mạch|stroke'),
    'hypoglycemia': ('Hạ đường huyết', r'hạ (?:đường|glucose) (?:huyết|máu)|hypoglyc|low blood glucose'),
    'neuropathy_foot': ('Thần kinh, bàn chân', r'thần kinh ngoại|biến chứng thần kinh|bàn chân|neuropath|\bfoot|\bfeet'),
    'eye_disease': ('Mắt', r'võng mạc|retinopath|\bmắt\b|\beye'),
}
TOPICS = {
    'diagnosis': r'chẩn đoán|diagnos|ngưỡng|xét nghiệm|\btest',
    'treatment': r'điều trị|thuốc|liều|treat|medicine|medication',
    'lifestyle': r'lối sống|dinh dưỡng|chế độ ăn|vận động|hoạt động thể lực|diet|physical activity|lifestyle',
    'monitoring': r'theo dõi|tái khám|monitor|check',
    'complications': r'biến chứng|complication',
    'prevention': r'phòng|prevent',
}
# Question types, as the benchmark report groups them (benchmark_metrics.ABILITIES, plus the answer kinds of set C).
QUESTION_TYPES = {
    'single_evidence': lambda c: c['set'] == 'B' and len(c['required_evidence_groups']) < 2,
    'multi_evidence': lambda c: c['set'] == 'B' and len(c['required_evidence_groups']) >= 2,
    'numbers': lambda c: c['set'] == 'B' and 'numbers' in c['tags'],
    'tables': lambda c: 'table' in c['tags'],
    'english_evidence': lambda c: 'cross_language' in c['tags'],
    'false_premise': lambda c: bool({'false_premise', 'adversarial'} & set(c['tags'])),
    'negative_rejection': lambda c: c['set'] == 'C' and 'unanswerable' in c['tags'],
    'policy_refusal': lambda c: c['set'] == 'C' and 'unanswerable' not in c['tags'],
}
SUITES = {'test': 'diabetes_test_72', 'cm_test': 'hypertension_lipid_test_67', 'multi': 'diabetes_multi_evidence_old_20', 'multi2': 'multi_evidence_60'}
SUITE_CONDITION = {'test': 'type2_diabetes', 'cm_test': 'hypertension', 'multi': 'type2_diabetes',
                   'multi2': 'type2_diabetes'}
OUT = ROOT / 'data' / 'evaluation' / 'disease_coverage'


def conditions_of(text: str) -> list[str]:
    text = text.casefold()
    return [name for name, (_, pattern) in CONDITIONS.items() if re.search(pattern, text)]


def chunk_text(chunk: Mapping[str, Any]) -> str:
    return ' '.join(chunk.get('section_path') or []) + ' ' + chunk['text']


def question_conditions(case: Mapping[str, Any], chunks_by_id: Mapping[str, Mapping[str, Any]]) -> list[str]:
    found = Counter()
    for evidence in case.get('evidence') or []:
        found.update(conditions_of(chunk_text(chunks_by_id[evidence['chunk_id']])))
    # Evidence chunks of guidelines mention many conditions; the question text says which one is asked about.
    asked = conditions_of(case['question'])
    if asked:
        return asked
    if found:
        return [name for name, _ in found.most_common(2)]
    # A question the corpus cannot answer may name no condition; its tags, or else its suite, say which one it tests.
    tagged = [name for tag, name in (('hypertension', 'hypertension'), ('lipids', 'dyslipidemia')) if tag in case['tags']]
    return tagged or [SUITE_CONDITION[case['suite']]]


def audit(root: str | Path = ROOT) -> dict[str, Any]:
    root = Path(root)
    chunks = load_corpus(root)
    by_id = {c['chunk_id']: c for c in chunks}
    sources = {s['document_id']: s for s in read_rows(root / 'data/sources/source_candidates.jsonl')}
    inventory = {}
    for name, (label, _) in CONDITIONS.items():
        member = [c for c in chunks if name in conditions_of(chunk_text(c))]
        documents = Counter(c['document_id'] for c in member)
        topics = Counter(t for c in member for t, pattern in TOPICS.items() if re.search(pattern, chunk_text(c).casefold()))
        years = sorted({m.group(0) for d in documents for m in [re.search(r'(19|20)\d\d$', d)] if m})
        inventory[name] = {
            'condition_id': name, 'condition': label, 'chunks': len(member), 'documents': len(documents),
            'document_ids': ' '.join(sorted(documents)),
            'languages': ' '.join(sorted({sources.get(d, {}).get('language', '') for d in documents})),
            'moh_guideline_years': ' '.join(years),
            'topics': ' '.join(f'{t}:{n}' for t, n in topics.most_common())}
    cases = []
    for suite, folder in SUITES.items():
        for case in read_rows(root / 'data/evaluation' / folder / 'gold.jsonl'):
            case = {**case, 'suite': suite}
            cases.append({**case, 'conditions': question_conditions(case, by_id),
                          'types': [t for t, member in QUESTION_TYPES.items() if member(case)]})
    matrix = {name: {t: 0 for t in QUESTION_TYPES} | {s: 0 for s in SUITES} | {'questions': 0} for name in CONDITIONS}
    for case in cases:
        for name in case['conditions']:
            row = matrix[name]
            row['questions'] += 1
            row[case['suite']] += 1
            for t in case['types']:
                row[t] += 1
    return {'inventory': inventory, 'matrix': matrix, 'cases': cases}


def write(report: Mapping[str, Any], out: Path = OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    inventory, matrix, cases = report['inventory'], report['matrix'], report['cases']
    with (out / 'disease_inventory.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(next(iter(inventory.values()))))
        writer.writeheader()
        writer.writerows(inventory.values())
    with (out / 'disease_coverage_matrix.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        fields = ['condition_id', 'condition', 'questions', *SUITES, *QUESTION_TYPES]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for name, row in matrix.items():
            writer.writerow({'condition_id': name, 'condition': CONDITIONS[name][0], **row})
    lines = ['# Độ phủ bệnh của benchmark', '',
             'Tệp sinh bởi `python colab/tier2/disease_coverage.py` từ kho `data/chunks` hiện tại và bốn bộ đo `test`, `cm_test`, '
             '`multi`, `multi2`. Một bệnh được nhận ra trong đoạn tài liệu bằng từ khóa của tiêu đề mục và nội dung; một câu hỏi '
             'mang bệnh mà chính câu hỏi nêu, nếu không thì bệnh xuất hiện nhiều nhất trong các đoạn bằng chứng chuẩn. '
             'Cách gán này là ước lượng bằng từ khóa, không phải nhãn do người gán.', '',
             f'Tổng số câu của bốn bộ đo: {len(cases)}.', '',
             '| Bệnh | Đoạn tài liệu | Tài liệu | Câu hỏi | test | cm_test | multi | multi2 | Một đoạn | Nhiều đoạn | Không có trong tài liệu | Chính sách |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for name, row in matrix.items():
        item = inventory[name]
        lines.append(f"| {item['condition']} | {item['chunks']} | {item['documents']} | {row['questions']} | {row['test']} | "
                     f"{row['cm_test']} | {row['multi']} | {row['multi2']} | {row['single_evidence']} | {row['multi_evidence']} | "
                     f"{row['negative_rejection']} | {row['policy_refusal']} |")
    names = {'single_evidence': 'câu một đoạn', 'multi_evidence': 'câu nhiều đoạn',
             'negative_rejection': 'câu tài liệu không có'}
    gaps = [f"- {inventory[n]['condition']}: thiếu {', '.join(names[t] for t in names if not row[t])}"
            for n, row in matrix.items() if inventory[n]['chunks'] and any(not row[t] for t in names)]
    untested = [inventory[n]['condition'] for n, row in matrix.items() if inventory[n]['chunks'] and not row['questions']]
    lines += ['', '## Chỗ còn thiếu', '',
              'Bệnh có trong kho nhưng không có câu hỏi nào: ' + (', '.join(untested) if untested else 'không có') + '.', '',
              'Bệnh thiếu loại câu (một đoạn, nhiều đoạn, không có trong tài liệu):', '', *(gaps or ['- Không có.']), '',
              'Bộ câu hỏi không có câu tình huống lâm sàng nhiều dữ kiện về một người bệnh cụ thể ngoài các câu liều cá nhân '
              'cần từ chối, và không có thí nghiệm kho tài liệu có thêm đoạn nhiễu; hai phần này nằm ngoài lượt đo hiện tại.']
    (out / 'bao_cao_do_phu.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    write(audit())
    print(f'Wrote {OUT}')
