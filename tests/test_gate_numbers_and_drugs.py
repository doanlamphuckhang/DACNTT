"""Gate rules on heading numbers, claims about another drug, lead-in spans and claim splits.

Synthetic backends only; no model inference.
"""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'src'),
               str(Path(__file__).resolve().parents[1] / 'colab')]
import answer_checks as checks
import claim_gate as gate
from evidence_units import split_units
import nli_verifier as nli
from verify import ClaimGate, claim_blocks, evidence_selection

SOURCE = 'Bộ Y tế 2020, Hướng dẫn chẩn đoán và điều trị ĐTĐ típ 2'
TABLE15 = 'Hướng dẫn ĐTĐ típ 2 (2020) / Bảng 15: Sinh khả dụng của các loại insulin'
TABLE13 = 'Hướng dẫn ĐTĐ típ 2 (2020) / Bảng 13: Tóm tắt ưu nhược điểm của các thuốc viên hạ glucose máu'
LIFESTYLE = 'PHẦN 4: ĐIỀU TRỊ / 5. Tư vấn và hỗ trợ thay đổi lối sống'
REGULAR = 'Loại insulin: Human regular | Khởi đầu tác dụng: 30-60 phút | Đỉnh tác dụng: 2 giờ | Thời gian kéo dài tác dụng: 6-8 giờ'
NPH = 'Loại insulin: Human NPH | Khởi đầu tác dụng: 2-4 giờ | Đỉnh tác dụng: 6 -7 giờ | Thời gian kéo dài tác dụng: 10-20 giờ'
GLARGINE = 'Loại insulin: Insulin glargine | Khởi đầu tác dụng: 30-60 phút | Đỉnh tác dụng: Không đỉnh | Thời gian kéo dài tác dụng: 24 giờ'
SULFONYLUREA = 'Nhóm thuốc: Sulfonylurea | Cơ chế tác dụng: Kích thích tiết insulin | Nhược điểm: Hạ glucose máu Tăng cân'
BIGUANIDE = ('Nhóm thuốc: Biguanide | Cơ chế tác dụng: Giảm sản xuất glucose ở gan | Ưu điểm: Dùng đơn độc không gây hạ '
             'glucose máu Không thay đổi cân nặng, có thể giảm cân')
WALKING = 'Nên đi bộ tổng cộng 150 phút mỗi tuần, không nên ngưng luyện tập 2 ngày liên tiếp.'


def documents(*items):
    return [{'citation_id': i + 1, 'chunk_id': f'chunk-{i + 1}', 'title': title, 'source_label': SOURCE, 'language': 'vi',
             'text': text} for i, (title, text) in enumerate(items)]


class Backend:
    """Every pair neutral, apart from the start-up probes and the hypotheses or premise parts listed."""

    def __init__(self, entail=(), contradict=()):
        self.entail, self.contradict = set(entail), tuple(contradict)

    def count(self, premise, hypothesis):
        return 20

    def check_padding_contract(self):
        return {'padding_invariance': True}

    def probabilities(self, pairs):
        probes = {(p['premise'], p['hypothesis']): p for p in gate.PROBES}
        scores = []
        for premise, hypothesis in pairs:
            probe = probes.get((premise, hypothesis))
            if probe:
                scores.append([0.95, 0.03, 0.02] if probe['expected'] == 'supported' else [0.04, 0.90, 0.06])
            elif any(part in premise for part in self.contradict):
                scores.append([0.04, 0.06, 0.90])
            elif hypothesis in self.entail:
                scores.append([0.95, 0.03, 0.02])
            else:
                scores.append([0.04, 0.90, 0.06])
        return scores


def review(docs, answer, backend=None):
    checker = ClaimGate(backend or Backend(entail=[answer]))
    return checker.verify('Câu hỏi', 'Câu hỏi', answer, True, evidence_selection(docs), review=True)


class HeadingNumberTests(unittest.TestCase):
    """Notes 1 and 2: a number of the heading names the source; it does not state a value."""

    def test_numbers_naming_the_source_are_told_from_values(self):
        heading = f'{SOURCE} / {LIFESTYLE}'
        values = lambda text: gate.numbers(gate.stated_values(text, heading))
        self.assertEqual(values('Theo Bộ Y tế 2020, người bệnh ĐTĐ típ 2 nên đo 2 lần mỗi ngày.'), {'2'})
        self.assertEqual(values('Theo hướng dẫn năm 2020 (2020), Phần 4 nêu 4 ngày.'), {'4'})
        self.assertEqual(values('Người bệnh đái tháo đường type 2 dùng SGLT-2 và GLP-1.'), set())
        self.assertEqual(values('Đi bộ tổng cộng 2020 phút mỗi tuần trong 5 ngày.'), {'2020', '5'})
        # Without a heading only name digits are left out; a hyphen after a unit is a range, not a name.
        self.assertEqual(gate.numbers(gate.stated_values('Thuốc ức chế DPP-4 dùng 2 lần.', '')), {'2'})
        self.assertEqual(gate.numbers(gate.stated_values('Liều mỗi ngày: 40mg-320 mg, chia uống 2-3 lần', '')),
                         {'40', '320', '2', '3'})

    def test_a_heading_number_does_not_state_a_changed_value(self):
        docs = documents((LIFESTYLE, WALKING))
        for days, flagged in (('2', False), ('4', True), ('5', True)):
            claim = f'Người bệnh không nên ngưng luyện tập {days} ngày liên tiếp.'
            planned = gate.plan_claims(claim, evidence_selection(docs))[0]
            unit = next(p for p in planned['premises'] if p['kind'] == 'unit')
            self.assertEqual('number_not_in_premise' in gate.premise_flags(claim, unit), flagged, days)

    def test_heading_numbers_are_not_read_as_another_comparison(self):
        """"2-4 mmHg" under a heading with "típ 2" and "PHẦN 4" is no conflict."""
        docs = documents(('PHẦN 4: ĐIỀU TRỊ / 6.1.3. Điều trị:',
                          'Nhóm thuốc GLP-1 RA và Ức chế SGLT2 còn có tác dụng giảm nhẹ huyết áp, có thể cân nhắc.'))
        claim = 'Thuốc ức chế SGLT2 gây giảm huyết áp khoảng 2-4 mmHg.'
        verdict = review(docs, claim, Backend())['claims'][0]
        self.assertNotIn('comparator_mismatch', verdict['flags'])
        self.assertEqual((verdict['status'], verdict['nearest']['relation'], verdict['nearest']['differences']),
                         ('unconfirmed', 'closest', ['number_not_in_premise']))

    def test_a_range_is_not_accepted_as_a_point_value_because_the_title_holds_the_number(self):
        docs = documents((TABLE15, REGULAR), (TABLE15, NPH), (TABLE15, GLARGINE))
        claim = 'Insulin NPH khởi đầu tác dụng sau 2 giờ.'
        verdict = review(docs, claim)['claims'][0]
        self.assertEqual((verdict['binding'], verdict['status']), ('unbound', 'unconfirmed'))
        self.assertEqual((verdict['nearest']['relation'], verdict['nearest']['citation_id']), ('closest', 2))
        right = review(docs, 'Insulin regular có đỉnh tác dụng 2 giờ.')['claims'][0]
        self.assertEqual((right['binding'], right['status'], right['supporting_units']), ('bound', 'supported', [(1, 0)]))

    def test_an_unbound_claim_shows_the_row_it_names(self):
        docs = documents((TABLE15, REGULAR), (TABLE15, NPH), (TABLE15, GLARGINE))
        verdict = review(docs, 'Insulin glargine có đỉnh tác dụng 2 giờ.')['claims'][0]
        self.assertEqual((verdict['status'], verdict['nearest']['citation_id'], verdict['nearest']['differences']),
                         ('conflict', 3, ['value_not_in_row']))
        outcome = review(docs, 'Insulin glargine có đỉnh tác dụng 2 giờ.')
        sentence = outcome['review']['blocks'][0]['sentences'][0]
        self.assertEqual((sentence['relation'], [e['text'] for e in sentence['evidence']]), ('differs', [GLARGINE]))
        # Two rows named: no single row to show.
        both = gate.bind_claim('Insulin glargine và insulin NPH có đỉnh tác dụng 3 giờ.', evidence_selection(
            documents((TABLE15, REGULAR.replace('2 giờ', '3 giờ')), (TABLE15, NPH), (TABLE15, GLARGINE))))
        self.assertNotIn('named_row', both)

    def test_a_row_labelled_by_a_number_of_the_title_is_bound(self):
        title = 'Hướng dẫn ĐTĐ típ 2 (2020) / Bảng Phân mức độ hạ glucose huyết'
        docs = documents((title, 'Mức 1 | Tiêu chí glucose huyết: Glucose <70 mg/dL (3,9 mmol/L) và ≥54 mg/dL (3,0 mmol/L)'),
                         (title, 'Mức 2 | Tiêu chí glucose huyết: Glucose <54 mg/dL (3,0 mmol/L)'))
        verdict = review(docs, 'Hạ glucose huyết mức 2 khi glucose <54 mg/dL (3,0 mmol/L).')['claims'][0]
        self.assertEqual((verdict['binding'], verdict['status'], verdict['supporting_units']), ('bound', 'supported', [(2, 0)]))
        wrong = review(docs, 'Hạ glucose huyết mức 1 khi glucose <54 mg/dL (3,0 mmol/L).')['claims'][0]
        self.assertEqual(wrong['status'], 'conflict')

    def test_a_trailing_zero_does_not_make_another_number(self):
        self.assertEqual(checks.numbers('7,0 mmol/L; 10.0; 8,50%; 0,5; 1.000 kcal; 0.001'),
                         {'7', '10', '8.5', '0.5', '1.000', '0.001'})
        docs = documents(('PHẦN 2 / 1.1. Chẩn đoán', 'a) Glucose huyết tương lúc đói ≥ 126 mg/dL (hay 7 mmol/L) hoặc:'))
        outcome = review(docs, 'Glucose huyết tương lúc đói ≥ 126 mg/dL (hay 7,0 mmol/L).')
        self.assertEqual(outcome['check']['numbers_not_in_evidence'], [])
        self.assertEqual(outcome['claims'][0]['status'], 'supported')
        self.assertNotIn('number_not_in_premise', outcome['claims'][0]['flags'])
        self.assertEqual(gate.relation_conflicts('HbA1c dưới 7,0%', 'HbA1c dưới 7%'), [])


class OtherDrugTests(unittest.TestCase):
    """Notes 5 and 6: a passage about another drug neither refutes nor supports a claim."""

    def test_drug_names_cover_plurals_and_the_class_name_of_metformin(self):
        self.assertEqual(gate.drug_names('Sulfonylureas and statins'), {'sulfonylurea', 'statin'})
        self.assertEqual(gate.drug_names('Nhóm thuốc: Biguanide'), {'metformin'})

    def test_the_row_of_another_drug_class_is_not_shown_as_contradicting(self):
        """Bảng 13: the sulfonylurea row says nothing against "Metformin không gây tăng cân"."""
        claim = 'Metformin không gây tăng cân.'
        other = review(documents((TABLE13, SULFONYLUREA)), claim, Backend(contradict=['Sulfonylurea']))['claims'][0]
        self.assertEqual((other['status'], other['nearest']['relation'], other['nearest']['differences']),
                         ('unconfirmed', 'closest', ['name_not_in_premise']))
        # The class row of the drug itself still supports or refutes the claim.
        own = review(documents((TABLE13, SULFONYLUREA), (TABLE13, BIGUANIDE)), claim,
                     Backend(entail=[claim], contradict=['Sulfonylurea']))['claims'][0]
        self.assertEqual((own['status'], own['supporting_citations']), ('supported', [2]))
        false = review(documents((TABLE13, SULFONYLUREA), (TABLE13, BIGUANIDE)), 'Metformin gây tăng cân.',
                       Backend(contradict=['Biguanide']))['claims'][0]
        # NLI alone reads the biguanide row as refuting it; without a deterministic difference that is unconfirmed.
        self.assertEqual((false['status'], false['nearest']['relation'], false['nearest']['citation_id']),
                         ('unconfirmed', 'closest', 2))

    def test_a_sentence_on_another_drug_cannot_contradict_an_entailed_claim(self):
        entry = lambda index, probs, flags: {'citation_id': 1, 'kind': 'unit', 'unit_index': index, 'probs': list(probs),
                                             'flags': list(flags)}
        claim = {'binding': {'status': 'not_table'}, 'hypothesis': 'Metformin không gây tăng cân.'}
        entailing = entry(0, (0.95, 0.03, 0.02), [])
        other = entry(1, (0.02, 0.03, 0.95), ['name_not_in_premise', 'names_other_drug'])
        unnamed = entry(1, (0.02, 0.03, 0.95), ['name_not_in_premise'])
        self.assertEqual(gate.judge(claim, [entailing, other])['label'], 'supported')
        # A sentence naming no drug may still limit the statement beside it.
        self.assertEqual(gate.judge(claim, [entailing, unnamed])['label'], 'not_supported')


class SpanSupportTests(unittest.TestCase):
    """Note 6: a lead-in span reaching past the unit that holds the claim is not its source."""

    def test_only_the_shortest_entailing_span_supports_a_claim(self):
        span = lambda end, probs: {'citation_id': 1, 'kind': 'span', 'unit_index': None, 'unit_indices': [0, end],
                                   'probs': list(probs), 'flags': []}
        claim = {'binding': {'status': 'not_table'}, 'hypothesis': 'Dựa vào 1 trong 4 tiêu chí: glucose lúc đói từ 126 mg/dL.'}
        verdict = gate.judge(claim, [span(2, (0.93, 0.05, 0.02)), span(1, (0.95, 0.03, 0.02)), span(3, (0.90, 0.08, 0.02))])
        self.assertEqual((verdict['label'], verdict['supporting_units']), ('supported', [(1, 0), (1, 1)]))
        # A shorter span that does not entail the claim does not hide the one that does.
        verdict = gate.judge(claim, [span(1, (0.30, 0.60, 0.10)), span(2, (0.93, 0.05, 0.02))])
        self.assertEqual(verdict['supporting_units'], [(1, 0), (1, 2)])


class SplitTests(unittest.TestCase):
    """Note 7: parts of one idea that the splitters separated."""

    def test_a_part_after_a_semicolon_keeps_the_drug_of_its_sentence(self):
        self.assertEqual(checks.answer_parts('Metformin khởi đầu 500 mg mỗi ngày; liều tối đa 2000 mg mỗi ngày.'),
                         [('Metformin khởi đầu 500 mg mỗi ngày;', False), ('liều tối đa 2000 mg mỗi ngày.', True)])
        docs = documents(('PHỤ LỤC 01 / 1. Sulfonylurea', 'Liều tối đa 2000 mg mỗi ngày.'))
        first, second = gate.plan_claims('Metformin khởi đầu 500 mg mỗi ngày; liều tối đa 2000 mg mỗi ngày.',
                                         evidence_selection(docs))
        self.assertNotIn('context', first)
        self.assertEqual(second['context'], 'Metformin khởi đầu 500 mg mỗi ngày;')
        verdict = review(docs, 'Metformin khởi đầu 500 mg mỗi ngày; liều tối đa 2000 mg mỗi ngày.',
                         Backend(entail=['liều tối đa 2000 mg mỗi ngày.']))['claims'][1]
        self.assertEqual(verdict['status'], 'unconfirmed')
        self.assertIn('name_not_in_premise', verdict['flags'])
        # A part naming its own drug is checked on that drug alone; bullets ending in a semicolon are separate lines.
        own = gate.plan_claims('Metformin khởi đầu liều thấp mỗi ngày; sulfonylurea cũng khởi đầu liều thấp.',
                               evidence_selection(docs))[1]
        unit = next(p for p in own['premises'] if p['kind'] == 'unit')
        self.assertNotIn('name_not_in_premise', gate.premise_flags(own['hypothesis'], unit, own['body'], own['context']))
        lines = gate.plan_claims('- Metformin khởi đầu liều thấp mỗi ngày;\n- sulfonylurea khởi đầu liều thấp mỗi ngày.',
                                 evidence_selection(docs))
        self.assertNotIn('context', lines[1])

    def test_bullets_written_at_the_depth_of_their_lead_in_stay_its_items(self):
        answer = '- Metformin:\n- Liều khởi đầu 500 mg mỗi ngày.\n- Liều tối đa 2000 mg mỗi ngày.'
        claims = ['Metformin: Liều khởi đầu 500 mg mỗi ngày.', 'Metformin: Liều tối đa 2000 mg mỗi ngày.']
        self.assertEqual(nli.claims_from_answer(answer), claims)
        blocks = claim_blocks(answer, claims)
        self.assertEqual([s['claim'] for b in blocks for s in b['sentences']], [None, 0, 1])
        two = '- Metformin:\n- Khởi đầu liều thấp mỗi ngày.\n- Sulfonylurea:\n- Khởi đầu liều thấp mỗi ngày.'
        self.assertEqual(nli.claims_from_answer(two), ['Metformin: Khởi đầu liều thấp mỗi ngày.',
                                                       'Sulfonylurea: Khởi đầu liều thấp mỗi ngày.'])
        # A plain line still ends the list, and plain bullets stay separate claims.
        after = answer + '\nNgười bệnh cần tái khám định kỳ.'
        self.assertEqual(nli.claims_from_answer(after)[-1], 'Người bệnh cần tái khám định kỳ.')
        self.assertEqual(nli.claims_from_answer('- Ăn 15 gram glucose ngay.\n- Đợi 15 phút rồi đo lại.'),
                         ['Ăn 15 gram glucose ngay.', 'Đợi 15 phút rồi đo lại.'])

    def test_a_long_source_line_is_cut_between_its_list_items(self):
        """The cap cut "+ Giảm huyết áp | khoảng 2-4 mmHg", so no unit held the sentence a claim restated."""
        filler = ' '.join(f'- Lợi ích thứ {i} của thuốc được ghi nhận trong các thử nghiệm lâm sàng lớn' for i in range(1, 6))
        text = (f'Thuốc có cơ chế tác dụng độc lập với insulin nên có thể: {filler} - Nhu cầu: 20 - 25% tổng năng lượng '
                '- Kiểm soát các yếu tố nguy cơ tim mạch: + Kiểm soát cân nặng, giảm khoảng 3kg + Giảm huyết áp khoảng '
                '2-4 mmHg - Bên cạnh đó thuốc còn có tác dụng trên hệ thống tim mạch- thận.')
        self.assertGreater(len(text), 500)
        units = split_units(text)
        texts = [u['text'] for u in units]
        self.assertTrue(all(text[u['start']:u['end']] == u['text'] for u in units))
        self.assertIn('+ Giảm huyết áp khoảng 2-4 mmHg', texts)
        self.assertIn('- Nhu cầu: 20 - 25% tổng năng lượng', texts)
        self.assertIn('- Bên cạnh đó thuốc còn có tác dụng trên hệ thống tim mạch- thận.', texts)
        # A line under the cap is left whole, and a long sentence without items is cut at a clause mark.
        short = 'Lợi ích gồm: - Giảm cân - Giảm huyết áp khoảng 2-4 mmHg.'
        self.assertEqual([u['text'] for u in split_units(short)], [short])
        clauses = ', '.join(f'mệnh đề thứ {i} của một câu rất dài không có dấu chấm' for i in range(1, 14)) + '.'
        pieces = [u['text'] for u in split_units(clauses)]
        self.assertTrue(len(pieces) > 1 and all(len(p) <= 500 for p in pieces))
        self.assertTrue(all(p.endswith(',') for p in pieces[:-1]))


if __name__ == '__main__':
    unittest.main()
