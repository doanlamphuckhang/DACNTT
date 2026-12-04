"""Unit tests for Claim Gate deterministic rules (numbers, drugs, clauses, rates, conflict scope, table cells)."""

import unittest
from dacntt.guardrails import checks
from dacntt.verification import gate
from dacntt.verification.evidence_units import split_units
from dacntt.verification import nli
from dacntt.verification.pipeline import ClaimGate, claim_blocks, evidence_selection


# Numbers and drug names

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
        # NPH binds via propagated range unit ('2', 'hour') and is blocked by comparator_unstated (eq vs range 2-4 giờ).
        self.assertEqual((verdict['binding'], verdict['status']), ('bound', 'unconfirmed'))
        self.assertIn('comparator_unstated', verdict['flags'])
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

    def test_only_the_last_sentence_of_a_line_ending_in_a_colon_opens_its_list(self):
        """The sentences before it answer the question on their own ("tại mỗi lần khám", "ít nhất mỗi năm"); read as
        part of the lead-in they had no label and were repeated in every item."""
        answer = ('Cần kiểm tra bàn chân tại mỗi lần khám. Ít nhất mỗi năm một lần cần khám bàn chân kỹ lưỡng. '
                  'Cần khám kỹ tại mỗi lần khám nếu có một trong các trường hợp sau:\n'
                  '- Mất cảm giác ở bàn chân\n- Từng có loét chân')
        lead_in = 'Cần khám kỹ tại mỗi lần khám nếu có một trong các trường hợp sau'
        claims = ['Cần kiểm tra bàn chân tại mỗi lần khám.', 'Ít nhất mỗi năm một lần cần khám bàn chân kỹ lưỡng.',
                  f'{lead_in}: Mất cảm giác ở bàn chân', f'{lead_in}: Từng có loét chân']
        self.assertEqual(nli.claims_from_answer(answer), claims)
        blocks = claim_blocks(answer, claims)
        self.assertEqual([[s['claim'] for s in b['sentences']] for b in blocks], [[0, 1, None], [2], [3]])
        self.assertEqual(blocks[0]['sentences'][2]['text'], lead_in + ':')
        # A one-sentence lead-in and a lead-in without items read as before.
        self.assertEqual(nli.claims_from_answer('Mục tiêu:\n- HbA1c < 7%.'), ['Mục tiêu: HbA1c < 7%.'])
        self.assertEqual(nli.claims_from_answer('Cần làm hai việc. Gồm các bước sau:'),
                         ['Cần làm hai việc.', 'Gồm các bước sau'])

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


# Clauses and rates


class RateWordTests(unittest.TestCase):
    """A translation may write one rate as "mỗi ngày", "hàng ngày", "per day", "every day" or "daily"."""

    def test_rate_words_give_one_unit(self):
        for text in ('đi bộ 10 phút mỗi ngày', 'đi bộ 10 phút hàng ngày', 'đi bộ 10 phút hằng ngày', '10 phút/ngày',
                     'walking 10 minutes every day', 'walking 10 minutes each day', 'walking 10 minutes per day',
                     'walking 10 minutes a day', 'walking 10 minutes daily'):
            self.assertEqual(dict(gate.quantities(text)), {'10': frozenset({'minute/day'})}, text)
        self.assertEqual(dict(gate.quantities('150 minutes weekly')), {'150': frozenset({'minute/week'})})

    def test_an_interval_is_not_a_rate(self):
        for text in ('xét nghiệm mỗi 3 tháng', 'a test every 3 months'):
            self.assertEqual(dict(gate.quantities(text)), {'3': frozenset({'month'})}, text)

    def test_round_trip_with_every_day_keeps_its_units(self):
        source = 'Ngay cả một lượng nhỏ hoạt động thể chất cũng có thể giúp ích, như đi bộ 10 phút mỗi ngày.'
        english = 'Even a small amount of physical activity can help, such as walking 10 minutes every day.'
        back = 'Ngay cả một lượng nhỏ hoạt động thể chất cũng có thể giúp ích, chẳng hạn như đi bộ 10 phút mỗi ngày.'
        self.assertEqual(gate.translation_failures(source, english, back), [])
        # A rate the translation drops or changes still fails.
        self.assertEqual(gate.translation_failures(source, english.replace(' every day', ''), back), ['units_changed'])
        self.assertEqual(gate.translation_failures(source, english.replace('every day', 'every week'), back),
                         ['units_changed'])


class EnglishNearestTests(unittest.TestCase):
    """A claim that English evidence does not confirm shows the English passage when it reads closer."""

    def settle(self, held, near):
        planned = [{'binding': {'status': 'not_table'}}]
        verdicts = [{'label': 'not_supported', 'reason': 'claim_not_verified', **({'nearest': held} if held else {})}]
        verdict = {'label': 'not_supported', 'reason': 'claim_not_verified', **({'nearest': near} if near else {})}
        ClaimGate._settle(planned, verdicts, 0, verdict, {'english': 'x'}, False, True)
        return verdicts[0]

    def test_closer_english_passage_replaces_the_vietnamese_one(self):
        vietnamese = {'citation_id': 1, 'kind': 'unit', 'unit_index': 9, 'probs': [0.11, 0.02, 0.87],
                      'relation': 'closest', 'differences': []}
        english = {'citation_id': 7, 'kind': 'window', 'unit_index': None, 'unit_indices': [0, 1, 2],
                   'probs': [0.51, 0.49, 0.0], 'relation': 'differs', 'differences': ['polarity_flipped']}
        shown = self.settle(vietnamese, english)['nearest']
        self.assertEqual((shown['citation_id'], shown['relation'], shown['differences']), (7, 'closest', []))
        self.assertEqual(self.settle(None, english)['nearest']['citation_id'], 7)

    def test_vietnamese_passage_stays_when_it_differs_or_reads_closer(self):
        english = {'citation_id': 7, 'kind': 'unit', 'unit_index': 2, 'probs': [0.3, 0.7, 0.0], 'relation': 'closest',
                   'differences': []}
        differs = {'citation_id': 1, 'kind': 'unit', 'unit_index': 9, 'probs': [0.1, 0.1, 0.8], 'relation': 'differs',
                   'differences': ['comparator_mismatch']}
        closer = {**differs, 'probs': [0.6, 0.3, 0.1], 'relation': 'closest', 'differences': []}
        self.assertEqual(self.settle(differs, english)['nearest'], differs)
        self.assertEqual(self.settle(closer, english)['nearest'], closer)
        self.assertNotIn('nearest', self.settle(None, None))


# Conflict scope

FASTING = ('Lưu ý: - Glucose huyết đói được đo khi BN nhịn ăn (không uống nước ngọt, có thể uống nước lọc, nước đun '
           'sôi để nguội) ít nhất 8 giờ (thường phải nhịn đói qua đêm từ 8 -14 giờ).')


DPP4 = ('Nhóm thuốc: Ức chế enzym DPP-4 | Cơ chế tác dụng: Ức chế DPP-4 Làm tăng GLP- 1 | Ưu điểm: Dùng đơn độc không '
        'gây hạ glucose máu Dung nạp tốt | Nhược điểm: Giảm HbA1c 0,5 – 1% Có thể gây dị ứng, ngứa, nổi mề đay, phù '
        'Chưa biết tính an toàn lâu dài')


def flags(claim, source):
    return gate.premise_flags(claim, {'kind': 'unit', 'text': source})


class ComparisonWordTests(unittest.TestCase):
    def test_minimum_and_maximum_words_are_comparisons(self):
        self.assertEqual(gate.relations('nhịn ăn tối thiểu 8 giờ')['8'], frozenset({'ge'}))
        self.assertEqual(gate.relations('tối đa 2 viên mỗi ngày')['2'], frozenset({'le'}))
        self.assertEqual(flags('Thời gian nhịn ăn: Tối thiểu 8 giờ (thường phải nhịn đói qua đêm từ 8–14 giờ).',
                               FASTING), [])

    def test_a_list_label_with_a_colon_keeps_its_comparison(self):
        # Demo of run beda6c0e70: "tối thiểu 130g" was unconfirmed against "+ Tối thiểu: 130g Glucid/ngày."
        source = ('(xem bảng 1) - Nhu cầu: + Lượng Glucid ăn vào nên chiếm 50 – 60% tổng số năng lượng. '
                  '+ Tối thiểu: 130g Glucid/ngày.')
        self.assertEqual(gate.relations(source)['130'], frozenset({'ge'}))
        self.assertEqual(flags('Người bệnh đái tháo đường nên ăn tối thiểu 130g Glucid/ngày.', source), [])
        # A label without a comparison word stays a plain value.
        self.assertEqual(gate.relations('Mục tiêu: 7%')['7'], frozenset({'eq'}))

    def test_a_minimum_may_stand_before_the_verb(self):
        self.assertEqual(gate.relations('Người bệnh tối thiểu cần ăn 130g Glucid/ngày.')['130'], frozenset({'ge'}))
        self.assertEqual(gate.relations('Tối đa nên dùng 2 viên mỗi ngày.')['2'], frozenset({'le'}))
        # More than two words, or a mark, between the bound and the number: the number is a plain value.
        self.assertEqual(gate.relations('ít nhất người bệnh cần phải ăn 130g')['130'], frozenset({'eq'}))
        self.assertEqual(gate.relations('tối thiểu, sau đó 130g')['130'], frozenset({'eq'}))

    def test_vietnamese_gram_and_ounce_are_units(self):
        # Demo of run 13c6a74359: "15 đến 20 gam" was read as unitless against "15 to 20 grams".
        vi = 'Uống 15 đến 20 gam glucose, ví dụ 1/2 cốc (4 ounce) nước ép trái cây.'
        en = 'Drink 15 to 20 grams of glucose, for example 1/2 cup (4 ounces) of fruit juice.'
        self.assertEqual(gate.quantities(vi), gate.quantities(en))
        self.assertNotIn('units_changed', gate.translation_failures(vi, en, vi))

    def test_drinks_are_a_unit_so_a_changed_rate_conflicts(self):
        """A rule ablation found "≤ 2 cốc/tuần" supported by a window that held "cốc/tuần" for another number: "cốc"
        was no unit, so no number of the sentence had one."""
        source = 'Nếu uống thì số lượng ≤ 2 cốc/ngày (nam) và tổng phải ≤ 10 cốc/tuần (nam).'
        self.assertEqual(gate.unit_conflicts('Nếu uống thì số lượng ≤ 2 cốc/tuần (nam).', source), ['2'])
        self.assertEqual(gate.unit_conflicts('Nếu uống thì số lượng ≤ 2 cốc/ngày (nam).', source), [])
        vi, en = 'Nam uống không quá 2 cốc mỗi ngày.', 'Men should have no more than 2 drinks a day.'
        self.assertNotIn('units_changed', gate.translation_failures(vi, en, vi))

    def test_a_left_out_bound_is_unconfirmed_and_an_opposite_bound_conflicts(self):
        left_out = flags('Statin được chỉ định cho tất cả bệnh nhân ĐTĐ típ 2 từ 40 tuổi.',
                         'Dùng statin cho tất cả bệnh nhân ĐTĐ típ 2 từ 40 tuổi trở lên.')
        self.assertEqual(left_out, ['comparator_unstated'])
        self.assertIn('comparator_unstated', gate.MISSING_FLAGS)
        self.assertEqual(flags('HbA1c mục tiêu dưới 7%.', 'HbA1c mục tiêu từ 7% trở lên.'), ['comparator_mismatch'])
        self.assertNotIn('comparator_mismatch', gate.MISSING_FLAGS)


class NegationScopeTests(unittest.TestCase):
    def test_an_auxiliary_between_the_negation_and_the_verb_changes_nothing(self):
        self.assertFalse(gate.polarity_flipped(
            'Người bệnh kiểm soát tốt đường huyết không được khuyến cáo chia nhỏ bữa ăn.',
            'Bữa phụ của BN cần cá nhân hóa - BN kiểm soát tốt đường huyết không khuyến cáo chia nhỏ bữa ăn.'))

    def test_a_negation_in_brackets_negates_nothing_outside_them(self):
        self.assertFalse(gate.polarity_flipped(
            'Người đái tháo đường có biến chứng thận (không lọc thận): khuyến cáo mức protein 0,8 g/kg cân nặng/ngày.',
            '+ BN có biến chứng thận, khuyến cáo mức protein là 0,8g/kg cân nặng/ngày.'))

    def test_a_passage_on_another_statement_is_no_flip(self):
        self.assertFalse(gate.polarity_flipped(
            'Cho người bệnh ăn nhẹ ngay để tránh nguy cơ tái xuất hiện hạ glucose huyết.',
            'Cần hướng dẫn nhận biết nguy cơ và sự tái xuất hiện những cơn hạ đường huyết do người bệnh.'))

    def test_a_dropped_or_added_negation_still_flips(self):
        self.assertTrue(gate.polarity_flipped('Không dùng metformin khi eGFR dưới 30.', 'Dùng metformin khi eGFR dưới 30.'))
        self.assertTrue(gate.polarity_flipped('Nên ngâm chân trong nước nóng.', 'Không ngâm chân trong nước nóng.'))


class TableCellTests(unittest.TestCase):
    def test_a_negation_in_another_statement_of_the_cell_is_not_dropped(self):
        premise = {'kind': 'bound_row', 'row_text': DPP4, 'row_title': 'Bảng 13', 'text': DPP4}
        self.assertNotIn('negation_dropped', gate.row_flags('Ức chế DPP-4 giảm HbA1c 0,5 – 1%.', premise))
        self.assertEqual(gate.cell_pieces('Giảm HbA1c 0,5 – 1% Có thể gây dị ứng Chưa biết tính an toàn lâu dài'),
                         ['Giảm HbA1c 0,5 – 1%', 'Có thể gây dị ứng', 'Chưa biết tính an toàn lâu dài'])
        self.assertEqual(gate.cell_pieces('Không đỉnh'), ['Không đỉnh'])


class RelatedContradictionTests(unittest.TestCase):
    def test_a_sibling_sentence_without_the_claims_number_cannot_veto_its_entailment(self):
        entry = lambda index, probs, flags: {'citation_id': 1, 'kind': 'unit', 'unit_index': index,
                                             'probs': list(probs), 'flags': list(flags)}
        claim = {'binding': {'status': 'not_table'}, 'hypothesis': 'Tỷ lệ ĐTĐ toàn quốc là 4,1%.'}
        entailing = entry(0, (0.99, 0.005, 0.005), [])
        sibling = entry(1, (0.01, 0.04, 0.95), ['number_not_in_premise'])
        same_number = entry(2, (0.01, 0.04, 0.95), [])
        self.assertEqual(gate.judge(claim, [entailing, sibling])['label'], 'supported')
        self.assertEqual(gate.judge(claim, [entailing, same_number])['label'], 'not_supported')

    def test_a_conflict_label_needs_most_of_the_claims_words(self):
        claim = 'Uống 75g glucose (glucose khan).'
        far = 'Nếu BN không uống được: Tiêm tĩnh mạch nhanh 15g glucose tương ứng 75 mL glucose 20%.'
        scored = [{'citation_id': 1, 'kind': 'unit', 'unit_index': 0, 'probs': [0.1, 0.8, 0.1],
                   'flags': ['unit_mismatch']}]
        found = gate.review_findings({'hypothesis': claim, 'premises': [{'text': far}]}, scored)
        self.assertLess(gate.shared_words(claim, far), gate.CONFLICT_SHARED_WORDS)
        self.assertEqual(found['relation'], 'closest')


class DemoGate24963504Tests(unittest.TestCase):
    """Demo faults of gate 24963504be1b."""

    def test_the_2019_guideline_abbreviations_are_spelled_out(self):
        source = 'Nếu do công việc phải ngồi thì cứ sau 1 giờ nên giải lao 5 phút để HĐTL.'
        head = 'Bộ Y tế 2019 / Hoạt động thể lực'
        premise = {'kind': 'unit', 'text': f'{head}: {source}', 'heading': head, 'source_text': source,
                   'unit_text': source}
        claim = 'Nếu do công việc phải ngồi thì cứ sau 1 giờ nên giải lao 5 phút để hoạt động thể lực.'
        self.assertIn('copies_unit', gate.premise_flags(claim, premise))
        self.assertEqual(gate.spelled_out('THA và MLCT'), 'tăng huyết áp và mức lọc cầu thận')

    def test_over_a_span_of_months_is_no_bound(self):
        self.assertEqual(gate.relations('losing 5% to 10% of your weight over 6 months')['6'], frozenset({'eq'}))
        self.assertEqual(gate.relations('If you are over 40 years old')['40'], frozenset({'gt'}))
        self.assertEqual(gate.translation_failures(
            'Giảm 5% đến 10% cân nặng trong 6 tháng có thể cải thiện sức khỏe.',
            'Losing 5% to 10% of your weight over 6 months can improve your health.',
            'Giảm 5% đến 10% cân nặng trong 6 tháng có thể cải thiện sức khỏe.'), [])

    def test_an_unrelated_sentence_holding_the_number_does_not_block(self):
        # "10 cốc/tuần" about alcohol beside the claim "đi bộ 10 phút mỗi ngày".
        unrelated = {'flags': ['few_shared_words', 'unit_mismatch']}
        related = {'flags': ['unit_mismatch']}
        self.assertEqual(gate.blocked_by([unrelated]), [])
        self.assertEqual(gate.blocked_by([unrelated, related]), ['unit_mismatch'])
        self.assertEqual(gate.blocked_by([{'flags': ['number_not_in_premise']}]), ['number_not_in_premise'])


class ListRunTests(unittest.TestCase):
    """A list claim against a source sentence the unit splitter cut at each semicolon before a capital."""

    def test_a_run_as_long_as_the_list_is_offered(self):
        units = [{'index': 0, 'kind': 'sentence', 'text': 'Nguyên nhân gây tăng huyết áp thứ phát (cần chú ý tìm kiếm '
                  'nguyên nhân trong các trường hợp như THA ở tuổi trẻ (dưới 30 tuổi);'},
                 {'index': 1, 'kind': 'sentence', 'text': 'THA kháng trị;'},
                 {'index': 2, 'kind': 'sentence', 'text': 'THA tiến triển hoặc ác tính) - Bệnh thận cấp hoặc mạn tính.'},
                 {'index': 3, 'kind': 'sentence', 'text': '- Hẹp động mạch thận.'}]
        doc = {'citation_id': 1, 'title': 'Bộ Y tế 2010 / Phụ lục 1', 'source': ''}
        claim = ('Cần chú ý tìm kiếm nguyên nhân tăng huyết áp thứ phát trong các trường hợp: tăng huyết áp ở tuổi trẻ '
                 '(dưới 30 tuổi); tăng huyết áp kháng trị; tăng huyết áp tiến triển hoặc ác tính.')
        runs = [p['unit_indices'] for p in gate.source_runs(claim, doc, units)]
        self.assertIn([0, 1, 2], runs)
        # A claim without a list, or with another number, gets none of these runs.
        self.assertNotIn([0, 1, 2], [p['unit_indices'] for p in gate.source_runs(
            'Tăng huyết áp kháng trị cần chuyển tuyến.', doc, units)])
        self.assertEqual(gate.source_runs(claim.replace('30', '40'), doc, units), [])


class RowConflictTests(unittest.TestCase):
    """Demo on gate f97d116231ca: "được làm lần đầu" named the Fructosamin row through "trừ lần khám có làm HbA1c"."""
    TITLE = 'Hướng dẫn ĐTĐ típ 2 (2020) / Bảng 2: Xét nghiệm đối với người bệnh đái tháo đường'
    ROWS = ['Tên xét nghiệm: Fructosamin | Tái khám: Mỗi 2 tuần, trừ lần khám có làm HbA1c',
            'Tên xét nghiệm: HbA1c | Lần đầu: x | Tái khám: Mỗi 3 tháng hoặc khi nhập viện không có thông số tham khảo '
            'của những lần khám trước',
            'Tên xét nghiệm: Khám đáy mắt | Lần đầu: x | Tái khám: 3 - 6 tháng/lần, tùy tình trạng người bệnh']

    def selection(self):
        return [{'citation_id': k + 1, 'title': self.TITLE, 'source': 'Bộ Y tế 2020', 'language': 'vi',
                 'units': [{'index': 0, 'kind': 'table_row', 'text': row}]} for k, row in enumerate(self.ROWS)]

    def test_a_common_verb_names_no_row(self):
        claim = ('Theo Bảng 2 của Bộ Y tế 2020, xét nghiệm HbA1c được làm lần đầu và tái khám mỗi 3 tháng hoặc khi nhập '
                 'viện không có thông số tham khảo của những lần khám trước.')
        binding = gate.bind_claim(claim, self.selection())
        self.assertEqual((binding['status'], binding['rows']), ('bound', [{'citation_id': 2, 'unit_index': 0}]))

    def test_a_claim_naming_two_rows_still_conflicts(self):
        claim = 'Theo Bảng 2 của Bộ Y tế 2020, xét nghiệm HbA1c và Fructosamin tái khám mỗi 3 tháng.'
        self.assertEqual(gate.bind_claim(claim, self.selection())['status'], 'conflict')


# Scope remarks and table cells

MOH_2019 = 'Bộ Y tế 2019, Hướng dẫn quản lý tăng huyết áp, ĐTĐ tại trạm y tế xã'


MOH_2020 = 'Bộ Y tế 2020, Hướng dẫn chẩn đoán và điều trị ĐTĐ típ 2'


ACTIVITY_TITLE = 'Hướng dẫn tại trạm y tế xã (kèm QĐ 5904/QĐ-BYT) / 3. Giai đoạn làm nguội'


ACTIVITY = ('MỘT SỐ VÍ DỤ VỀ HOẠT ĐỘNG THỂ LỰC.\n'
            'Hoạt động thể lực mức độ vừa: Làm tăng nhịp tim so với bình thường; Thực hiện ít nhất 30 phút/ngày x 5 '
            'ngày/tuần.\n'
            'Hoạt động thể lực mức độ nặng: Làm tăng nhịp tim và nhịp thở; Thực hiện ít nhất 75 phút/tuần Hoạt động '
            'ngồi, thói quen tĩnh tại: Nên hạn chế.')


TABLE13_TITLE = 'Hướng dẫn ĐTĐ típ 2 (2020) / Bảng 13: Tóm tắt ưu nhược điểm của các thuốc viên hạ glucose máu'


SGLT2_ROW = ('Nhóm thuốc: Nhóm ức chế kênh đồng vận chuyển Natri- glucose SGLT2 | Cơ chế tác dụng: Ức chế tác dụng của '
             'kênh đồng vận chuyển SGLT2 tại ống lượn gần ở thận, giúp tăng thải glucose qua đường tiểu | Ưu điểm: Dùng '
             'đơn độc ít gây hạ glucose máu Giảm cân, giảm huyết áp Giảm biến cố tim mạch chính ở BN ĐTĐ típ 2 có nguy '
             'cơ tim mạch cao, rất cao và tiền sử bệnh lý tim mạch do xơ vữa. Giảm tỷ lệ nhập viện do suy tim và tử '
             'vong tim mạch | Nhược điểm: Giảm HbA1c 0,5-1% Nhiễm nấm đường niệu dục, nhiễm trùng tiết niệu, nhiễm '
             'ceton acid (hiếm gặp), mất xương (canagliflozin)')


SGLT2_CLAIM = ('Nhóm ức chế kênh đồng vận chuyển Natri- glucose SGLT2 có ưu điểm giảm biến cố tim mạch chính ở BN ĐTĐ '
               'típ 2 có nguy cơ tim mạch cao, rất cao và tiền sử bệnh lý tim mạch do xơ vữa.')


def _scope_documents(*items):
    return [{'citation_id': i + 1, 'chunk_id': f'chunk-{i + 1}', 'title': title, 'source_label': source,
             'language': 'vi', 'text': text} for i, (source, title, text) in enumerate(items)]


class _ScopeBackend:
    """Every pair neutral, apart from the start-up probes and the hypotheses listed; `window` is the pair length."""

    def __init__(self, entail=(), window=20):
        self.entail, self.window, self.scored = set(entail), window, []

    def count(self, premise, hypothesis):
        return self.window

    def check_padding_contract(self):
        return {'padding_invariance': True}

    def probabilities(self, pairs):
        probes = {(p['premise'], p['hypothesis']): p for p in gate.PROBES}
        scores = []
        for premise, hypothesis in pairs:
            probe = probes.get((premise, hypothesis))
            if probe:
                scores.append([0.95, 0.03, 0.02] if probe['expected'] == 'supported' else [0.04, 0.90, 0.06])
                continue
            self.scored.append(hypothesis)
            scores.append([0.95, 0.03, 0.02] if hypothesis in self.entail else [0.04, 0.90, 0.06])
        return scores


def _scope_review(docs, answer, backend=None, question='Câu hỏi'):
    return ClaimGate(backend or _ScopeBackend()).verify(question, question, answer, True, evidence_selection(docs), review=True)


class ScopeTypeTests(unittest.TestCase):
    """"Người bệnh đái tháo đường típ 2 nên ... ít nhất 75 phút mỗi tuần" stayed unconfirmed against Bộ Y tế 2019,
    whose headings do not write the type: the 2 of "típ 2" was a number no passage stated."""

    def test_the_type_of_the_corpus_disease_is_no_stated_value(self):
        values = lambda text, head='': gate.numbers(gate.stated_values(text, head))
        self.assertEqual(values('Người bệnh đái tháo đường típ 2 nên tập ít nhất 75 phút mỗi tuần.'), {'75'})
        for spelling in ('type 2', 'týp 2', 'tuýp 2', 'ĐTĐ típ 2'):
            self.assertEqual(values(f'Người mắc {spelling} cần đo 3 lần.'), {'3'}, spelling)
        # Another type is a value its source must state; so is a 2 that counts something.
        self.assertEqual(values('Người bệnh đái tháo đường típ 1 cần tiêm insulin.'), {'1'})
        self.assertEqual(values('Người bệnh ĐTĐ típ 2 nên đo 2 lần mỗi ngày.'), {'2'})
        self.assertEqual(values('Người bệnh típ 2,5 không tồn tại.'), {'2.5'})

    def test_a_claim_with_the_subject_is_checked_against_a_document_without_the_type(self):
        docs = _scope_documents((MOH_2019, ACTIVITY_TITLE, ACTIVITY))
        claim = 'Người bệnh đái tháo đường típ 2 nên thực hiện hoạt động thể lực mức độ nặng ít nhất 75 phút mỗi tuần.'
        # The NLI model reads the claim without the type, since no premise of this document names one.
        read = 'Người bệnh đái tháo đường nên thực hiện hoạt động thể lực mức độ nặng ít nhất 75 phút mỗi tuần.'
        backend = _ScopeBackend(entail={read})
        verdict = _scope_review(docs, claim, backend)['claims'][0]
        self.assertEqual(set(backend.scored), {read})
        self.assertEqual((verdict['status'], verdict['claim']), ('supported', claim))
        self.assertNotIn('blocked_by', verdict)
        # The label of the line and its value sit in two units; the run of both is the shortest support.
        texts = {u['index']: u['text'] for u in evidence_selection(docs)[0]['units']}
        supporting = ' '.join(texts[index] for _, index in verdict['supporting_units'])
        self.assertIn('75 phút/tuần', supporting)
        other = 'Người bệnh đái tháo đường típ 1 nên thực hiện hoạt động thể lực mức độ nặng ít nhất 75 phút mỗi tuần.'
        blocked = _scope_review(docs, other, _ScopeBackend(entail={other}))['claims'][0]
        self.assertEqual((blocked['status'], blocked['blocked_by']), ('unconfirmed', ['number_not_in_premise']))


    def test_the_type_is_left_out_of_the_hypothesis_only_for_a_premise_naming_no_type(self):
        claim = 'Người bệnh ĐTĐ típ 2 nên tập ít nhất 75 phút mỗi tuần.'
        general = gate.nli_pair('Phụ lục 3.4: Thực hiện ít nhất 75 phút/tuần.', claim)
        self.assertEqual(general[1], 'Người bệnh đái tháo đường nên tập ít nhất 75 phút mỗi tuần.')
        for premise in ('Hướng dẫn ĐTĐ típ 2: Thực hiện ít nhất 75 phút/tuần.', 'ĐTĐ típ 1: Thực hiện ít nhất 75 phút/tuần.',
                        'Type 1 diabetes: at least 75 minutes a week.'):
            self.assertEqual(gate.nli_pair(premise, claim)[1], 'Người bệnh đái tháo đường típ 2 nên tập ít nhất 75 phút mỗi tuần.')
        self.assertEqual(gate.nli_pair('Diabetes: be active.', 'People with type 2 diabetes should be active.')[1],
                         'People with diabetes should be active.')
        # Another type and a value written after the same word stay.
        self.assertEqual(gate.nli_pair('Mục: tiêm insulin.', 'Người bệnh típ 1 cần tiêm insulin.')[1],
                         'Người bệnh típ 1 cần tiêm insulin.')
        self.assertEqual(gate.nli_pair('Mục: đo.', 'Giá trị típ 2,5 không có.')[1], 'Giá trị típ 2,5 không có.')


class SourceRemarkTests(unittest.TestCase):
    """"Tài liệu không đề cập đến việc đi chân trần trong nhà." was judged as a claim, so the agent revised one claim
    instead of searching again as it does after KHÔNG ĐỦ BẰNG CHỨNG."""

    REMARK = 'Tài liệu không đề cập đến việc người bệnh đái tháo đường có nên đi chân trần trong nhà hay không.'
    DOCS = _scope_documents((MOH_2020, 'PHẦN 4: ĐIỀU TRỊ / 5. Tư vấn', 'Người bệnh cần mang giày vừa chân khi tập luyện.'))

    def test_only_a_draft_made_of_remarks_counts(self):
        self.assertEqual(gate.source_remarks(self.REMARK), 1)
        self.assertEqual(gate.source_remarks(self.REMARK + '\nKhông có thông tin về việc đi chân trần.'), 2)
        self.assertEqual(gate.source_remarks(self.REMARK + '\nNgười bệnh cần mang giày vừa chân khi tập luyện.'), 0)
        # A lead-in about the sources before statements on the topic is no abstention.
        self.assertEqual(gate.source_remarks('Tài liệu không nêu con số, chỉ nêu:\n- Người bệnh cần mang giày.'), 0)
        self.assertEqual(gate.source_remarks(''), 0)

    def test_a_draft_of_remarks_is_an_abstention(self):
        for draft, parts in ((self.REMARK, 1), ('KHÔNG ĐỦ BẰNG CHỨNG\n' + self.REMARK, 2), (self.REMARK + ' [1]', 1)):
            outcome = _scope_review(self.DOCS, draft)
            self.assertEqual((outcome['state'], outcome['reason']), ('abstain', 'model_abstained'), draft)
            self.assertEqual((outcome['claims'], outcome['abstained_parts']), ([], parts))
            self.assertNotIn('review', outcome)

    def test_a_remark_beside_a_statement_stays_a_labelled_claim(self):
        outcome = _scope_review(self.DOCS, 'Người bệnh cần mang giày vừa chân khi tập luyện [1].\n' + self.REMARK)
        self.assertNotEqual(outcome['state'], 'abstain')
        self.assertEqual([(v['status'], v.get('failure')) for v in outcome['claims']],
                         [('supported', None), ('unconfirmed', 'claim_about_sources')])


class RowCellPremiseTests(unittest.TestCase):
    """Long multi-column table rows emit per-column ('Key: Row | Col: Value') premises so neural verifiers check
    row+column attribution directly without brittle cell-copy bypasses or sibling-column false contradictions."""

    def test_multi_column_row_emits_per_column_cell_premises(self):
        docs = _scope_documents((MOH_2020, TABLE13_TITLE, 'Bảng 13: Tóm tắt ưu nhược điểm\n' + SGLT2_ROW))
        planned = gate.plan_claims(SGLT2_CLAIM, evidence_selection(docs))[0]
        cells = [p for p in planned['premises'] if p['kind'] == 'cell']
        self.assertEqual(len(cells), 3)
        self.assertTrue(all('Nhóm thuốc: Nhóm ức chế kênh đồng vận chuyển Natri- glucose SGLT2 | ' in c['text']
                            for c in cells))
        self.assertTrue(any('| Ưu điểm:' in c['text'] and 'biến cố tim mạch chính' in c['text'] for c in cells))
        self.assertTrue(any('| Nhược điểm:' in c['text'] for c in cells))
        # Per-column cells require neural entailment (no neutral-NLI bypass).
        self.assertEqual(_scope_review(docs, SGLT2_CLAIM + ' [1]', _ScopeBackend())['claims'][0]['status'], 'unconfirmed')
        self.assertEqual(_scope_review(docs, SGLT2_CLAIM + ' [1]',
                                       _ScopeBackend(entail=[gate.spelled_out(SGLT2_CLAIM)]))['claims'][0]['status'],
                         'supported')

    def test_sibling_cell_or_window_contradiction_does_not_veto_entailed_claim(self):
        claim = {'binding': {'status': 'not_table'}, 'hypothesis': SGLT2_CLAIM}
        entailed_cell = {'citation_id': 1, 'kind': 'cell', 'unit_index': 1, 'unit_kind': 'table_row',
                         'probs': [0.99, 0.005, 0.005], 'flags': []}
        other_cell = {'citation_id': 1, 'kind': 'cell', 'unit_index': 1, 'unit_kind': 'table_row',
                      'probs': [0.01, 0.08, 0.91], 'flags': []}
        synth_window = {'citation_id': 1, 'kind': 'window', 'unit_index': None, 'unit_indices': [2, 3],
                        'probs': [0.01, 0.08, 0.91], 'flags': []}
        self.assertEqual(gate.judge(claim, [entailed_cell, other_cell, synth_window])['label'], 'supported')
        # A real contradicting unit in the same document still blocks entailment.
        real_unit = {'citation_id': 1, 'kind': 'unit', 'unit_index': 2, 'probs': [0.01, 0.08, 0.91], 'flags': []}
        self.assertEqual(gate.judge(claim, [entailed_cell, real_unit])['label'], 'not_supported')


class GeneralRuleTests(unittest.TestCase):
    """General rules: contiguous source runs (including antecedent context), leading-cell row keys, and language detection."""
    CRITERIA = [{'index': 0, 'kind': 'sentence', 'text': 'Chẩn đoán dựa vào 1 trong 2 tiêu chí sau đây:'},
                {'index': 1, 'kind': 'sentence', 'text': 'a) Glucose huyết tương lúc đói ≥ 126 mg/dL.'},
                {'index': 2, 'kind': 'sentence', 'text': 'b) Glucose huyết tương sau 2 giờ làm nghiệm pháp ≥ 200 mg/dL.'}]
    DOC = {'citation_id': 1, 'title': 'Bộ Y tế 2020 / 1.1. Chẩn đoán', 'source': '', 'language': 'vi', 'units': CRITERIA}

    def test_source_runs_join_neighbours_and_pair_antecedent_context(self):
        joined = 'Glucose huyết tương lúc đói ≥ 126 mg/dL, glucose huyết tương sau 2 giờ làm nghiệm pháp ≥ 200 mg/dL.'
        runs = gate.source_runs(joined, self.DOC, self.CRITERIA)
        self.assertEqual([p['unit_indices'] for p in runs if p['kind'] == 'window'], [[1, 2]])
        self.assertEqual(runs[0]['unit_texts'], [u['text'] for u in self.CRITERIA[1:]])
        self.assertEqual(gate.source_runs('Glucose huyết tương lúc đói ≥ 126 mg/dL.', self.DOC, self.CRITERIA), [])
        # Anaphoric follow-up sentence inherits its preceding topic-introducing sentence as a 2-unit window.
        glucagon = [{'index': 0, 'kind': 'sentence', 'text': 'c) Glucagon: Nếu chưa có đường truyền tĩnh mạch, có thể tiêm bắp 1mg glucagon.'},
                    {'index': 1, 'kind': 'sentence', 'text': 'Thời gian đáp ứng vào khoảng 10 – 15 phút, buồn nôn (quá liều glucagon) khá phổ biến.'}]
        g_doc = {'citation_id': 1, 'title': 'Bộ Y tế 2020 / 3. Xử trí', 'source': '', 'language': 'vi', 'units': glucagon}
        g_runs = gate.source_runs('Thời gian đáp ứng của glucagon vào khoảng 10 – 15 phút.', g_doc, glucagon)
        self.assertEqual([p['unit_indices'] for p in g_runs], [[0, 1]])

    def test_row_key_words_ignore_prose_notes_in_numeric_columns(self):
        # Fructosamin row mentions "làm HbA1c" in its numeric column; row_key_words reads only leading key cells.
        row = 'Tên xét nghiệm: Fructosamin | Tái khám: Mỗi 2 tuần, trừ lần khám có làm HbA1c'
        keys = gate.row_key_words(row, 'Bảng 2', {'tên', 'xét', 'nghiệm', 'tái', 'khám'})
        self.assertEqual(keys, {'fructosamin'})
        self.assertNotIn('làm', gate.FUNCTION_WORDS)

    def test_value_binding_conflicts_catch_swapped_prose_attributes(self):
        bp = {'kind': 'unit', 'heading': 'Bộ Y tế 2010 / 1. ĐỊNH NGHĨA',
              'source_text': 'Tăng huyết áp là khi huyết áp tâm thu ≥ 140mmHg và/hoặc huyết áp tâm trương ≥ 90mmHg.',
              'text': 'Bộ Y tế 2010 / 1. ĐỊNH NGHĨA: Tăng huyết áp là khi huyết áp tâm thu ≥ 140mmHg và/hoặc huyết áp tâm trương ≥ 90mmHg.'}
        self.assertEqual(gate.value_binding_conflicts(
            'Tăng huyết áp là khi huyết áp tâm thu ≥ 140 mmHg và/hoặc huyết áp tâm trương ≥ 90 mmHg.', bp), [])
        self.assertEqual(gate.value_binding_conflicts(
            'Tăng huyết áp là khi huyết áp tâm trương ≥ 140 mmHg và/hoặc huyết áp tâm thu ≥ 90 mmHg.', bp), ['140', '90'])
        self.assertEqual(gate.value_binding_conflicts(
            'Tăng huyết áp là khi huyết áp tâm trương ≥ 140 mmHg.', bp), ['140'])
        self.assertIn('value_misbound', gate.premise_flags(
            'Tăng huyết áp là khi huyết áp tâm trương ≥ 140 mmHg và/hoặc huyết áp tâm thu ≥ 90 mmHg.', bp))
        doc_prem = {'kind': 'document', 'heading': 'Bộ Y tế 2020 / 1.1. Chẩn đoán',
                    'unit_texts': [u['text'] for u in self.CRITERIA],
                    'text': 'Bộ Y tế 2020 / 1.1. Chẩn đoán: ' + ' '.join(u['text'] for u in self.CRITERIA)}
        self.assertEqual(gate.value_binding_conflicts('Glucose huyết tương lúc đói ≥ 200 mg/dL.', doc_prem), ['200'])
        self.assertEqual(gate.value_binding_conflicts('Glucose huyết tương lúc đói ≥ 126 mg/dL.', doc_prem), [])
        # Cross-unit check keeps a parenthetical-comma unit intact so mixed list criteria are still caught on windows.
        win_units = [
            'd) BN có triệu chứng kinh điển của tăng glucose huyết và mức glucose huyết tương ở thời điểm bất kỳ '
            '≥ 200 mg/dL (hay 11,1 mmol/L).',
            'Lưu ý: Glucose huyết đói được đo khi BN nhịn ăn (không uống nước ngọt, có thể uống nước lọc, '
            'nước đun sôi để nguội) ít nhất 8 giờ (thường phải nhịn đói qua đêm từ 8 -14 giờ).',
        ]
        win_prem = {'kind': 'window', 'heading': 'Bộ Y tế 2020 / 1.1. Chẩn đoán', 'unit_texts': win_units,
                    'text': ' '.join(win_units)}
        self.assertEqual(gate.value_binding_conflicts(
            'Glucose huyết tương lúc đói ≥ 200 mg/dL (hay 11,1 mmol/L).', win_prem), ['11.1', '200'])
        # Shared sentence nouns ('blood pressure') across healthy 120/80 and high 130/80 sentences never false-trigger.
        nhlbi_units = [
            'A healthy systolic blood pressure is less than 120 mm Hg.',
            'A healthy diastolic blood pressure is less than 80 mm Hg.',
            'Your blood pressure is high when you have consistent systolic readings of 130 mm Hg or higher, '
            'or diastolic readings of 80 mm Hg or higher.',
        ]
        nhlbi_prem = {'kind': 'document', 'heading': 'NHLBI', 'unit_texts': nhlbi_units, 'text': ' '.join(nhlbi_units)}
        self.assertEqual(gate.value_binding_conflicts(
            'High blood pressure is defined as consistent systolic blood pressure readings of 130 mmHg or higher '
            'or diastolic blood pressure readings of 80 mmHg or higher.', nhlbi_prem), [])

    def test_implicit_singular_one_matches_across_languages_and_guards_units(self):
        self.assertEqual(gate.implicit_one_units('getting to a hospital within an hour of a stroke'), frozenset({'hour'}))
        self.assertEqual(gate.implicit_one_units('walking 10 minutes a day'), frozenset())
        self.assertEqual(gate.translation_failures(
            'Đến bệnh viện trong vòng 1 giờ sau khi bị đột quỵ.',
            'Getting to a hospital within an hour of a stroke.',
            'Đến bệnh viện trong vòng một giờ sau khi bị đột quỵ.'), [])
        # Indefinite 'một lần' / 'once a year' without explicit digits never invents a '1' mismatch.
        self.assertEqual(gate.translation_failures(
            'Ít nhất một lần mỗi năm, cần được khám bàn chân toàn diện.',
            'At least once a year, a comprehensive foot examination is needed.',
            'Ít nhất một lần một năm, cần một cuộc kiểm tra bàn chân toàn diện.'), [])
        self.assertIn('units_changed', gate.translation_failures(
            'Đến bệnh viện trong vòng 1 ngày sau khi bị đột quỵ.',
            'Getting to a hospital within an hour of a stroke.',
            'Đến bệnh viện trong vòng một giờ sau khi bị đột quỵ.'))
        prem = {'kind': 'unit', 'heading': 'NIDDK', 'source_text': 'Getting to a hospital within an hour of a stroke.',
                'text': 'NIDDK: Getting to a hospital within an hour of a stroke.'}
        self.assertNotIn('number_not_in_premise', gate.premise_flags('Getting to a hospital within 1 hour of a stroke.', prem))
        self.assertIn('unit_mismatch', gate.premise_flags('Getting to a hospital within 1 day of a stroke.', prem))

    def test_table_title_scope_negation_matches_pregnancy_synonym(self):
        premise = {'kind': 'bound_row', 'row_text': 'Mục tiêu: HbA1c | Chỉ số: < 7% (53mmol/mol)',
                   'row_title': 'Bảng 4: Mục tiêu điều trị cho BN ĐTĐ ở người trưởng thành, không có thai',
                   'heading': 'Bảng 4: Mục tiêu điều trị cho BN ĐTĐ ở người trưởng thành, không có thai', 'text': ''}
        self.assertNotIn('negation_not_in_row', gate.row_flags(
            'Mục tiêu HbA1c cho người trưởng thành không mang thai là < 7% (53 mmol/mol).', premise))
        self.assertIn('negation_not_in_row', gate.row_flags(
            'Mục tiêu HbA1c cho người trưởng thành không phải là < 7%.', premise))

    def test_a_vietnamese_claim_dense_with_latin_terms_is_vietnamese(self):
        self.assertEqual(gate.language('Cholesterol máu > 5,2 mmol/L (200mg/dL) + Triglycerid > 1,7 mmol/L'), 'vi')
        self.assertEqual(gate.language('According to Bộ Y tế 2020, adults should eat at least 130 g of carbohydrate.'),
                         'en')
        self.assertEqual(gate.language('Insulin lowers glucose.'), 'en')
        self.assertEqual(gate.language('Insulin hạ glucose.'), 'vi')

    def test_a_claim_without_a_language_majority_takes_the_language_of_its_draft(self):
        names = 'Statin, ezetimibe, PCSK9 inhibitor.'
        self.assertEqual(gate.language(names), 'en')
        self.assertEqual(gate.language(names, 'vi'), 'vi')
        # A majority in the claim itself still decides.
        self.assertEqual(gate.language('Metformin or insulin.', 'vi'), 'en')
        self.assertEqual(gate.language('Insulin hạ glucose.', 'en'), 'vi')
        selection = [{'citation_id': 1, 'chunk_id': 'c', 'title': 'Điều trị', 'source': '', 'language': 'vi',
                      'units': [{'index': 0, 'start': 0, 'end': 60, 'kind': 'sentence',
                                 'text': 'Các thuốc hạ LDL gồm statin, ezetimibe và thuốc ức chế PCSK9.'}]}]
        planned = gate.plan_claims(f'Các thuốc hạ LDL-C gồm:\n- {names}', selection)
        self.assertEqual([p['language'] for p in planned], ['vi'])
        self.assertTrue(planned[0]['premises'])
        # The round trip of such a claim is read in the language it was planned in.
        self.assertEqual(gate.translation_failures(names, 'Statins, ezetimibe, PCSK9 inhibitors.',
                                                   'Statin, ezetimibe và thuốc ức chế PCSK9.', 'vi'), [])


if __name__ == '__main__':
    unittest.main()
