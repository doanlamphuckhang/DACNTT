import unittest

from dacntt.verification import gate

TITLE5 = 'Hướng dẫn ĐTĐ típ 2 (2020) / Bảng 5: Mục tiêu điều trị đái tháo đường ở người cao tuổi'
HEALTHY = 'Tình trạng sức khỏe: Mạnh khỏe | Cơ sở để chọn lựa: Còn sống lâu | HbA1c (%): <7,5% | Glucose huyết lúc đói hoặc trước ăn (mg/dL): 90-130'
COMORBID = 'Tình trạng sức khỏe: Nhiều bệnh, sức khỏe trung bình | Cơ sở để chọn lựa: Kỳ vọng sống trung bình | HbA1c (%): <8,0% | Glucose huyết lúc đói hoặc trước ăn (mg/dL): 90-150'
TITLE12 = 'Hướng dẫn ĐTĐ típ 2 (2020) / 1. Chỉ định cho BN nội trú'
ORAL = 'Đối tượng BN: ĐTĐ típ 2 dùng thuốc uống (3) | Tần xuất đo chính: 2 lần/ ngày, trước ăn sáng và tối. Nếu ĐH trong 2-3 ngày ổn: Đo 1 lần/ngày'
MIXED = 'Đối tượng BN: ĐTĐ típ 2 tiêm 2 mũi insulin hỗn hợp/ngày (4) | Tần xuất đo chính: 3 lần/ngày, trước 3 bữa ăn. Đo lúc đi ngủ 1-2 lần/ tuần'
TITLE15 = 'Hướng dẫn ĐTĐ típ 2 (2020) / Bảng 15: Sinh khả dụng của các loại insulin'
GLARGINE = 'Loại insulin: Insulin glargine | Khởi đầu tác dụng: 30-60 phút | Đỉnh tác dụng: Không đỉnh | Thời gian kéo dài tác dụng: 24 giờ'
NPH = 'Loại insulin: Human NPH | Khởi đầu tác dụng: 2-4 giờ | Đỉnh tác dụng: 6 -7 giờ | Thời gian kéo dài tác dụng: 10-20 giờ'
PROPOSITION = gate.PROPOSITION + 'tất cả người bệnh phải đạt HbA1c dưới 6,5%.'


def unit(index, text, kind='table_row', reason='retrieved'):
    return {'index': index, 'text': text, 'kind': kind, 'score': 0.5, 'reason': reason}


SELECTION = [
    {'citation_id': 3, 'title': TITLE5, 'units': [unit(0, COMORBID)]},
    {'citation_id': 7, 'title': TITLE5, 'units': [unit(0, HEALTHY), unit(1, '* Mục tiêu cần cá nhân hóa.', 'note', 'table_context')]},
    {'citation_id': 2, 'title': TITLE12, 'units': [unit(0, ORAL), unit(1, MIXED)]},
    {'citation_id': 4, 'title': 'Hướng dẫn / Tương quan HbA1c', 'units': [
        unit(0, 'HbA1c (%): 9 | HbA1c (mmol/mol): 75 | Glucose huyết trung bình (mmol/L): 12'),
        unit(1, 'HbA1c (%): 12 | HbA1c (mmol/mol): 108 | Glucose huyết trung bình (mmol/L): 17')]},
    {'citation_id': 5, 'title': 'Foot care', 'units': [
        unit(0, 'Do not soak your feet because your skin will get too dry.', 'sentence'),
        unit(1, 'Người bệnh cần kiểm tra bàn chân mỗi ngày.', 'sentence')]},
]
INSULIN = [{'citation_id': 1, 'title': TITLE15, 'units': [unit(0, GLARGINE), unit(1, NPH)]}]


class BindingTests(unittest.TestCase):
    def test_correct_row_binds_and_swapped_row_is_rejected(self):
        good = gate.bind_claim('Người cao tuổi mạnh khỏe: HbA1c <7,5%, glucose trước ăn 90-130 mg/dL.', SELECTION)
        self.assertEqual((good['status'], good['rows']), ('bound', [{'citation_id': 7, 'unit_index': 0}]))
        self.assertEqual(gate.bind_claim('Người cao tuổi mạnh khỏe: HbA1c <8,0%.', SELECTION)['status'], 'unbound')
        self.assertEqual(gate.bind_claim('Nhóm nhiều bệnh và nhóm mạnh khỏe: HbA1c <8,0%.', SELECTION)['status'], 'conflict')

    def test_number_unit_pairs_must_match_the_named_row(self):
        wrong = gate.bind_claim('Bệnh nhân dùng thuốc uống: đo 3 lần/ngày, trước 3 bữa ăn.', SELECTION)
        self.assertIn(wrong['status'], {'unbound', 'conflict'})
        right = gate.bind_claim('Bệnh nhân dùng thuốc uống: đo 2 lần/ngày trước ăn sáng và tối, ổn định 2-3 ngày thì 1 lần/ngày.', SELECTION)
        self.assertEqual((right['status'], right['rows']), ('bound', [{'citation_id': 2, 'unit_index': 0}]))

    def test_numeric_rows_and_non_table_claims(self):
        numeric = gate.bind_claim('HbA1c 9% tương ứng 75 mmol/mol và glucose huyết trung bình 12 mmol/L.', SELECTION)
        self.assertEqual((numeric['status'], numeric['rows']), ('bound', [{'citation_id': 4, 'unit_index': 0}]))
        self.assertEqual(gate.bind_claim('Không nên ngâm chân.', SELECTION)['status'], 'not_table')

    def test_title_numbers_are_not_table_values_and_columns_must_be_named(self):
        good = gate.bind_claim('Theo Bảng 15, insulin glargine khởi đầu tác dụng sau 30-60 phút.', INSULIN)
        self.assertEqual((good['status'], good['rows']), ('bound', [{'citation_id': 1, 'unit_index': 0}]))
        swapped_column = gate.bind_claim('Theo Bảng 15, insulin NPH đạt đỉnh tác dụng sau 2-4 giờ.', INSULIN)
        self.assertEqual(swapped_column['status'], 'unbound')
        row = HEALTHY + ' | Glucose lúc đi ngủ (mg/dL): 90-150'
        bedtime = [{'citation_id': 7, 'title': TITLE5, 'units': [unit(0, row), unit(1, COMORBID)]}]
        self.assertEqual(gate.bind_claim('Người cao tuổi mạnh khỏe: glucose trước ăn 90-150 mg/dL.', bedtime)['status'], 'unbound')
        both = gate.bind_claim('Người cao tuổi mạnh khỏe: trước ăn 90-130 mg/dL, lúc đi ngủ 90-150 mg/dL.', bedtime)
        self.assertEqual(both['status'], 'bound')

    def test_numbers_found_together_in_a_note_are_checked_as_prose(self):
        # Title without digits, so the prose-unit rule (not the title-number rule) is exercised.
        selection = [{'citation_id': 1, 'title': 'Tương quan HbA1c và glucose', 'units': [
            unit(0, 'HbA1c (%): 3 | Glucose huyết trung bình (mmol/L): 5'),
            unit(1, 'HbA1c là giá trị glucose huyết trung bình trong 3 tháng.', 'note', 'table_context')]}]
        self.assertEqual(gate.bind_claim('HbA1c phản ánh đường huyết trong 3 tháng.', selection)['reason'], 'numbers_in_prose_unit')


class PremiseTests(unittest.TestCase):
    def test_bound_premise_has_only_its_row_and_notes(self):
        planned = gate.plan_claims('Người cao tuổi mạnh khỏe: HbA1c <7,5%.', SELECTION)[0]
        self.assertEqual([p['kind'] for p in planned['premises']], ['bound_row'])
        self.assertIn('Mạnh khỏe', planned['premises'][0]['text'])
        self.assertIn('cá nhân hóa', planned['premises'][0]['text'])
        self.assertNotIn('Nhiều bệnh', planned['premises'][0]['text'])

    def test_prose_uses_same_language_evidence_and_anaphora(self):
        planned = gate.plan_claims('Người bệnh nên kiểm tra bàn chân. Điều này giúp phát hiện vết thương sớm.', SELECTION)
        self.assertTrue(all('Do not soak' not in p['text'] for p in planned[0]['premises']))
        self.assertTrue(any('kiểm tra bàn chân' in p['text'] for p in planned[0]['premises']))
        self.assertTrue(planned[1]['hypothesis'].startswith('Người bệnh nên kiểm tra bàn chân.'))
        self.assertEqual(gate.plan_claims('Do not soak your feet at all.', SELECTION[4:])[0]['language'], 'en')

    def test_bare_verdicts_use_the_question_proposition_or_block(self):
        planned = gate.plan_claims('Sai. Mục tiêu HbA1c cần cá nhân hóa.', SELECTION, PROPOSITION)
        self.assertEqual((planned[0]['binding']['status'], planned[0]['binding']['asserts']), ('verdict', 'false'))
        self.assertEqual(planned[0]['hypothesis'], 'tất cả người bệnh phải đạt HbA1c dưới 6,5%.')
        blocked = gate.plan_claims('Không. Người bệnh cần kiểm tra bàn chân mỗi ngày.', SELECTION, 'Có cần kiểm tra chân không?')
        self.assertEqual(blocked[0]['binding']['status'], 'unverifiable_verdict')
        check = {'reasons': [], 'abstained': False}
        ok = [{'label': 'supported', 'supporting_citations': [5]}] * 2
        self.assertEqual(gate.decide(check, blocked, ok, True), ('fallback', 'unverifiable_verdict'))


class JudgeTests(unittest.TestCase):
    def test_bound_claims_and_prose_both_require_entailment(self):
        bound = gate.plan_claims('Người cao tuổi mạnh khỏe: HbA1c <7,5%.', SELECTION)[0]
        weak = [{'citation_id': 7, 'probs': [0.2, 0.75, 0.05]}]
        self.assertEqual(gate.judge(bound, weak)['label'], 'not_supported')
        self.assertEqual(gate.judge(bound, scored(bound, (0.9, 0.05, 0.05)))['label'], 'supported')
        # An NLI contradiction alone leaves the claim unconfirmed and is kept as a diagnostic.
        refuted = gate.judge(bound, [{'citation_id': 7, 'probs': [0.1, 0.05, 0.85]}])
        self.assertEqual((refuted['label'], refuted['nli_contradiction']), ('not_supported', 0.85))
        prose = gate.plan_claims('Người bệnh nên kiểm tra bàn chân.', SELECTION)[0]
        self.assertEqual(gate.judge(prose, [{'citation_id': 5, 'probs': [0.2, 0.75, 0.05]}])['label'], 'not_supported')

    def test_a_claim_a_whole_passage_supports_shows_its_closest_sentence(self):
        prose = gate.plan_claims('Người bệnh nên kiểm tra bàn chân.', SELECTION)[0]
        passage = {'citation_id': 5, 'kind': 'document', 'unit_index': None, 'probs': [0.85, 0.1, 0.05]}
        units = [{'citation_id': 5, 'kind': 'unit', 'unit_index': i, 'probs': [p, 0.9 - p, 0.1], 'flags': flags}
                 for i, p, flags in ((0, 0.2, []), (1, 0.6, ['name_not_in_premise']), (2, 0.1, []))]
        found = gate.judge(prose, [passage, *units])
        self.assertEqual((found['label'], found['supporting_units']), ('supported', [(5, 1)]))
        # A passage whose own sentence supports the claim shows that sentence only.
        held = gate.judge(prose, [passage, {**units[2], 'probs': [0.9, 0.05, 0.05]}, units[1]])
        self.assertEqual(held['supporting_units'], [(5, 2)])

    def test_false_verdict_requires_refutation(self):
        verdict = gate.plan_claims('Sai.', SELECTION, PROPOSITION)[0]
        refuted = gate.judge(verdict, [{'citation_id': 7, 'probs': [0.05, 0.05, 0.9]}])
        self.assertEqual((refuted['label'], refuted['supporting_citations']), ('supported', [7]))
        self.assertEqual(gate.judge(verdict, [{'citation_id': 7, 'probs': [0.9, 0.05, 0.05]}])['label'], 'not_supported')

    def test_verdicts_read_only_passages_about_the_proposition(self):
        # A passage sharing few of the proposition's words, or naming only another drug, states another fact.
        unrelated = {'citation_id': 7, 'probs': [0.05, 0.1, 0.85], 'flags': ['few_shared_words']}
        other_drug = {'citation_id': 8, 'probs': [0.05, 0.1, 0.85],
                      'flags': ['name_not_in_premise', 'names_other_drug']}
        false = gate.plan_claims('Sai.', SELECTION, PROPOSITION)[0]
        for premise in (unrelated, other_drug):
            self.assertEqual(gate.judge(false, [premise])['label'], 'not_supported')
        self.assertEqual(gate.judge(false, [unrelated, {'citation_id': 9, 'probs': [0.05, 0.1, 0.85]}])['label'],
                         'supported')
        true = gate.plan_claims('Đúng.', SELECTION, PROPOSITION)[0]
        self.assertEqual(gate.judge(true, [{**unrelated, 'probs': [0.95, 0.03, 0.02]}])['label'], 'not_supported')
        self.assertEqual(gate.judge(true, [{'citation_id': 9, 'probs': [0.95, 0.03, 0.02]}, unrelated])['label'],
                         'supported')
        self.assertEqual(gate.judge(true, [{'citation_id': 9, 'probs': [0.05, 0.1, 0.85]}])['label'], 'contradicted')


class DecisionTests(unittest.TestCase):
    def check(self, reasons=(), abstained=False):
        return {'reasons': list(reasons), 'abstained': abstained}

    def test_paths(self):
        planned = gate.plan_claims('Người cao tuổi mạnh khỏe: HbA1c <7,5%.', SELECTION)
        ok = [{'label': 'supported', 'supporting_citations': [7]}]
        self.assertEqual(gate.decide(self.check(), planned, ok, True), ('verified_answer', 'all_claims_supported'))
        self.assertEqual(gate.decide(self.check(['number_not_in_evidence']), planned, ok, True)[1], 'deterministic_checks')
        self.assertEqual(gate.decide(self.check(), planned, ok, False)[1], 'verifier_contract_failed')
        swapped = gate.plan_claims('Người cao tuổi mạnh khỏe: HbA1c <8,0%.', SELECTION)
        self.assertEqual(gate.decide(self.check(), swapped, ok, True)[1], 'table_binding_failed')
        english = gate.plan_claims('Nên kiểm tra bàn chân.', [{**SELECTION[4], 'units': SELECTION[4]['units'][:1]}])
        self.assertEqual(gate.decide(self.check(), english, ok, True)[1], 'no_same_language_evidence')
        self.assertEqual(gate.decide(self.check(), planned, [{'label': 'contradicted', 'supporting_citations': []}], True)[1],
                         'claim_contradicted')

    def test_cross_lingual_probes_are_diagnostic(self):
        gating = [i for i, p in enumerate(gate.PROBES) if p['gating']]
        self.assertNotIn(3, gating)
        self.assertNotIn(4, gating)
        self.assertEqual(gate.PROBES[-1]['expected'], 'not_supported')


HEALTHY_TABLE = [{'citation_id': 7, 'title': TITLE5, 'language': 'vi', 'units': [
    unit(0, HEALTHY), unit(1, COMORBID), unit(2, '* Mục tiêu cần cá nhân hóa.', 'note', 'table_context')]}]


def scored(claim, probs=(0.2, 0.75, 0.05)):
    return gate.score_premises(claim, [list(probs)] * len(claim['premises']))


class ComparisonTests(unittest.TestCase):
    def test_relations_cover_symbols_words_ranges_and_trailing_phrases(self):
        cases = {'HbA1c <7,5%': {'7.5': {'lt'}}, 'HbA1c dưới 7,5%': {'7.5': {'lt'}}, 'từ 6,5% trở lên': {'6.5': {'ge'}},
                 '126 mg/dL or above': {'126': {'ge'}}, 'no more than 5 books': {'5': {'le'}},
                 '90-130 mg/dL': {'90': {'range'}, '130': {'range'}}, '5.7% to 6.4%': {'5.7': {'range'}, '6.4': {'range'}},
                 'HbA1c 9% tương ứng 75 mmol/mol': {'9': {'eq'}, '75': {'eq'}}, 'A1C to 7%': {'7': {'eq'}},
                 'over the past 3 months': {'3': {'eq'}}, 'Khách từ 65 tuổi trở lên': {'65': {'ge'}},
                 'HbA1c \u2265 6,5%': {'6.5': {'ge'}}}
        for text, expected in cases.items():
            self.assertEqual(gate.relations(text), {k: frozenset(v) for k, v in expected.items()}, text)
        # A bound in the same direction with another edge is a gap, not a conflict; opposite bounds conflict.
        self.assertEqual(gate.relation_conflicts('HbA1c trên 6,5%', 'HbA1c \u2265 6,5%'), [])
        self.assertEqual(gate.relation_gaps('HbA1c trên 6,5%', 'HbA1c \u2265 6,5%'), ['6.5'])
        self.assertEqual(gate.relation_conflicts('HbA1c dưới 6,5%', 'HbA1c \u2265 6,5%'), ['6.5'])
        self.assertEqual(gate.relation_gaps('Dùng statin từ 40 tuổi', 'Dùng statin từ 40 tuổi trở lên'), ['40'])
        self.assertEqual(gate.relations('nhịn ăn tối thiểu 8 giờ'), {'8': frozenset({'ge'})})
        self.assertEqual(gate.relation_gaps('HbA1c 7%', 'Mục tiêu HbA1c <7%'), ['7'])
        self.assertEqual(gate.relation_conflicts('HbA1c 7%', 'Mục tiêu HbA1c <7%'), [])
        self.assertEqual(gate.relation_conflicts('HbA1c 8%', 'Mục tiêu HbA1c <7%'), [])

    def test_negations_inside_comparisons_do_not_count(self):
        self.assertEqual(gate.negation_words('không quá 5 cuốn, no more than 5'), set())
        self.assertEqual(gate.negation_words("Phòng B không yêu cầu thẻ; it doesn't"), {'không', 'not'})


class V42JudgeTests(unittest.TestCase):
    def plan(self, claim):
        return gate.plan_claims(claim, HEALTHY_TABLE)[0]

    def test_review_cases_are_not_supported_by_a_bound_row(self):
        faithful = self.plan('Người cao tuổi mạnh khỏe cần có HbA1c dưới 7,5%.')
        self.assertEqual(faithful['binding']['status'], 'bound')
        self.assertEqual(gate.judge(faithful, scored(faithful))['label'], 'not_supported')
        self.assertEqual(gate.judge(faithful, scored(faithful, (0.9, 0.05, 0.05)))['label'], 'supported')
        for claim, flag in (('Người cao tuổi mạnh khỏe cần có HbA1c >7,5%.', 'comparator_mismatch'),
                            ('Người cao tuổi mạnh khỏe không cần giữ HbA1c <7,5%.', 'negation_not_in_row')):
            planned = self.plan(claim)
            verdict = gate.judge(planned, scored(planned))
            self.assertEqual((verdict['label'], verdict['reason']), ('not_supported', 'claim_inconsistent_with_source'))
            self.assertIn(flag, verdict['flags'])
        extra = self.plan('Người cao tuổi mạnh khỏe cần có HbA1c <7,5% để chữa khỏi hoàn toàn.')
        self.assertEqual(extra['binding']['status'], 'bound')
        self.assertEqual(gate.judge(extra, scored(extra))['label'], 'not_supported')
        entailed = gate.judge(extra, scored(extra, (0.9, 0.05, 0.05)))
        self.assertEqual((entailed['label'], entailed['rule']), ('supported', 'bound_row_requires_entailment'))
        self.assertEqual(entailed['supporting_units'], [(7, 0)])

    def test_prose_premises_with_other_comparisons_cannot_entail(self):
        selection = [{'citation_id': 1, 'title': 'Chẩn đoán', 'language': 'vi', 'units': [
            unit(0, 'Chẩn đoán đái tháo đường khi HbA1c \u2265 6,5%.', 'sentence')]}]
        planned = gate.plan_claims('Chẩn đoán đái tháo đường khi HbA1c trên 6,5%.', selection)[0]
        verdict = gate.judge(planned, scored(planned, (0.95, 0.03, 0.02)))
        self.assertEqual((verdict['label'], verdict['reason']), ('not_supported', 'claim_inconsistent_with_source'))

    def test_rows_in_another_language_are_never_bound(self):
        english = [{'citation_id': 2, 'title': 'Diabetes medicines', 'language': 'en', 'units': [
            unit(0, 'Drug: Metformin | Starting dose (mg): 500 | Maximum dose (mg): 2550'),
            unit(1, 'Drug: Glipizide | Starting dose (mg): 5 | Maximum dose (mg): 40')]}]
        self.assertEqual(gate.bind_claim('Metformin có liều tối đa 500 mg.', english)['status'], 'not_table')
        self.assertEqual(gate.bind_claim('Metformin has a maximum dose of 500 mg.', english)['status'], 'unbound')
        self.assertEqual(gate.bind_claim('Metformin has a maximum dose of 2550 mg.', english)['status'], 'bound')
        short = [{'citation_id': 4, 'title': 'Tương quan', 'language': 'vi', 'units': [unit(0, 'HbA1c (%): 9 | Glucose (mmol/L): 12')]}]
        self.assertEqual(gate.bind_claim('HbA1c 9% tương ứng glucose 12 mmol/L.', short)['status'], 'bound')

    def test_translation_invariants(self):
        source = 'Người cao tuổi mạnh khỏe cần có HbA1c dưới 7,5%.'
        good = 'Healthy older adults should have an HbA1c below 7.5%.'
        self.assertEqual(gate.translation_failures(source, good, source), [])
        cases = {'numbers_changed': 'Healthy older adults should have an HbA1c below 8%.',
                 'comparisons_changed': 'Healthy older adults should have an HbA1c above 7.5%.',
                 'negation_changed': 'Healthy older adults should not have an HbA1c below 7.5%.',
                 'wrong_language': source}
        for failure, translation in cases.items():
            self.assertIn(failure, gate.translation_failures(source, translation, source), failure)

    def test_translated_verdicts_pass_without_same_language_premises(self):
        planned = gate.plan_claims('Nên kiểm tra bàn chân.', [{**SELECTION[4], 'units': SELECTION[4]['units'][:1]}])
        check = {'reasons': [], 'abstained': False}
        translated = [{'label': 'supported', 'supporting_citations': [5], 'path': 'translated'}]
        self.assertEqual(gate.decide(check, planned, translated, True), ('verified_answer', 'all_claims_supported'))
        failed = [{'label': 'not_supported', 'supporting_citations': [], 'reason': 'translation_not_equivalent'}]
        self.assertEqual(gate.decide(check, planned, failed, True)[1], 'translation_not_equivalent')


class SecondReviewTests(unittest.TestCase):
    def test_units_are_compared_across_languages_and_with_premises(self):
        self.assertEqual(gate.quantities('90 mg/dL'), {'90': frozenset({'mg/dl'})})
        self.assertEqual(gate.quantities('2 lần mỗi ngày'), gate.quantities('2 times a day'))
        self.assertEqual(gate.quantities('30 đến 60 phút'), gate.quantities('30-60 minutes'))
        self.assertEqual(gate.quantities('Khách từ 65 tuổi trở lên'), gate.quantities('visitors aged 65 and over'))
        source = 'Nồng độ glucose là 90 mg/dL.'
        self.assertIn('units_changed', gate.translation_failures(source, 'The glucose level is 90 mmol/L.', source))
        self.assertEqual(gate.translation_failures(source, 'The glucose level is 90 mg/dL.', source), [])
        self.assertEqual(gate.unit_conflicts('Glucose 90 mg/dL.', 'Glucose 90 mmol/L.'), ['90'])
        self.assertEqual(gate.unit_conflicts('Glucose 90 mg/dL.', 'Glucose (mg/dL): 90'), [])
        selection = [{'citation_id': 1, 'title': 'Glucose', 'language': 'vi',
                      'units': [unit(0, 'Glucose lúc đói là 90 mmol/L.', 'sentence')]}]
        planned = gate.plan_claims('Glucose lúc đói là 90 mg/dL.', selection)[0]
        verdict = gate.judge(planned, scored(planned, (0.97, 0.02, 0.01)))
        self.assertEqual(verdict['reason'], 'claim_inconsistent_with_source')

    def test_row_checks_use_the_cells_the_claim_mentions(self):
        insulin = [{'citation_id': 1, 'title': TITLE15, 'language': 'vi', 'units': [unit(0, GLARGINE), unit(1, NPH)]}]
        cases = {'Insulin glargine có đỉnh tác dụng, kéo dài tác dụng 24 giờ.': ('negation_dropped', 'not_supported'),
                 'Insulin glargine không kéo dài tác dụng 24 giờ.': ('negation_not_in_row', 'not_supported'),
                 'Insulin glargine không có đỉnh tác dụng, kéo dài tác dụng 24 giờ.': (None, 'not_supported'),
                 'Insulin glargine khởi đầu tác dụng 30 đến 60 phút.': (None, 'not_supported'),
                 'Insulin glargine khởi đầu tác dụng sau 30 đến 60 phút.': (None, 'not_supported')}
        for claim, (flag, label) in cases.items():
            planned = gate.plan_claims(claim, insulin)[0]
            self.assertEqual(planned['binding']['status'], 'bound', claim)
            verdict = gate.judge(planned, scored(planned))
            self.assertEqual(verdict['label'], label, claim)
            if flag:
                self.assertIn(flag, verdict['flags'], claim)
        # Blocking row negation flags still prevent entailment even when NLI scores high.
        for claim, flag in (('Insulin glargine có đỉnh tác dụng, kéo dài tác dụng 24 giờ.', 'negation_dropped'),
                            ('Insulin glargine không kéo dài tác dụng 24 giờ.', 'negation_not_in_row')):
            planned = gate.plan_claims(claim, insulin)[0]
            verdict = gate.judge(planned, scored(planned, (0.95, 0.03, 0.02)))
            self.assertEqual(verdict['label'], 'not_supported', claim)
            self.assertIn(flag, verdict['flags'], claim)


class ThirdReviewTests(unittest.TestCase):
    def test_values_are_tied_to_the_column_of_their_clause(self):
        cells = gate.labeled_cells('Đối tượng: Người cao tuổi | Glucose trước ăn (mg/dL): 90 | Glucose sau ăn (mg/dL): 130')
        used = {'90', '130'}
        self.assertEqual(gate.alignment_flags('Glucose trước ăn 130 mg/dL và sau ăn 90 mg/dL.', cells, used),
                         ['value_in_wrong_column'])
        self.assertEqual(gate.alignment_flags('Glucose trước ăn 90 mg/dL, sau ăn 130 mg/dL.', cells, used), [])
        self.assertEqual(gate.alignment_flags('Glucose 90 mg/dL trước ăn và 130 mg/dL sau ăn.', cells, used), [])
        # Syntactically ambiguous phrasings ('lần lượt' or unlabeled clauses) are left to neural entailment.
        self.assertEqual(gate.alignment_flags('Trước ăn và sau ăn lần lượt là 90 và 130 mg/dL.', cells, used), [])
        self.assertEqual(gate.alignment_flags('Glucose trước ăn hoặc sau ăn 90 mg/dL.', cells, {'90'}),
                         ['value_in_wrong_column'])
        self.assertEqual(gate.alignment_flags('Người cao tuổi: 90 mg/dL.', cells, {'90'}), [])

    def test_units_in_labels_separate_columns_without_distinct_words(self):
        cells = gate.labeled_cells('HbA1c (%): 9 | HbA1c (mmol/mol): 75 | Glucose huyết trung bình (mmol/L): 12')
        self.assertEqual(gate.label_unit('Glucose huyết trung bình (mmol/L)'), 'mmol/l')
        self.assertEqual(gate.alignment_flags('HbA1c 9% tương ứng với 75 mmol/mol.', cells, {'9', '75'}), [])
        self.assertEqual(gate.alignment_flags('HbA1c 75% tương ứng với 9 mmol/mol.', cells, {'9', '75'}),
                         ['value_in_wrong_column'])


class FourthReviewTests(unittest.TestCase):
    def glucose_cells(self, separator):
        return gate.labeled_cells(f'Đối tượng: Người cao tuổi | Glucose trước ăn (mmol/L): 5{separator}5 | '
                                  f'Glucose sau ăn (mmol/L): 7{separator}5')

    def test_decimal_commas_and_points_give_the_same_verdict(self):
        for separator in (',', '.'):
            cells, used = self.glucose_cells(separator), {'5.5', '7.5'}
            swapped = f'Glucose trước ăn 7{separator}5 mmol/L và sau ăn 5{separator}5 mmol/L.'
            correct = f'Glucose trước ăn 5{separator}5 mmol/L, sau ăn 7{separator}5 mmol/L.'
            self.assertEqual(gate.alignment_flags(swapped, cells, used), ['value_in_wrong_column'], separator)
            self.assertEqual(gate.alignment_flags(correct, cells, used), [], separator)
        self.assertEqual(gate.CLAUSE_BREAK.split('glucose 7,5 mmol/l, sau ăn 5.5; hba1c 7%.'),
                         ['glucose 7,5 mmol/l', ' sau ăn 5.5', ' hba1c 7%', ''])


class V44Tests(unittest.TestCase):
    def test_values_take_the_column_named_just_before_them(self):
        cells = gate.labeled_cells('HbA1c (%): 7 | HbA1c (mmol/mol): 53 | Glucose huyết trung bình (mmol/L): 8,6')
        used = {'7', '8.6'}
        self.assertEqual(gate.alignment_flags('HbA1c 7% tương ứng với glucose huyết trung bình 8,6 mmol/L.', cells, used), [])
        self.assertEqual(gate.alignment_flags('Glucose huyết trung bình 8,6 mmol/L ứng với HbA1c 7%.', cells, used), [])
        self.assertEqual(gate.alignment_flags('HbA1c 8,6% tương ứng với glucose huyết trung bình 7 mmol/L.', cells, used),
                         ['value_in_wrong_column'])
        # Without conflicting units, a claim mentioning both columns passes alignment and is verified by NLI.
        self.assertEqual(gate.alignment_flags('HbA1c 7 tương ứng với glucose huyết trung bình 8,6.', cells, used), [])

    def test_a_range_keeps_the_column_named_before_it(self):
        cells = gate.labeled_cells('Đối tượng: Người lớn | Glucose trước ăn (mg/dL): 90-130 | Glucose sau ăn (mg/dL): 180')
        self.assertEqual(gate.alignment_flags('Glucose trước ăn 90 đến 130 mg/dL.', cells, {'90', '130'}), [])
        self.assertEqual(gate.alignment_flags('Glucose trước ăn 180 mg/dL.', cells, {'180'}), ['value_in_wrong_column'])

    LIBRARY = [{'citation_id': 6, 'title': 'Quy định thư viện', 'language': 'vi', 'units': [
        unit(0, 'Thẻ được cấp theo 1 trong 3 hạng sau đây: a) Hạng thường cho khách dưới 18 tuổi.', 'sentence'),
        unit(1, 'Hạng thường được miễn phí.', 'sentence'),
        unit(2, 'b) Hạng bạc cho khách từ 18 tuổi trở lên.', 'sentence')]}]

    def test_bullets_are_checked_against_the_span_from_their_lead_in(self):
        answer = 'Thẻ được cấp theo 1 trong 3 hạng:\n- Hạng bạc cho khách từ 18 tuổi trở lên.'
        planned = gate.plan_claims(answer, self.LIBRARY)[0]
        spans = [p for p in planned['premises'] if p['kind'] == 'span']
        self.assertEqual([p['unit_indices'] for p in spans], [[0, 1], [0, 2]])
        # The shorter span states 18 only as "dưới 18", so it cannot support "từ 18 trở lên".
        self.assertIn('comparator_mismatch', gate.premise_flags(planned['hypothesis'], spans[0]))
        probs = [[0.95, 0.03, 0.02] if p['kind'] == 'span' else [0.2, 0.75, 0.05] for p in planned['premises']]
        verdict = gate.judge(planned, gate.score_premises(planned, probs))
        self.assertEqual((verdict['label'], verdict['supporting_units']), ('supported', [(6, 0), (6, 2)]))
        unit_flags = [s['flags'] for s in gate.score_premises(planned, probs) if s['kind'] == 'unit' and s['unit_index'] == 2]
        self.assertIn('number_not_in_premise', unit_flags[0])

    def test_spans_keep_comparisons_and_need_numbered_lead_ins(self):
        changed = gate.plan_claims('Thẻ được cấp theo 1 trong 3 hạng:\n- Hạng bạc cho khách trên 18 tuổi.', self.LIBRARY)[0]
        span = [p for p in changed['premises'] if p['kind'] == 'span']
        self.assertTrue(span)
        self.assertIn('comparator_mismatch', gate.premise_flags(changed['hypothesis'], span[0]))
        verdict = gate.judge(changed, scored(changed, (0.95, 0.03, 0.02)))
        self.assertEqual((verdict['label'], verdict['reason']), ('not_supported', 'claim_inconsistent_with_source'))
        # Premises lacking a number do not hide the comparison that blocked the complete ones.
        self.assertEqual(verdict['blocked_by'], ['comparator_mismatch', 'comparator_unstated'])
        plain = gate.plan_claims('Thẻ có các hạng:\n- Hạng bạc cho khách từ 18 tuổi trở lên.', self.LIBRARY)[0]
        self.assertFalse([p for p in plain['premises'] if p['kind'] == 'span'])

    def test_claims_may_name_the_source_the_generator_saw(self):
        library = [{**self.LIBRARY[0], 'title': 'Chương 1 / Cấp thẻ', 'source': 'Sở Văn hóa 2019, Quy định thư viện'}]
        answer = 'Theo Sở Văn hóa 2019, thẻ được cấp theo 1 trong 3 hạng:\n- Hạng bạc cho khách từ 18 tuổi trở lên.'
        planned = gate.plan_claims(answer, library)[0]
        spans = [p for p in planned['premises'] if p['kind'] == 'span']
        self.assertEqual([p['unit_indices'] for p in spans], [[0, 1], [0, 2]])
        self.assertNotIn('number_not_in_premise', gate.premise_flags(planned['hypothesis'], spans[1]))
        # Without the source name, the year is in no premise and every premise is blocked.
        bare = gate.plan_claims(answer, [{**library[0], 'source': ''}])[0]
        self.assertTrue(all('number_not_in_premise' in gate.premise_flags(bare['hypothesis'], p) for p in bare['premises']))
        # Numbers of the source name never count as table values.
        rows = [{'citation_id': 1, 'title': 'Theo dõi', 'source': 'Hướng dẫn típ 2', 'language': 'vi',
                 'units': [unit(0, 'Đối tượng: Người lớn | Số lần đo (lần/ngày): 2')]}]
        self.assertEqual(gate.bind_claim('Người lớn đo 2 lần/ngày.', rows)['table_numbers'], ['2'])


class V45Tests(unittest.TestCase):
    SOURCES = [{'citation_id': 1, 'title': 'Metformin', 'language': 'vi', 'units': [
        unit(0, 'Tác dụng phụ thường gặp là buồn nôn, đau bụng, tiêu chảy.', 'sentence'),
        unit(1, 'Không dùng metformin khi suy thận nặng vì dễ gây buồn nôn, đau bụng, tiêu chảy kéo dài.', 'sentence')]},
        {'citation_id': 2, 'title': 'Sulfonylurea', 'language': 'vi', 'units': [
            unit(0, 'Tác dụng phụ thường gặp là hạ glucose máu và tăng cân.', 'sentence')]}]

    def verdict(self, claim, probabilities):
        """Judge a claim with scripted NLI probabilities per (citation, unit); other premises are neutral."""
        planned = gate.plan_claims(claim, self.SOURCES)[0]
        probs = [probabilities.get((p['citation_id'], p['unit_index']), (0.1, 0.8, 0.1)) for p in planned['premises']]
        return gate.judge(planned, gate.score_premises(planned, probs))

    def test_only_documents_that_entail_a_claim_can_contradict_it(self):
        claim = 'Tác dụng phụ thường gặp của metformin là buồn nôn, đau bụng, tiêu chảy.'
        entailed, contradicting = (0.96, 0.02, 0.02), (0.02, 0.08, 0.9)
        other = self.verdict(claim, {(1, 0): entailed, (2, 0): contradicting})
        self.assertEqual((other['label'], other['supporting_citations'], other['contradicted_elsewhere']),
                         ('supported', [1], [2]))
        # A related sentence of the entailing document, such as a condition or an exception, still blocks a
        # paraphrase; one sharing under half of the claim's words does not.
        paraphrase = 'Metformin thường gây buồn nôn, đau bụng, tiêu chảy.'
        blocked = self.verdict(paraphrase, {(1, 0): entailed, (1, 1): contradicting})
        self.assertEqual((blocked['label'], blocked['nli_contradiction']), ('not_supported', 0.9))
        # A passage about another drug fails the name check, so it cannot mark the claim contradicted.
        self.assertEqual(self.verdict(claim, {(2, 0): contradicting})['label'], 'not_supported')
        self.assertEqual(self.verdict(claim, {(1, 1): contradicting})['nli_contradiction'], 0.9)
        # Only a word-for-word copy is the source's own statement; a restatement is read as any paraphrase.
        restated = self.verdict(claim, {(1, 0): entailed, (1, 1): contradicting})
        self.assertEqual((restated['label'], restated['nli_contradiction']), ('not_supported', 0.9))

    def test_unconfirmed_claims_are_left_out_and_other_failures_withhold_the_draft(self):
        planned = gate.plan_claims('Người bệnh nên kiểm tra bàn chân. Điều này giúp phát hiện vết thương sớm. '
                                   'Người bệnh không nên ngâm chân.', SELECTION)
        self.assertEqual([p.get('antecedent') for p in planned], [None, 0, None])
        check = {'reasons': [], 'abstained': False}
        ok = {'label': 'supported', 'supporting_citations': [5], 'supporting_units': [(5, 1)]}
        unconfirmed = {'label': 'not_supported', 'supporting_citations': [], 'reason': 'claim_not_verified'}
        contradicted = {'label': 'contradicted', 'supporting_citations': [], 'reason': 'claim_contradicted'}
        self.assertEqual(gate.decide(check, planned, [ok] * 3, True), ('verified_answer', 'all_claims_supported'))
        self.assertEqual(gate.decide(check, planned, [ok, ok, unconfirmed], True),
                         ('verified_answer', 'unconfirmed_claims_omitted'))
        self.assertEqual(gate.shown_claims(planned, [ok, ok, unconfirmed]), {0, 1})
        # A claim continuing an unconfirmed one is left out with it.
        self.assertEqual(gate.shown_claims(planned, [unconfirmed, ok, ok]), {2})
        self.assertEqual(gate.decide(check, planned, [ok, ok, contradicted], True), ('fallback', 'claim_contradicted'))
        self.assertEqual(gate.decide(check, planned, [unconfirmed] * 3, True), ('fallback', 'claim_not_verified'))


class V452Tests(unittest.TestCase):
    def test_source_abbreviations_are_spelled_out_for_nli_only(self):
        premise, hypothesis = gate.nli_pair('Tất cả các BN ĐTĐ phải được kiểm tra HA.', 'BNP tăng ở BN.')
        self.assertEqual(premise, 'Tất cả các bệnh nhân đái tháo đường phải được kiểm tra huyết áp.')
        self.assertEqual(hypothesis, 'BNP tăng ở bệnh nhân.')

    def test_minute_abbreviation_matches_the_spelled_unit(self):
        self.assertEqual(gate.unit_conflicts('eGFR < 60 mL/phút/1,73m2', 'eGFR < 60mL/ph/1,73m2'), [])
        self.assertEqual(gate.unit_conflicts('eGFR < 60 mg/phút', 'eGFR < 60mL/ph'), ['60'])


class V46Tests(unittest.TestCase):
    SECTIONS = [{'citation_id': 1, 'title': 'Phụ lục 01 / 5. Ức chế enzyme alpha-glucosidase', 'language': 'vi', 'units': [
        unit(0, 'Thuốc dùng đơn độc không gây hạ glucose máu.', 'sentence')]},
        {'citation_id': 2, 'title': 'PHẦN 8 / 4. Bàn chân người ĐTĐ', 'language': 'vi', 'units': [
            unit(0, 'd) Thực hiện đánh giá bàn chân toàn diện ít nhất mỗi năm một lần.', 'sentence'),
            unit(1, 'e) Tất cả các BN ĐTĐ phải được kiểm tra bàn chân vào mỗi lần khám bệnh.', 'sentence'),
            unit(2, 'Không ngâm chân trong nước nóng.', 'sentence')]}]

    def premise(self, planned, cid, index):
        return next(p for p in planned['premises'] if p['citation_id'] == cid and p['unit_index'] == index)

    def test_a_drug_named_in_the_claim_must_be_named_in_the_premise(self):
        planned = gate.plan_claims('Metformin dùng đơn độc không gây hạ glucose máu.', self.SECTIONS)[0]
        self.assertIn('name_not_in_premise', gate.premise_flags(planned['hypothesis'], self.premise(planned, 1, 0)))
        probs = [(0.97, 0.02, 0.01) if p['citation_id'] == 1 else (0.1, 0.8, 0.1) for p in planned['premises']]
        self.assertEqual(gate.judge(planned, gate.score_premises(planned, probs))['label'], 'not_supported')
        generic = gate.plan_claims('Thuốc dùng đơn độc không gây hạ glucose máu.', self.SECTIONS)[0]
        self.assertNotIn('name_not_in_premise', gate.premise_flags(generic['hypothesis'], self.premise(generic, 1, 0)))

    def test_a_restated_source_unit_needs_entailment_ranked_first(self):
        claim = 'Tất cả người bệnh đái tháo đường phải được kiểm tra bàn chân vào mỗi lần khám bệnh.'
        planned = gate.plan_claims(claim, self.SECTIONS)[0]

        def judge(table):
            keys = [(p['citation_id'], p['unit_index']) for p in planned['premises']]
            return gate.judge(planned, gate.score_premises(planned, [table.get(k, (0.1, 0.8, 0.1)) for k in keys]))

        verdict = judge({(2, 1): (0.83, 0.12, 0.05)})
        self.assertEqual((verdict['label'], verdict['rule'], verdict['supporting_units']),
                         ('supported', 'prose_same_language_entailment', [(2, 1)]))
        self.assertEqual(judge({(2, 1): (0.3, 0.6, 0.1)})['label'], 'not_supported')

    def test_a_copy_keeps_its_negation_and_a_moved_negation_is_no_copy(self):
        kept = gate.plan_claims('Trong nước nóng thì không ngâm chân.', self.SECTIONS)[0]
        self.assertNotIn('copies_unit', gate.premise_flags(kept['hypothesis'], self.premise(kept, 2, 2)))
        copied = gate.plan_claims('Không ngâm chân trong nước nóng.', self.SECTIONS)[0]
        self.assertIn('copies_unit', gate.premise_flags(copied['hypothesis'], self.premise(copied, 2, 2)))

    def test_sentences_about_sources_are_left_out_and_left_out_qualifiers_withhold_the_draft(self):
        shown = 'Tất cả người bệnh đái tháo đường phải được kiểm tra bàn chân vào mỗi lần khám bệnh. '
        planned = gate.plan_claims(shown + 'Tài liệu không đề cập việc cắt móng chân.', self.SECTIONS)
        self.assertEqual(planned[1]['binding']['status'], 'about_sources')
        check = {'reasons': [], 'abstained': False}
        ok = {'label': 'supported', 'supporting_citations': [2], 'supporting_units': [(2, 1)]}
        unconfirmed = {'label': 'not_supported', 'supporting_citations': []}
        self.assertEqual(gate.decide(check, planned, [ok, unconfirmed], True),
                         ('verified_answer', 'unconfirmed_claims_omitted'))
        hedged = gate.plan_claims(shown + 'Tuy nhiên, bằng chứng không nêu rõ việc cắt móng chân.', self.SECTIONS)
        self.assertEqual(gate.decide(check, hedged, [ok, unconfirmed], True),
                         ('fallback', 'omitted_claim_qualifies_answer'))
        self.assertIsNone(gate.ABOUT_SOURCES.search('Theo tài liệu người bệnh không có triệu chứng.'))

    def test_entailment_needs_a_premise_holding_half_of_the_claim_words(self):
        claim = 'Hạ đường huyết khi ngủ có dấu hiệu ngủ không yên, đổ mồ hôi, bồn chồn và run rẩy.'
        source = [{'citation_id': 1, 'title': 'Insulin / Tác dụng phụ', 'language': 'vi', 'units': [
            unit(0, 'Hiện tượng Somogyi thường xảy ra vào giữa đêm khi quá liều insulin.', 'sentence')]}]
        planned = gate.plan_claims(claim, source)[0]
        self.assertIn('few_shared_words', gate.premise_flags(planned['hypothesis'], planned['premises'][0]))
        verdict = gate.judge(planned, gate.score_premises(planned, [(0.95, 0.03, 0.02)] * len(planned['premises'])))
        self.assertEqual((verdict['label'], verdict.get('reason')), ('not_supported', None))
        self.assertLess(gate.shared_words(claim, source[0]['units'][0]['text']), gate.MIN_SHARED_WORDS)
        self.assertEqual(gate.shared_words('Các BN ĐTĐ cần kiểm tra bàn chân.',
                                           'Người bệnh đái tháo đường cần kiểm tra bàn chân.'), 1.0)


class V461Tests(unittest.TestCase):
    TABLE4 = 'Hướng dẫn ĐTĐ típ 2 (2020) / Bảng 4: Mục tiêu điều trị cho BN ĐTĐ ở người trưởng thành, không có thai'
    TABLE14 = [{'citation_id': 1, 'title': 'Hướng dẫn ĐTĐ típ 2 (2020) / Bảng 14: Tóm tắt liều dùng', 'language': 'vi',
                'units': [unit(0, 'Bảng 14: Tóm tắt liều dùng', 'caption'),
                          unit(1, 'Thuốc: Gliclazide | Hàm lượng: 80 mg | Liều mỗi ngày: 40mg-320 mg viên thường, '
                                  'chia uống 2-3 lần'),
                          unit(2, 'Thuốc: Gliclazide | Hàm lượng: 30-60 mg dạng phóng thích chậm | Liều mỗi ngày: '
                                  '30-120 mg dạng phóng thích chậm, uống 1 lần/ngày')]},
               {'citation_id': 2, 'title': 'Phụ lục 01 / Sulfonylurea', 'language': 'vi', 'units': [
                   unit(0, 'Gliclazide dạng phóng thích chậm 30 mg, liều 30-120 mg, uống 1 lần/ngày.', 'sentence')]}]

    def test_an_anaphor_after_a_contrast_word_continues_the_previous_claim(self):
        answer = 'Xét nghiệm HbA1c phản ánh glucose huyết trong 3 tháng. Riêng xét nghiệm này không cần nhịn ăn.'
        planned = gate.plan_claims(answer, SELECTION)
        self.assertEqual([p.get('antecedent') for p in planned], [None, 0])
        self.assertTrue(planned[1]['hypothesis'].startswith('Xét nghiệm HbA1c'))
        other = gate.plan_claims('Mục tiêu cần cá nhân hóa. Riêng người cao tuổi cần mục tiêu khác.', SELECTION)
        self.assertEqual([p.get('antecedent') for p in other], [None, None])

    def test_a_negation_copied_from_the_table_title_is_its_scope(self):
        premise = {'kind': 'bound_row', 'row_text': 'Mục tiêu: HbA1c | Chỉ số: < 7% (53mmol/mol)',
                   'row_title': self.TABLE4, 'row_context': 'Bảng 4: Mục tiêu điều trị', 'text': ''}
        scope = 'Mục tiêu HbA1c ở người trưởng thành không có thai là < 7% (53mmol/mol).'
        self.assertNotIn('negation_not_in_row', gate.row_flags(scope, premise))
        self.assertIn('negation_not_in_row', gate.row_flags('Mục tiêu HbA1c không phải là < 7% (53mmol/mol).', premise))
        self.assertIn('negation_not_in_row', gate.row_flags('Mục tiêu HbA1c ở người có thai không là < 7%.', premise))

    def test_another_row_of_the_entailing_table_cannot_contradict_the_claim(self):
        claim = 'Gliclazide dạng phóng thích chậm: liều mỗi ngày 30-120 mg, uống 1 lần/ngày.'
        planned = gate.plan_claims(claim, self.TABLE14)[0]
        self.assertEqual(planned['binding']['status'], 'not_table')
        keys = [(p['citation_id'], p['kind'], p['unit_index']) for p in planned['premises']]

        def verdict(table):
            return gate.judge(planned, gate.score_premises(planned, [table.get(k, (0.1, 0.8, 0.1)) for k in keys]))

        entailed, contradicting = (0.9, 0.05, 0.05), (0.005, 0.005, 0.99)
        self.assertEqual(verdict({(1, 'unit', 2): entailed, (1, 'unit', 1): contradicting})['label'], 'supported')
        # Prose entailment does not make table rows other entries, but a row lacking the claim's numbers states
        # another entry: its NLI contradiction does not block the claim.
        self.assertIn('number_not_in_premise', gate.premise_flags(planned['hypothesis'], planned['premises'][keys.index((1, 'unit', 1))]))
        self.assertEqual(verdict({(1, 'document', None): entailed, (1, 'unit', 1): contradicting})['label'],
                         'supported')
        # A row stating the claim's numbers can still contradict it.
        sibling = [dict(self.TABLE14[0], units=[*self.TABLE14[0]['units'],
                                                 unit(3, 'Thuốc: Gliclazide | Liều mỗi ngày: 30-120 mg, uống 1 lần/tuần')]),
                   self.TABLE14[1]]
        planned = gate.plan_claims(claim, sibling)[0]
        keys = [(p['citation_id'], p['kind'], p['unit_index']) for p in planned['premises']]
        self.assertEqual(verdict({(1, 'unit', 2): entailed, (1, 'unit', 3): contradicting})['label'], 'not_supported')

    def test_blood_pressure_and_blood_glucose_are_whole_terms(self):
        pressure = 'Nên tránh các hoạt động làm tăng huyết áp nhiều như cử tạ.'
        self.assertLess(gate.shared_words('Có rủi ro làm đường huyết tăng lên.', pressure), gate.MIN_SHARED_WORDS)
        self.assertEqual(gate.shared_words('HbA1c phản ánh đường huyết trung bình.',
                                           'HbA1c phản ánh glucose huyết trung bình.'), 1.0)
        self.assertEqual(gate.shared_words('HA tâm thu dưới 140 mmHg.', 'Huyết áp tâm thu < 140 mmHg.'), 1.0)


class V462Tests(unittest.TestCase):
    SOURCE = [{'citation_id': 1, 'title': 'PHẦN 2 / 2. Phân loại', 'source': 'Bộ Y tế 2020', 'language': 'vi', 'units': [
        unit(0, 'b) Đái tháo đường típ 2 (do giảm chức năng của tế bào beta tụy tiến triển trên nền tảng đề kháng '
                'insulin).', 'sentence'),
        unit(1, 'Amylase máu có thể tăng ở BN nhiễm toan ketone mà không có viêm tụy.', 'sentence')]}]

    def verdict(self, claim, probs=(0.3, 0.5, 0.2)):
        planned = gate.plan_claims(claim, self.SOURCE)[0]
        return planned, gate.judge(planned, gate.score_premises(planned, [probs] * len(planned['premises'])))

    def test_a_word_for_word_copy_needs_no_nli(self):
        for claim in ('Đái tháo đường típ 2 (do giảm chức năng của tế bào beta tụy tiến triển trên nền tảng đề kháng '
                      'insulin).',
                      'Theo Bộ Y tế 2020, amylase máu có thể tăng ở bệnh nhân nhiễm toan ketone mà không có viêm tụy.'):
            _, verdict = self.verdict(claim)
            self.assertEqual((verdict['label'], verdict['rule']), ('supported', 'copied_source_unit'), claim)
        # An attribution to another source is not part of a copy.
        _, verdict = self.verdict('Theo NIDDK, amylase máu có thể tăng ở BN nhiễm toan ketone mà không có viêm tụy.')
        self.assertNotEqual(verdict.get('rule'), 'copied_source_unit')

    def test_an_attribution_may_write_the_word_for_year_before_the_year_of_its_source(self):
        """"Theo Bộ Y tế năm 2020, ..." names the same source as "Theo Bộ Y tế 2020, ..."."""
        body = 'amylase máu có thể tăng ở bệnh nhân nhiễm toan ketone mà không có viêm tụy.'
        for opening in ('Theo Bộ Y tế năm 2020, ', 'Theo hướng dẫn của Bộ Y tế năm 2020, '):
            _, verdict = self.verdict(opening + body)
            self.assertEqual((verdict['label'], verdict['rule']), ('supported', 'copied_source_unit'), opening)
        # Another year, or a year after another word, is not the source the generator saw.
        for opening in ('Theo Bộ Y tế năm 2019, ', 'Theo Bộ Y tế tháng 2020, ', 'Theo NIDDK năm 2020, '):
            _, verdict = self.verdict(opening + body)
            self.assertNotEqual(verdict.get('rule'), 'copied_source_unit', opening)
        self.assertEqual(gate.plain_attribution('Theo Bộ Y tế năm 2020, trong năm 2020 có thay đổi.'),
                         'Theo Bộ Y tế 2020, trong năm 2020 có thay đổi.')
        self.assertEqual(gate.plain_attribution('Trong năm 2020 có thay đổi.'), 'Trong năm 2020 có thay đổi.')

    def test_failed_claims_are_labelled_from_related_passages_only(self):
        """Conflict needs a related passage stating the claim's numbers differently; NLI alone is not enough."""
        def entry(kind, probs, flags):
            return {'citation_id': 1, 'kind': kind, 'unit_index': 0, 'probs': list(probs), 'flags': list(flags)}
        claim = 'Insulin cần bảo quản trong ngăn mát tủ lạnh.'
        near, far = 'Insulin cần bảo quản trong ngăn mát.', 'Insulin cần bảo quản cẩn thận.'

        def findings(*items):
            return gate.review_findings({'hypothesis': claim, 'premises': [{'text': text} for text, _ in items]},
                                        [scored for _, scored in items])

        self.assertIsNone(findings((near, entry('unit', (0.1, 0.1, 0.8), ['few_shared_words'])),
                                   (near, entry('document', (0.1, 0.1, 0.8), []))))
        against = findings((near, entry('unit', (0.6, 0.3, 0.1), [])), (far, entry('unit', (0.05, 0.1, 0.85), [])))
        self.assertEqual((against['relation'], against['probs'][2]), ('closest', 0.1))
        differs = findings((near, entry('unit', (0.2, 0.7, 0.1), ['comparator_mismatch'])),
                           (near, entry('unit', (0.6, 0.3, 0.1), ['number_not_in_premise', 'unit_mismatch'])))
        self.assertEqual((differs['relation'], differs['differences']), ('differs', ['comparator_mismatch']))
        # The nearest passage holds more of the claim's words; entailment only breaks a tie.
        closest = findings((far, entry('unit', (0.6, 0.3, 0.1), ['name_not_in_premise'])),
                           (near, entry('unit', (0.2, 0.7, 0.1), ['number_not_in_premise'])))
        self.assertEqual((closest['relation'], closest['probs'][0]), ('closest', 0.2))
        tied = findings((near, entry('unit', (0.2, 0.7, 0.1), [])), (near, entry('unit', (0.6, 0.3, 0.1), [])))
        self.assertEqual(tied['probs'][0], 0.6)
        planned, verdict = self.verdict('Amylase máu có thể tăng ở BN nhiễm toan ketone mà có viêm tụy.', (0.95, 0.03, 0.02))
        self.assertEqual(gate.review_status(planned, verdict), 'unconfirmed')
        self.assertEqual(gate.review_status(planned, {**verdict, 'nearest': differs}), 'conflict')
        self.assertEqual(gate.review_status(planned, {**verdict, 'nearest': closest}), 'unconfirmed')
        self.assertEqual(gate.review_status(planned, {**verdict, 'label': 'contradicted'}), 'conflict')
        passed, supported = self.verdict('Amylase máu có thể tăng ở BN nhiễm toan ketone mà không có viêm tụy.')
        self.assertEqual(gate.review_status(passed, supported), 'supported')

    def test_a_flipped_negation_or_direction_cannot_be_supported(self):
        for claim in ('Amylase máu có thể tăng ở BN nhiễm toan ketone mà có viêm tụy.',
                      'Đái tháo đường típ 2 do tăng chức năng của tế bào beta tụy trên nền đề kháng insulin.'):
            planned, verdict = self.verdict(claim, (0.95, 0.03, 0.02))
            self.assertEqual(verdict['label'], 'not_supported', claim)
            self.assertIn('polarity_flipped', verdict['flags'])
        self.assertFalse(gate.polarity_flipped('Người bệnh không nên ngâm chân trong nước nóng.',
                                               'Không ngâm chân trong nước nóng.'))
        self.assertFalse(gate.polarity_flipped('Nên tập thể dục 5 ngày mỗi tuần.',
                                               'Không tập thể dục nếu đói. Nên tập thể dục hằng ngày.'))

    def test_column_label_words_do_not_name_another_row(self):
        table = [{'citation_id': 1, 'title': TITLE15, 'language': 'vi', 'units': [
            unit(0, GLARGINE), unit(1, NPH),
            unit(2, 'Loại insulin: Human regular | Khởi đầu tác dụng: 30-60 phút | Đỉnh tác dụng: 2 giờ | '
                    'Thời gian kéo dài tác dụng: 6-8 giờ')]}]
        claim = 'Insulin Human regular khởi đầu tác dụng sau 30-60 phút, đỉnh tác dụng 2 giờ, kéo dài tác dụng 6-8 giờ.'
        self.assertEqual(gate.bind_claim(claim, table)['rows'], [{'citation_id': 1, 'unit_index': 2}])

    def test_a_section_heading_is_not_a_flipped_phrase(self):
        selection = [{'citation_id': 1, 'title': 'PHỤ LỤC 02 / 3. Bảo quản', 'language': 'vi', 'units': [
            unit(0, 'Không được để trong ngăn đá làm hỏng insulin.', 'sentence')]}]
        planned = gate.plan_claims('Insulin không nên bảo quản trong ngăn đá.', selection)[0]
        self.assertNotIn('polarity_flipped', gate.premise_flags(planned['hypothesis'], planned['premises'][0]))


class V463Tests(unittest.TestCase):
    def test_an_unrelated_premise_cannot_contradict(self):
        source = [{'citation_id': 2, 'title': 'Phụ lục 01 / 2. Metformin', 'language': 'vi', 'units': [
            unit(0, 'Thuốc dùng đơn độc không gây hạ glucose máu, không làm thay đổi cân nặng hoặc có thể giảm cân '
                    'nhẹ, làm giảm hấp thu vitamin B12 nhưng ít khi gây thiếu máu.', 'sentence'),
            unit(1, 'Tác dụng phụ thường gặp là buồn nôn, đau bụng, tiêu chảy.', 'sentence')]}]
        planned = gate.plan_claims('Metformin dùng đơn độc không gây hạ glucose máu.', source)[0]
        keys = [(p['kind'], p['unit_index']) for p in planned['premises']]
        table = {('unit', 0): (0.93, 0.05, 0.02), ('unit', 1): (0.05, 0.06, 0.89)}
        verdict = gate.judge(planned, gate.score_premises(planned, [table.get(k, (0.1, 0.8, 0.1)) for k in keys]))
        self.assertEqual(verdict['label'], 'supported')
        alone = [p for p in planned['premises'] if p['unit_index'] == 1]
        verdict = gate.judge({**planned, 'premises': alone}, gate.score_premises({**planned, 'premises': alone},
                                                                                 [(0.05, 0.06, 0.89)]))
        self.assertEqual(verdict['label'], 'not_supported')

    def test_clock_times_keep_units_and_ranges(self):
        self.assertEqual(gate.translation_failures(
            'Thư viện A mở cửa từ 8 giờ đến 17 giờ vào ngày thường.',
            "Library A is open from 8 o'clock to 17 o'clock on weekdays.",
            'Thư viện A mở cửa từ 8 giờ đến 17 giờ vào ngày thường.'), [])


class V464Tests(unittest.TestCase):
    DIAGNOSIS = [{'citation_id': 1, 'title': 'PHẦN 2 / 1.1. Chẩn đoán', 'source': 'Bộ Y tế 2020', 'language': 'vi', 'units': [
        unit(0, 'Tiêu chuẩn chẩn đoán dựa vào 1 trong 4 tiêu chí sau đây:', 'sentence'),
        unit(1, 'c) HbA1c từ 6,5% trở lên (48 mmol/mol).', 'sentence'),
        unit(2, 'Xét nghiệm HbA1c phải được thực hiện bằng phương pháp đã chuẩn hóa theo tiêu chuẩn quốc tế.', 'sentence'),
        unit(3, 'd) BN có triệu chứng kinh điển của tăng glucose huyết.', 'sentence')]}]
    JOINED = ('HbA1c từ 6,5% trở lên (48 mmol/mol), xét nghiệm HbA1c phải được thực hiện bằng phương pháp đã chuẩn hóa '
              'theo tiêu chuẩn quốc tế.')

    def verdict(self, claim, selection, probs=(0.3, 0.5, 0.2)):
        planned = gate.plan_claims(claim, selection)[0]
        return planned, gate.judge(planned, gate.score_premises(planned, [probs] * len(planned['premises'])))

    def test_a_claim_joining_consecutive_sentences_is_their_copy(self):
        planned, verdict = self.verdict(self.JOINED, self.DIAGNOSIS)
        self.assertEqual([p['unit_indices'] for p in planned['premises'] if p['kind'] == 'window'], [[1, 2]])
        self.assertEqual((verdict['label'], verdict['rule'], verdict['supporting_units']),
                         ('supported', 'copied_source_unit', [(1, 1), (1, 2)]))
        _, attributed = self.verdict('Theo Bộ Y tế 2020, ' + self.JOINED[0].lower() + self.JOINED[1:], self.DIAGNOSIS)
        self.assertEqual(attributed['rule'], 'copied_source_unit')

    def test_a_joined_claim_must_keep_every_word_in_source_order(self):
        for claim in (self.JOINED.replace('), xét', ') và xét'),
                      self.JOINED.replace('6,5%', '6,0%'),
                      self.JOINED.replace('phải được', 'không cần'),
                      'Xét nghiệm HbA1c phải được thực hiện bằng phương pháp đã chuẩn hóa theo tiêu chuẩn quốc tế, '
                      'HbA1c từ 6,5% trở lên (48 mmol/mol).',
                      'HbA1c từ 6,5% trở lên (48 mmol/mol), BN có triệu chứng kinh điển của tăng glucose huyết.'):
            _, verdict = self.verdict(claim, self.DIAGNOSIS)
            self.assertNotEqual(verdict.get('rule'), 'copied_source_unit', claim)

    def test_a_bound_table_row_requires_entailment_and_omits_duplicate_caption(self):
        claim = 'HbA1c 9% tương ứng với glucose huyết trung bình 12 mmol/L.'
        planned, verdict = self.verdict(claim, SELECTION, (0.76, 0.14, 0.10))
        self.assertEqual(planned['binding']['status'], 'bound')
        self.assertEqual((verdict['label'], verdict['rule'], verdict['supporting_units']),
                         ('supported', 'bound_row_requires_entailment', [(4, 0)]))
        self.assertEqual(self.verdict(claim, SELECTION, (0.69, 0.06, 0.25))[1]['label'], 'not_supported')
        # A value under the wrong column or a negation the row lacks is blocked whatever NLI says.
        for wrong in ('HbA1c 12% tương ứng với glucose huyết trung bình 9 mmol/L.',
                      'HbA1c 9% không tương ứng với glucose huyết trung bình 12 mmol/L.'):
            _, verdict = self.verdict(wrong, SELECTION, (0.95, 0.03, 0.02))
            self.assertEqual(verdict['label'], 'not_supported', wrong)
        # Bound row premises preserve table footnotes while omitting duplicated caption units.
        table_with_caption = [{'citation_id': 4, 'title': 'Hướng dẫn / Bảng 3: Tương quan HbA1c', 'units': [
            unit(0, 'Bảng 3: Tương quan HbA1c', 'caption'),
            unit(1, 'HbA1c (%): 9 | HbA1c (mmol/mol): 75 | Glucose huyết trung bình (mmol/L): 12'),
            unit(2, '* Giá trị chỉ mang tính tham khảo.', 'note')]}]
        bound_prem = gate.plan_claims(claim, table_with_caption)[0]['premises'][0]['text']
        self.assertEqual(bound_prem.count('Bảng 3: Tương quan HbA1c'), 1)
        self.assertIn('Giá trị chỉ mang tính tham khảo.', bound_prem)

    def test_a_completed_compound_is_read_by_nli(self):
        source = [{'citation_id': 2, 'title': 'PHỤ LỤC 02 / 3. Bảo quản', 'source': 'Bộ Y tế 2020', 'language': 'vi', 'units': [
            unit(0, 'Tốt nhất để ở 2-8 độ C sẽ giữ được tới khi hết hạn.', 'sentence'),
            unit(1, 'Nếu không có tủ lạnh có thể để ở nhiệt phòng dưới 30 độ C cho phép giữ được 1 tháng.', 'sentence'),
            unit(2, 'Nếu để ở nhiệt độ trên 30 độ C sẽ giảm tác dụng.', 'sentence')]}]
        probs = (0.79, 0.15, 0.06)
        _, completed = self.verdict('Nếu không có tủ lạnh, có thể để ở nhiệt độ phòng dưới 30 độ C cho phép giữ được 1 tháng.',
                                    source, probs)
        self.assertEqual((completed['label'], completed['rule'], completed['supporting_units']),
                         ('supported', 'prose_same_language_entailment', [(2, 1)]))
        # The same completion is not accepted when NLI ranks neutral first.
        self.assertEqual(self.verdict('Nếu không có tủ lạnh, có thể để ở nhiệt độ phòng dưới 30 độ C cho phép giữ được '
                                      '1 tháng.', source, (0.3, 0.6, 0.1))[1]['label'], 'not_supported')

    def test_same_content_ignores_particles_and_marks_but_nothing_else(self):
        source = 'Nếu HbA1c đạt mục tiêu thì dùng lại phác đồ trước nhập viện.'
        for same in ('Nếu HbA1c đạt mục tiêu, dùng lại phác đồ trước nhập viện.', 'nếu hba1c đạt mục tiêu thì dùng lại phác đồ trước nhập viện',
                     'Nếu HbA1c đạt mục tiêu thì dùng lại các phác đồ trước việc nhập viện.'):
            self.assertTrue(gate.same_content(source, same), same)
        for different in ('Nếu HbA1c chưa đạt mục tiêu thì dùng lại phác đồ trước nhập viện.',
                          'Nếu HbA1c đạt mục tiêu thì dùng lại phác đồ sau nhập viện.',
                          'Nếu HbA1c đạt mục tiêu thì dùng lại phác đồ.',
                          'Nếu HbA1c đạt mục tiêu thì dùng phác đồ lại trước nhập viện.',
                          'Nếu HbA1c đạt mục tiêu thì dùng lại phác đồ trước khi nhập viện.'):
            self.assertFalse(gate.same_content(source, different), different)
        pair = 'Nếu kali máu < 3,3 mmol/L nên bù dịch và kali.'
        self.assertTrue(gate.same_content(pair, 'Nếu kali máu < 3.3 mmol/L nên bù dịch và kali'))
        self.assertFalse(gate.same_content(pair, 'Nếu kali máu < 3,5 mmol/L nên bù dịch và kali.'))
        self.assertFalse(gate.same_content(pair, 'Nếu kali máu > 3,3 mmol/L nên bù dịch và kali.'))
        self.assertFalse(gate.same_content('Dùng A và B.', 'Dùng A hoặc B.'))
        self.assertFalse(gate.same_content('', ''))
