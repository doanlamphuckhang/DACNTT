"""Regressions from the gate v4.9.2 demo session and main run, fixed in v4.9.3; no model inference."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'src'),
               str(Path(__file__).resolve().parents[1] / 'colab')]
import claim_gate as gate
from verify import ClaimGate

MOH = 'Bộ Y tế 2020, Hướng dẫn chẩn đoán và điều trị ĐTĐ típ 2'


def unit(index, text, kind='sentence'):
    return {'index': index, 'kind': kind, 'text': text}


class ContractionTests(unittest.TestCase):
    """NIDDK writes "don’t" with a typographic apostrophe; the word splitter read "don" and "t"."""

    def test_contractions_read_as_not(self):
        for text in ("don't drink orange juice", 'don’t drink orange juice', 'Do not drink orange juice'):
            self.assertEqual(gate.negation_words(text), {'not'}, text)
        self.assertEqual(gate.negation_words('You can’t and won’t'), {'not'})
        self.assertIn('do', gate.tokens('don’t drink'))
        # H2D-006: "cannot use glucose" against NIDDK's "can’t use glucose" is the same polarity.
        self.assertFalse(gate.polarity_flipped('the body cannot use glucose as an energy source',
                                               'it can’t use glucose as a source of energy'))
        self.assertEqual(gate.negation_words('It cannot be used.'), {'not'})

    def test_a_contraction_is_not_a_flipped_phrase(self):
        claim = 'If the patient has kidney disease, do not drink orange juice because it contains a lot of potassium.'
        source = 'If you have kidney disease, don’t drink orange juice, which has a lot of potassium.'
        self.assertFalse(gate.polarity_flipped(claim, source))
        self.assertTrue(gate.polarity_flipped('Drink orange juice if you have kidney disease.', source))


class EquivalentUnitTests(unittest.TestCase):
    """Bộ Y tế: "<3,9 mmol/L hay 70mg/dL" was read as "70 exactly"."""

    MOH_LINE = ('c) Điều trị cơn hạ đường huyết cho người bệnh tỉnh táo, tự uống được (Glucose huyết <3,9 mmol/L hay '
                '70mg/dL) bằng 15-20g glucose pha nước uống')

    def test_a_value_in_another_unit_keeps_its_comparison(self):
        self.assertEqual(gate.relations(self.MOH_LINE)['70'], frozenset({'lt'}))
        self.assertEqual(gate.relations('<7,0 mmol/L (126 mg/dL)')['126'], frozenset({'lt'}))
        claim = 'Nếu đường huyết nhỏ hơn 70 mg/dL, ăn hoặc uống ngay 15 đến 20 gram glucose.'
        self.assertEqual(gate.relation_conflicts(claim, self.MOH_LINE), [])

    def test_a_second_value_in_the_same_unit_is_not_restated(self):
        self.assertEqual(gate.relations('HbA1c dưới 7% hoặc 8%')['8'], frozenset({'eq'}))
        self.assertEqual(gate.relations('HbA1c < 7%, glucose 130 mg/dL')['130'], frozenset({'eq'}))


class BodyWeightUnitTests(unittest.TestCase):
    """B3 TST-015: "0,8 g/kg cân nặng/ngày" against "0,8 g/kg/ngày" was a unit mismatch."""

    def test_body_weight_words_do_not_change_the_unit(self):
        self.assertEqual(gate.quantities('0,8 g/kg cân nặng/ngày'), gate.quantities('0,8 g/kg/ngày'))
        self.assertEqual(gate.quantities('0.8 g/kg of body weight per day')['0.8'], frozenset({'g/kg/day'}))
        self.assertEqual(gate.unit_conflicts('protein 0,8 g/kg/ngày', 'KDIGO đề xuất 0,8 g/kg cân nặng/ngày'), [])
        self.assertEqual(gate.unit_conflicts('protein 0,8 g/ngày', 'protein 0,8 g/kg cân nặng/ngày'), ['0.8'])


class ProseRunTests(unittest.TestCase):
    """A claim joining a list item to the next sentence was bound to a table holding the same numbers."""

    CLAIM = ('BN ĐTĐ típ 2 điều trị insulin thông thường, tiêm 2 – 3 mũi/ngày: đo 3 lần/ngày vào trước 3 bữa ăn, '
             'đo thêm 1-2 lần/tuần vào lúc đi ngủ.')

    def selection(self, guide_units):
        table = {'citation_id': 1, 'source': MOH, 'title': 'Bảng 9. Tần suất tự theo dõi', 'language': 'vi', 'units': [
            unit(0, 'Đối tượng BN: ĐTĐ típ 2 tiêm 2 mũi insulin hỗn hợp/ngày | Tần xuất đo chính: 3 lần/ngày, trước 3 '
                    'bữa ăn. Đo lúc đi ngủ 1-2 lần/ tuần', 'table_row')]}
        guide = {'citation_id': 5, 'source': MOH, 'title': 'Theo dõi đường huyết', 'language': 'vi', 'units': guide_units}
        return [table, guide]

    def test_consecutive_sentences_holding_the_numbers_make_the_claim_prose(self):
        selection = self.selection([
            unit(2, '• Đang điều trị insulin tích cực, nhiều mũi: Đo 4 lần/ngày, trước 3 bữa ăn và lúc đi ngủ'),
            unit(3, '• Điều trị insulin thông thường, tiêm 2 – 3 mũi/ngày: đo 3 lần/ngày vào trước 3 bữa ăn.'),
            unit(4, 'Đo thêm 1-2 lần/ tuần vào lúc đi ngủ')])
        planned = gate.plan_claim(self.CLAIM, self.CLAIM, selection)
        self.assertEqual((planned['binding']['status'], planned['binding']['reason']), ('not_table', 'numbers_in_prose_run'))
        runs = [p for p in planned['premises'] if p['kind'] == 'window']
        self.assertEqual([(p['citation_id'], p['unit_indices']) for p in runs], [(5, [3, 4])])
        self.assertEqual(gate.premise_flags(self.CLAIM, runs[0]), [])

    def test_unrelated_sentences_holding_the_numbers_are_no_run(self):
        selection = self.selection([unit(3, 'Tái khám sau 2 – 3 tháng.'), unit(4, 'Uống 1-2 lít nước mỗi ngày, 3 bữa.')])
        self.assertEqual(gate.bind_claim(self.CLAIM, selection)['status'], 'unbound')


class NliConflictTests(unittest.TestCase):
    """B3: every conflict labelled from the Vietnamese NLI contradiction alone was a false alarm."""

    def test_an_nli_contradiction_alone_leaves_the_claim_unconfirmed(self):
        planned = {'claim': 'Không nên phối hợp ức chế men chuyển với ức chế thụ thể.', 'language': 'vi',
                   'binding': {'status': 'not_table'}, 'premises': [{'text': 'x'}]}
        planned['hypothesis'] = planned['claim']
        scored = [{'citation_id': 2, 'kind': 'unit', 'unit_index': 0, 'probs': [0.03, 0.03, 0.94], 'flags': []}]
        verdict = ClaimGate._verdict(planned, scored, 'direct')
        self.assertEqual((verdict['label'], verdict['reason'], verdict['nli_contradiction']),
                         ('not_supported', 'claim_not_verified', 0.94))
        self.assertEqual(gate.review_status(planned, verdict), 'unconfirmed')
        # It goes on to the English evidence, as any other unconfirmed Vietnamese claim does.
        self.assertTrue(ClaimGate._needs_translation(planned, verdict))

    def test_a_deterministic_difference_is_still_a_conflict(self):
        planned = {'claim': 'HbA1c dưới 8%.', 'hypothesis': 'HbA1c dưới 8%.', 'language': 'vi',
                   'binding': {'status': 'not_table'}, 'premises': [{'text': 'HbA1c dưới 7%.'}]}
        scored = [{'citation_id': 2, 'kind': 'unit', 'unit_index': 0, 'probs': [0.1, 0.8, 0.1],
                   'flags': ['comparator_mismatch']}]
        verdict = ClaimGate._verdict(planned, scored, 'direct')
        self.assertEqual(gate.review_status(planned, verdict), 'conflict')

    def test_a_verdict_on_a_proposition_still_reads_nli(self):
        planned = {'claim': 'Đúng.', 'hypothesis': 'Metformin gây hạ đường huyết.', 'language': 'vi',
                   'binding': {'status': 'verdict', 'asserts': 'true'}, 'premises': [{'text': 'x'}]}
        scored = [{'citation_id': 2, 'kind': 'unit', 'unit_index': 0, 'probs': [0.03, 0.03, 0.94], 'flags': []}]
        self.assertEqual(gate.judge(planned, scored)['label'], 'contradicted')


if __name__ == '__main__':
    unittest.main()
