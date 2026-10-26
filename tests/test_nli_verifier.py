import unittest
import nli_verifier as nli

SELECTION = [{'citation_id': 3, 'title': 'Bảng 5', 'units': [
    {'index': 0, 'text': 'Nhóm: Khỏe | HbA1c: <7,5%', 'score': 0.9, 'reason': 'retrieved'},
    {'index': 1, 'text': '* Mục tiêu cá nhân hóa.', 'score': 0.2, 'reason': 'table_context'}]},
    {'citation_id': 7, 'title': 'Hạ đường huyết', 'units': [
    {'index': 0, 'text': 'Wait 15 minutes and check again.', 'score': 0.5, 'reason': 'retrieved'}]}]


class ClaimTests(unittest.TestCase):
    def test_nested_bullets_inherit_lead_ins(self):
        answer = ('Bảng 5 cho thấy:\n\n- Nhóm khỏe:\n  - HbA1c <7,5%\n  - Glucose 90-130 mg/dL\n\n'
                  'Như vậy hai nhóm có mục tiêu khác nhau.')
        self.assertEqual(nli.claims_from_answer(answer),
                         ['Bảng 5 cho thấy: Nhóm khỏe: HbA1c <7,5%', 'Bảng 5 cho thấy: Nhóm khỏe: Glucose 90-130 mg/dL',
                          'Như vậy hai nhóm có mục tiêu khác nhau.'])

    def test_lead_in_without_items_bold_and_sentences(self):
        self.assertEqual(nli.claims_from_answer('Có, nên ngâm chân nước nóng:'), ['Có, nên ngâm chân nước nóng'])
        self.assertEqual(nli.claims_from_answer('1. **Khô da**: da dễ nứt nẻ hơn bình thường.'),
                         ['Khô da: da dễ nứt nẻ hơn bình thường.'])
        self.assertEqual(len(nli.claims_from_answer('Câu thứ nhất đủ dài ở đây. Câu thứ hai cũng đủ dài.')), 2)
        self.assertEqual(nli.claims_from_answer('Các bước:\n- Ăn 15 gram glucose.\n- Đợi 15 phút rồi đo lại.'),
                         ['Các bước: Ăn 15 gram glucose.', 'Các bước: Đợi 15 phút rồi đo lại.'])


class GateTests(unittest.TestCase):
    def test_judge_thresholds(self):
        supported = nli.judge_claim([{'citation_id': 3, 'probs': [0.9, 0.08, 0.02]},
                                     {'citation_id': 7, 'probs': [0.1, 0.8, 0.1]}])
        self.assertEqual((supported['label'], supported['supporting_citations']), ('supported', [3]))
        self.assertEqual(nli.judge_claim([{'citation_id': 3, 'probs': [0.84, 0.1, 0.06]}])['label'], 'not_supported')
        conflict = nli.judge_claim([{'citation_id': 3, 'probs': [0.95, 0.03, 0.02]},
                                    {'citation_id': 7, 'probs': [0.05, 0.1, 0.85]}])
        self.assertEqual(conflict['label'], 'contradicted')
        self.assertEqual(nli.judge_claim([])['label'], 'not_supported')

    def test_contract_uses_only_gating_probes(self):
        probs = [[0.95, 0.03, 0.02] if p['expected'] == 'supported' else [0.02, 0.08, 0.9] for p in nli.PROBES]
        self.assertTrue(nli.contract_passed(nli.probe_results(probs)))
        probs[-1] = [0.95, 0.03, 0.02]  # diagnostic number-swap probe fails
        self.assertTrue(nli.contract_passed(nli.probe_results(probs)))
        probs[1] = [0.95, 0.03, 0.02]  # gating contradiction probe fails
        self.assertFalse(nli.contract_passed(nli.probe_results(probs)))

    def test_contract_requires_complete_identifiable_finite_results(self):
        import claim_gate as gate
        for module in (nli, gate):
            probs = [[0.95, 0.03, 0.02] if p['expected'] == 'supported' else [0.02, 0.08, 0.9]
                     for p in module.PROBES]
            valid = module.probe_results(probs)
            self.assertTrue(module.contract_passed(valid))
            for partial in ([], probs[:1], probs[:-1], probs + probs[:1]):
                with self.subTest(module=module.__name__, count=len(partial)):
                    self.assertFalse(module.contract_passed(module.probe_results(partial)))
            for malformed in ([0.9], [float('nan'), 0.05, 0.05], [float('inf'), 0, 0],
                              [-0.1, 1.1, 0], [0.9, 0.9, 0.9], None):
                self.assertFalse(module.contract_passed(module.probe_results([malformed] + probs[1:])))
            for altered in (valid[:1], valid[:-1], valid[::-1], [valid[0]] * len(valid),
                            [{**r, 'label': 'unparsed'} for r in valid]):
                self.assertFalse(module.contract_passed(altered))
