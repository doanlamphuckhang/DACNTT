"""Numbers the question states (givens): they never choose a table row, the claim judge's quote need not hold them,
and an agent edit may not drop them from an unconfirmed claim. No rule is added for them; the existing checks take
them as one more argument."""
from copy import deepcopy
import unittest

from dacntt.guardrails.checks import numbers
from dacntt.rag.session import ResearchSession, annotated_display
from dacntt.verification import gate
from dacntt.verification import pipeline as verify
from dacntt.verification.pipeline import ClaimGate, evidence_selection
from test_claim_gate import SELECTION, unit
from test_colab import DOCS, FakeNLI, ProbeJudgeGenerator

TARGETS = [{'citation_id': 1, 'title': 'Hướng dẫn ĐTĐ típ 2 (2020) / Bảng 4: Mục tiêu điều trị', 'units': [
    unit(0, 'Mục tiêu: Glucose huyết tương mao mạch lúc đói, trước ăn | Chỉ số (mmol/L): 4,4-7,2'),
    unit(1, 'Mục tiêu: Glucose huyết tương mao mạch sau ăn 1-2 giờ | Chỉ số (mmol/L): <10,0')]}]
FASTING = 'Glucose huyết tương lúc đói 7,2 mmol/L ở hai lần xét nghiệm đã đủ để chẩn đoán đái tháo đường.'
LDL = 'LDL-cholesterol 3,0 mmol/L vượt ngưỡng chẩn đoán, vì ngưỡng là LDL-cholesterol > 2,58 mmol/L.'
RULE = {'kind': 'unit', 'text': 'Chẩn đoán xác định khi LDL-cholesterol > 2,58 mmol/L.'}


class QuestionGivenTests(unittest.TestCase):
    def test_a_given_never_chooses_a_table_row(self):
        self.assertIn(gate.bind_claim(FASTING, TARGETS)['status'], {'bound', 'unbound', 'conflict'})
        self.assertEqual(gate.bind_claim(FASTING, TARGETS, givens=numbers('7,2'))['status'], 'not_table')
        # A lookup keeps its row: the value it reports is not a given.
        lookup = gate.bind_claim('HbA1c 9% tương ứng với glucose huyết trung bình 12 mmol/L.', SELECTION,
                                 givens=numbers('HbA1c 9%'))
        self.assertEqual((lookup['status'], lookup['rows']), ('bound', [{'citation_id': 4, 'unit_index': 0}]))
        # A conclusion about the user's value is read as prose, not bound to the row of the rule it applies.
        goals = [{'citation_id': 3, 'title': 'Hướng dẫn ĐTĐ típ 2 (2020) / Bảng 4: Mục tiêu điều trị', 'units': [
            unit(0, 'Mục tiêu: HbA1c | Chỉ số: < 7% (53mmol/mol)')]},
            {'citation_id': 6, 'title': 'Hướng dẫn ĐTĐ típ 2 (2020) / Bảng 3: Tương quan HbA1c và glucose', 'units': [
                unit(0, 'HbA1c (%): 7 | HbA1c (mmol/mol): 53 | Glucose huyết trung bình (mmol/L): 8')]}]
        conclusion = 'HbA1c 8% chưa đạt mục tiêu chung, vì mục tiêu chung là HbA1c < 7% (53 mmol/mol).'
        self.assertNotEqual(gate.bind_claim(conclusion, goals)['status'], 'not_table')
        self.assertEqual(gate.bind_claim(conclusion, goals, givens=numbers('HbA1c 8%'))['status'], 'not_table')

    def test_plans_keep_the_givens_each_claim_states(self):
        selection = evidence_selection(DOCS)
        planned = gate.plan_claims('LDL-cholesterol 3,0 mmol/L vượt ngưỡng [1]. HbA1c phản ánh 3 tháng [1].', selection,
                                   'LDL-cholesterol 3,0 mmol/L có vượt ngưỡng không?')
        self.assertEqual([p['givens'] for p in planned], [sorted(numbers('3,0')), sorted(numbers('3,0'))])
        self.assertEqual(gate.plan_claims('Xét nghiệm HbA1c không cần nhịn ăn [1].', selection, 'Có cần nhịn ăn?')[0]['givens'],
                         [])

    def test_a_quote_may_lack_only_the_question_values(self):
        self.assertIn('number_not_in_premise', gate.premise_flags(LDL, RULE))
        self.assertNotIn('number_not_in_premise', gate.premise_flags(LDL, RULE, givens=numbers('3,0')))
        # A number the question does not give must still be in the quote.
        extra = LDL + ' Cholesterol máu > 5,2 mmol/L.'
        self.assertIn('number_not_in_premise', gate.premise_flags(extra, RULE, givens=numbers('3,0')))

    def test_the_judge_reads_a_claim_that_lacks_only_question_values(self):
        verdict = {'label': 'not_supported', 'reason': 'claim_inconsistent_with_source', 'path': 'direct',
                   'blocked_by': ['number_not_in_premise'], 'supporting_citations': [], 'supporting_units': []}
        claim = {'claim': LDL, 'hypothesis': LDL, 'binding': {'status': 'not_table'}, 'premises': [RULE],
                 'givens': sorted(numbers('3,0'))}
        self.assertEqual(ClaimGate._judgeable(claim, verdict, True), 'confirm')
        # Only a judge that passed the value-vs-threshold probes reads such a claim.
        self.assertIsNone(ClaimGate._judgeable(claim, verdict, False))
        self.assertIsNone(ClaimGate._judgeable({**claim, 'givens': []}, verdict, True))
        # A passage that holds a given by chance does not keep the judge away. A prose claim in conflict is only ever
        # disputed (down to unconfirmed), never confirmed, givens or not.
        self.assertEqual(ClaimGate._judgeable(claim, {**verdict, 'blocked_by': ['unit_mismatch']}, True), 'confirm')
        differs = {'citation_id': 1, 'kind': 'unit', 'unit_index': 0, 'relation': 'differs', 'flags': []}
        self.assertEqual(ClaimGate._judgeable(claim, {**verdict, 'nearest': differs}, True), 'dispute')

    def test_an_edit_may_not_drop_the_givens_of_an_unconfirmed_claim(self):
        session = ResearchSession.__new__(ResearchSession)
        doc = evidence_selection(DOCS)[0]
        source = doc['units'][0]
        labels = {'S1': (DOCS[0], source)}
        edit = {'action': 'quote', 'sources': ['S1'], 'text': source['text'], 'lead': ''}
        claim = {'claim': 'HbA1c 8% chưa đạt mục tiêu chung.', 'givens': ['8'], 'status': 'unconfirmed'}
        plan = session._apply_revision_edits({'Y1': edit}, [], {'Y1': 0}, labels, [claim], deepcopy(DOCS), [], {}, [],
                                             [])
        self.assertEqual([r['reason'] for r in plan['refused']], ['drops_question_values'])
        self.assertFalse(plan['replacements'])
        # A claim in conflict may still be replaced by the source sentence.
        plan = session._apply_revision_edits({'Y1': edit}, [], {'Y1': 0}, labels, [{**claim, 'status': 'conflict'}],
                                             deepcopy(DOCS), [], {}, [], [])
        self.assertEqual((plan['refused'], list(plan['replacements'])), ([], [0]))

    def test_identifiers_of_the_question_are_no_givens(self):
        """"típ 2" and the numbers a source heading names the same way ("Bảng 3", "Bộ Y tế 2020") name things."""
        selection = evidence_selection([{**DOCS[0], 'source_label': 'Bộ Y tế 2020',
                                         'title': 'Hướng dẫn ĐTĐ típ 2 (2020) / Bảng 3: Tương quan HbA1c'}])
        question = 'Theo Bảng 3 Bộ Y tế 2020, người bệnh ĐTĐ típ 2 có HbA1c 9% tương ứng glucose bao nhiêu?'
        planned = gate.plan_claims('HbA1c 9% tương ứng với glucose trung bình 12 mmol/L [1].', selection, question)
        self.assertEqual(planned[0]['givens'], ['9'])
        # A heading the selection does not hold names nothing: its number stays a value of the question.
        other = gate.plan_claims('Bảng 7 ghi HbA1c 9% [1].', selection, 'Theo Bảng 7, HbA1c 9% là gì?')
        self.assertEqual(other[0]['givens'], ['7', '9'])


class RestatedValueTests(unittest.TestCase):
    """The draft check finds the question's values in no passage; they count once every claim stating them passed."""

    RULE = ('a) Người trưởng thành ở bất kỳ tuổi nào có thừa cân hoặc béo phì (BMI ≥ 23 kg/m2) và có kèm một trong '
            'số các yếu tố nguy cơ sau: - Có người thân đời thứ nhất (bố mẹ, anh chị em ruột, con đẻ) bị ĐTĐ')
    QUESTION = 'Người 40 tuổi, BMI 24 kg/m2, có bố bị đái tháo đường thì có nên xét nghiệm tầm soát không?'
    CLAIM = 'Người 40 tuổi, BMI 24 kg/m2, có bố bị đái tháo đường thuộc nhóm nên xét nghiệm tầm soát đái tháo đường.'

    def outcome(self, answers, review=True):
        docs = [{**DOCS[0], 'title': '1.2. Khuyến cáo làm xét nghiệm tầm soát', 'text': self.RULE}]
        selection = evidence_selection(docs)
        found = ClaimGate(FakeNLI())
        found.attach_judge(verify.GeneratorJudge(ProbeJudgeGenerator(answers)))
        return found.verify(self.QUESTION, self.QUESTION, self.CLAIM + ' [1]', True, selection, review), selection, docs

    def test_a_restated_value_counts_once_its_claims_pass(self):
        passed, selection, docs = self.outcome({self.CLAIM: ('supported', 1, self.RULE)})
        self.assertEqual([c['status'] for c in passed['claims']], ['supported'])
        self.assertEqual((passed['check']['reasons'], passed['check']['question_values']), ([], ['24', '40']))
        self.assertEqual((passed['state'], annotated_display(passed, selection, docs)['state']),
                         ('verified_answer', 'verified_answer'))
        # The strict display plans such a draft too, and shows it once its claims pass.
        self.assertEqual(self.outcome({self.CLAIM: ('supported', 1, self.RULE)},
                                      review=False)[0]['state'], 'verified_answer')
        # A claim left unconfirmed keeps the value unaccounted for, and the whole draft flagged.
        failed, selection, docs = self.outcome({})
        self.assertEqual([c['status'] for c in failed['claims']], ['unconfirmed'])
        self.assertEqual(failed['check']['reasons'], ['number_not_in_evidence'])
        self.assertEqual(annotated_display(failed, selection, docs)['state'], 'flagged_answer')

    def test_the_explanation_of_an_unconfirmed_claim_leaves_out_the_question_values(self):
        failed = self.outcome({})[0]['claims'][0]
        self.assertEqual(failed['status'], 'unconfirmed')
        self.assertNotIn('number_not_in_premise', failed['nearest']['differences'])
        self.assertEqual(failed['givens'], ['24', '40'])


if __name__ == '__main__':
    unittest.main()
