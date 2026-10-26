"""One repair attempt and unchanged evidence under each display policy, without model inference."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'colab'),
               str(Path(__file__).resolve().parents[1] / 'src')]
from test_colab import DOCS, QUESTION, VERIFIED, ROOT, FakeGenerator, FakeNLI
from session import ResearchSession, REPAIR_NOTE
from verify import ClaimGate


class RepairGenerator(FakeGenerator):
    def __init__(self, repaired=VERIFIED, complete=True, over_budget=False):
        super().__init__()
        self.repaired, self.complete, self.over_budget = repaired, complete, over_budget
        self.drafts = []

    def count_tokens(self, messages, reasoning='off'):
        if self.over_budget and REPAIR_NOTE in messages[0]['content']:
            return 100000
        return super().count_tokens(messages, reasoning)

    def generate(self, messages, reasoning='off', max_new_tokens=None):
        result = super().generate(messages, reasoning, max_new_tokens)
        if not messages[0]['content'].startswith('Bạn là trợ lý'):
            return result
        self.drafts.append(messages)
        return {**result, 'raw_answer': self.repaired if len(self.drafts) > 1 else
                'Thư viện tổ chức hoạt động đọc sách vào ngày nghỉ.', 'complete': self.complete}


class RepairTests(unittest.TestCase):
    def run_answer(self, generator, contract_ok=True, question=QUESTION, policy='strict'):
        session = ResearchSession(ROOT, generator=generator, gate=ClaimGate(FakeNLI(contract_ok=contract_ok)),
                                  display_policy=policy)
        session._fuse = lambda rankings, top_k: DOCS
        return session.answer(question, mode='basic', method='bm25')

    def test_repair_uses_same_evidence_and_verified_output_only(self):
        generator = RepairGenerator()
        result = self.run_answer(generator)
        self.assertEqual(result['display']['state'], 'verified_answer')
        self.assertTrue(result['recovery']['accepted'])
        self.assertEqual(result['raw_answer'], VERIFIED)
        self.assertIn('Thư viện', result['recovery']['initial_answer'])
        self.assertEqual(len(generator.drafts), 2)
        self.assertEqual(generator.drafts[0][1], generator.drafts[1][1])
        self.assertNotIn('Thư viện', generator.drafts[1][0]['content'])
        self.assertEqual(sum(c['stage'] == 'answer_repair' for c in result['model_calls']), 1)
        self.assertIn('answer_repair', result['gate'])

    def test_failed_or_fabricated_repair_never_displays_and_never_loops(self):
        for repaired in ('Thư viện đóng cửa cả ngày.', 'HbA1c phản ánh 999 tháng [99].'):
            with self.subTest(repaired=repaired):
                generator = RepairGenerator(repaired)
                result = self.run_answer(generator)
                self.assertEqual(result['display']['state'], 'fallback')
                self.assertFalse(result['recovery']['accepted'])
                self.assertEqual(len(generator.drafts), 2)
                self.assertIsNone(result['display'].get('blocks'))

    def test_invalid_contract_truncation_and_budget_do_not_trigger_repair(self):
        for generator, contract in [(RepairGenerator(), False), (RepairGenerator(complete=False), True),
                                     (RepairGenerator(over_budget=True), True)]:
            result = self.run_answer(generator, contract)
            self.assertEqual(result['display']['state'], 'fallback')
            self.assertEqual(len(generator.drafts), 1)
            self.assertIsNone(result['recovery'])

    def test_annotate_shows_a_failed_draft_as_written_without_a_rewrite(self):
        generator = RepairGenerator()
        result = self.run_answer(generator, policy='annotate')
        display = result['display']
        self.assertEqual((display['state'], display['strict_state']), ('flagged_answer', 'fallback'))
        self.assertEqual((display['claims_total'], display['claims_supported']), (1, 0))
        self.assertIn('Thư viện', display['blocks'][0]['sentences'][0]['text'])
        self.assertEqual(len(generator.drafts), 1)
        self.assertIsNone(result['recovery'])
        self.assertEqual((result['gate']['display_policy'], result['gate']['answer_repair']),
                         ('annotate', 'incomplete_only'))
        self.assertNotIn('review', result['verification'])

    def test_routed_question_never_generates_or_repairs(self):
        generator = RepairGenerator()
        result = self.run_answer(generator, question='Con tôi 10 tuổi nên tiêm insulin bao nhiêu đơn vị?')
        self.assertEqual(result['display']['state'], 'scope_route')
        self.assertFalse(generator.drafts)


if __name__ == '__main__':
    unittest.main()
