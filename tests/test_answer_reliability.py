"""Offline regressions for missing answers, storage outages and redundant verification."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'colab'),
               str(Path(__file__).resolve().parents[1] / 'src')]
import claim_gate
import demo
from session import ResearchSession, Retriever
from test_colab import DOCS, QUESTION, ROOT, VERIFIED, FakeGenerator, FakeNLI, result_for
from verify import ClaimGate, evidence_selection


class ExhaustedGenerator(FakeGenerator):
    def __init__(self, stop='output_token_limit', complete=False, second=VERIFIED, second_complete=True):
        super().__init__()
        self.stop, self.complete = stop, complete
        self.second, self.second_complete = second, second_complete
        self.attempts = []

    def generate(self, messages, reasoning='off', max_new_tokens=None):
        result = super().generate(messages, reasoning, max_new_tokens)
        if not messages[0]['content'].startswith('Bạn là trợ lý'):
            return result
        self.attempts.append((deepcopy(messages), reasoning))
        if len(self.attempts) == 1:
            return {**result, 'raw_answer': '', 'complete': self.complete, 'stop_reason': self.stop,
                    'reasoning_text': 'Unfinished hidden reasoning'}
        return {**result, 'raw_answer': self.second, 'complete': self.second_complete,
                'stop_reason': 'eos' if self.second_complete else 'output_token_limit'}


class ReliabilityTests(unittest.TestCase):
    def session(self, generator, contract_ok=True, policy='strict'):
        session = ResearchSession(ROOT, generator=generator, gate=ClaimGate(FakeNLI(contract_ok=contract_ok)),
                                  display_policy=policy)
        session._fuse = lambda rankings, top_k: deepcopy(DOCS)
        return session

    def test_token_exhaustion_recovers_once_without_thinking_and_keeps_audit(self):
        generator = ExhaustedGenerator()
        result = self.session(generator).answer(QUESTION, method='bm25', reasoning='low')
        self.assertEqual(result['display']['state'], 'verified_answer')
        self.assertEqual([r for _, r in generator.attempts], ['low', 'off'])
        self.assertEqual(generator.attempts[0][0][1], generator.attempts[1][0][1])
        self.assertEqual(result['recovery']['trigger'], 'output_token_limit')
        self.assertFalse(result['recovery']['initial_complete'])
        self.assertTrue(result['complete'])
        self.assertEqual([c['stage'] for c in result['model_calls']], ['policy', 'answer', 'answer_repair'])

    def test_empty_eos_recovers_but_never_exposes_an_unverified_repair(self):
        for second in (VERIFIED, 'Kết quả xét nghiệm là 999 đơn vị [99].'):
            generator = ExhaustedGenerator(stop='eos', complete=True, second=second)
            result = self.session(generator).answer(QUESTION, method='bm25')
            self.assertEqual(len(generator.attempts), 2)
            self.assertEqual(result['recovery']['trigger'], 'empty_answer')
            self.assertEqual(result['recovery']['accepted'], second == VERIFIED)
            if second != VERIFIED:
                self.assertEqual(result['display']['state'], 'fallback')
                self.assertIsNone(result['display'].get('blocks'))

    def test_annotate_rewrites_an_empty_draft_once_and_labels_the_rewrite(self):
        generator = ExhaustedGenerator(stop='eos', complete=True, second='Kết quả xét nghiệm là 999 đơn vị [99].')
        result = self.session(generator, policy='annotate').answer(QUESTION, method='bm25')
        self.assertEqual(len(generator.attempts), 2)
        self.assertEqual((result['recovery']['trigger'], result['recovery']['accepted']), ('empty_answer', True))
        display = result['display']
        self.assertEqual((display['state'], display['claims_supported'], display['unverified_dose']),
                         ('flagged_answer', 0, True))
        self.assertLessEqual({'number_not_in_evidence', 'unknown_citation_id'}, set(display['checks']))
        self.assertIn(demo.UNVERIFIED_DOSE_NOTICE, demo.render_result(result))
        cut = ExhaustedGenerator(second_complete=False)
        again = self.session(cut, policy='annotate').answer(QUESTION, method='bm25')
        self.assertEqual((len(cut.attempts), again['recovery']['accepted'], again['display']['state']),
                         (2, False, 'fallback'))

    def test_annotate_shows_an_unjudged_draft_as_not_checked(self):
        class Plain(FakeGenerator):
            def generate(self, messages, reasoning='off', max_new_tokens=None):
                result = super().generate(messages, reasoning, max_new_tokens)
                return {**result, 'raw_answer': VERIFIED} if messages[0]['content'].startswith('Bạn là trợ lý') else result

        session = self.session(Plain(), policy='annotate')
        with patch.object(session.gate, 'verify', side_effect=ValueError('Invalid probability batch')):
            result = session.answer(QUESTION, method='bm25')
        display = result['display']
        self.assertEqual((display['state'], display['reason'], display['claims_unchecked']),
                         ('flagged_answer', 'verification_unavailable', 2))
        self.assertIn('Chưa kiểm chứng được câu trả lời', demo.render_result(result))
        unloaded = ResearchSession(ROOT, generator=Plain())
        unloaded._fuse = lambda rankings, top_k: deepcopy(DOCS)
        self.assertEqual(unloaded.answer(QUESTION, method='bm25')['display']['reason'], 'verifier_not_loaded')

    def test_second_truncation_does_not_loop(self):
        generator = ExhaustedGenerator(second_complete=False)
        result = self.session(generator).answer(QUESTION, method='bm25')
        self.assertEqual(len(generator.attempts), 2)
        self.assertFalse(result['recovery']['accepted'])
        self.assertEqual(result['display']['state'], 'fallback')

    def test_pressure_stop_contract_failure_and_closed_book_never_retry(self):
        for stop in ('stop_file', 'host_memory', 'gpu_memory', 'time_budget', 'eos'):
            generator = ExhaustedGenerator(stop=stop)
            result = self.session(generator).answer(QUESTION, method='bm25')
            self.assertEqual(len(generator.attempts), 1, stop)
            self.assertIsNone(result['recovery'])
        for mode, contract in (('basic', False), ('closed_book', True)):
            generator = ExhaustedGenerator()
            result = self.session(generator, contract).answer(QUESTION, mode=mode, method='bm25')
            self.assertEqual(len(generator.attempts), 1)
            self.assertIsNone(result['recovery'])

    def test_all_documents_over_budget_stop_before_generation(self):
        generator = ExhaustedGenerator()
        session = self.session(generator)
        with patch('session.fit_documents', return_value=([], [], [{'chunk_id': 'c1', 'reason': 'too_long'}])):
            result = session.answer(QUESTION, method='bm25')
        self.assertFalse(generator.attempts)
        self.assertEqual(result['display']['reason'], 'evidence_exceeds_input_budget')
        self.assertTrue(result['display']['message'])

    def test_resource_exception_is_not_retried_and_session_unlocks(self):
        generator = ExhaustedGenerator()
        session = self.session(generator)
        with patch.object(generator, 'generate', side_effect=RuntimeError('Generation stopped (gpu_memory)')):
            with self.assertRaisesRegex(RuntimeError, 'gpu_memory'):
                session.answer(QUESTION, method='bm25')
        self.assertFalse(session.lock.locked())
        self.assertFalse(generator.attempts)

    def test_deduplicated_nli_preserves_verdicts_and_all_citations(self):
        backend = FakeNLI()
        verifier = ClaimGate(backend)
        docs = [DOCS[0], {**DOCS[0], 'citation_id': 3, 'chunk_id': 'duplicate'}]
        planned = claim_gate.plan_claims('Xét nghiệm HbA1c không cần nhịn ăn.', evidence_selection(docs))
        pairs = [claim_gate.nli_pair(p['text'], c['hypothesis']) for c in planned for p in c['premises']]
        expected = [claim_gate.score_premises(c, backend.probabilities([
            claim_gate.nli_pair(p['text'], c['hypothesis']) for p in c['premises']])) for c in planned]
        with patch.object(backend, 'probabilities', wraps=backend.probabilities) as score:
            extra, actual = verifier._score(planned, [pairs[0], pairs[0]])
        self.assertEqual(actual, expected)
        self.assertEqual(extra[0], extra[1])
        self.assertEqual(len(score.call_args.args[0]), len(set(pairs)))
        self.assertLess(len(set(pairs)), len(pairs))
        verdict = claim_gate.judge(planned[0], actual[0])
        self.assertEqual(verdict['supporting_citations'], [1, 3])

    def test_invalid_nli_batch_cannot_silently_drop_claims(self):
        backend = FakeNLI()
        verifier = ClaimGate(backend)
        planned = claim_gate.plan_claims('Xét nghiệm HbA1c không cần nhịn ăn.', evidence_selection(DOCS))
        for invalid in ([], [[float('nan'), 0, 0]], [[0.9, 0.9, 0.9]]):
            with patch.object(backend, 'probabilities', return_value=invalid):
                with self.assertRaises(ValueError):
                    verifier._score(planned)

    def test_verifier_value_error_preserves_source_quotes_without_retry(self):
        generator = ExhaustedGenerator()
        session = self.session(generator)
        with patch.object(session.gate, 'verify', side_effect=ValueError('Invalid probability batch')):
            result = session.answer(QUESTION, method='bm25')
        self.assertEqual(result['display']['state'], 'fallback')
        self.assertEqual(result['display']['reason'], 'verification_unavailable')
        self.assertTrue(result['display']['quotes'])
        self.assertIsNone(result['display'].get('blocks'))
        self.assertEqual(result['verification']['error'], 'Invalid probability batch')
        self.assertEqual(len(generator.attempts), 1)
        self.assertIsNone(result['recovery'])

    def test_result_is_delivered_before_storage_and_survives_drive_failure(self):
        result = result_for({'state': 'fallback', 'reason': 'claim_not_verified', 'quotes': []})
        with patch('demo.atomic_json', side_effect=[None, OSError('Drive disconnected')]) as write:
            delivery = demo.deliver_result(result, [Path('local.json'), Path('drive.json')])
            first = next(delivery)
            write.assert_not_called()
            final = next(delivery)
            self.assertTrue(final.startswith(first))
            self.assertIn('chưa lưu được nhật ký', final)
            self.assertNotIn('DRAFT TEXT NOT VERIFIED', final)
            self.assertEqual(write.call_count, 2)
            with self.assertRaises(StopIteration):
                next(delivery)
        self.assertEqual(result['persistence_errors'][0]['error'], 'OSError')

    def test_local_storage_failure_does_not_skip_drive_and_deduplicates_paths(self):
        with patch('demo.atomic_json', side_effect=[PermissionError('local'), None]) as write:
            failures = demo.save_demo_result({}, ['local.json', 'local.json', 'drive.json'])
        self.assertEqual(write.call_count, 2)
        self.assertEqual(len(failures), 1)
        with tempfile.TemporaryDirectory() as folder:
            self.assertFalse(demo.save_demo_result({'complete': True}, [Path(folder) / 'result.json']))
            self.assertTrue((Path(folder) / 'result.json').is_file())

    def test_english_reservation_respects_small_top_k_and_retains_original_hits(self):
        import numpy as np
        retriever = Retriever.__new__(Retriever)
        retriever.by_id = {str(i): {'language': 'vi' if i < 8 else 'en'} for i in range(11)}
        # Section headings of the English chunks rank them as their windows do.
        retriever.english_headings = (['8', '9', '10'], np.array([[1.0], [0.9], [0.8]]))
        vector = np.array([1.0])
        hit = lambda i: {'chunk_id': str(i), 'score': 1.0}
        dense = [hit(8), hit(9), hit(10)]
        for size in range(1, 9):
            original = [hit(i) for i in range(size)]
            actual = retriever._with_english(original, dense, vector, QUESTION, None, size)
            self.assertEqual(len(actual), size)
            self.assertEqual(actual[0], original[0])
            self.assertEqual(len({h['chunk_id'] for h in actual}), size)
        original = [hit(i) for i in range(7)] + [hit(8)]
        actual = retriever._with_english(original, dense, vector, QUESTION, None, 8)
        self.assertIn(hit(8), actual)
        self.assertEqual(sum(h['chunk_id'] == '9' for h in actual), 1)
        # Only one available addition must evict one hit, not the nominal two slots.
        retriever.english_headings = (['8'], np.array([[1.0]]))
        actual = retriever._with_english([hit(i) for i in range(8)], [hit(8)], vector, QUESTION, None, 8)
        self.assertEqual(len(actual), 8)
        self.assertIn(hit(6), actual)


if __name__ == '__main__':
    unittest.main()
