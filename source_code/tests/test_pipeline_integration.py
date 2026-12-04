"""Integration tests for answer reliability, repair, English evidence, and rubric judging."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from dacntt.verification import gate as claim_gate
from colab.runtime import demo
from dacntt.rag.session import ResearchSession, Retriever
from test_colab import DOCS, QUESTION, ROOT, VERIFIED, FakeGenerator, FakeNLI, result_for
from dacntt.verification.pipeline import ClaimGate, evidence_selection
from dacntt.rag.session import REPAIR_NOTE
import json
from dacntt.core import make_messages
from test_colab import (CLAIM_VI, TRANSLATION_PROBES,
                        FakeTranslator)
from dacntt.verification.pipeline import GeneratorTranslator
import contextlib
import io
from colab.benchmark import benchmark
from dacntt.evaluation import benchmark_metrics as bm
from dacntt.core import Checkpoints
from colab.benchmark.evaluate import measurement_validity, run_rag_evaluation
from colab.runtime import runtime
from test_colab import (TRANSLATIONS, FakeEncoder, LooseGenerator)
from dacntt.verification.pipeline import TRANSLATION_CONTROLS


# Answer reliability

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

    def test_full_trace_keeps_every_call_and_judged_draft_in_order(self):
        session = ResearchSession(ROOT, generator=ExhaustedGenerator(), gate=ClaimGate(FakeNLI()),
                                  display_policy='annotate', full_trace=True)
        session._fuse = lambda rankings, top_k: deepcopy(DOCS)
        result = session.answer(QUESTION, method='bm25', reasoning='low')
        events = result['agent_trace']
        calls = [e for e in events if e['kind'] == 'model_call']
        self.assertEqual([c['stage'] for c in calls], ['policy', 'answer', 'answer_repair'])
        self.assertEqual(calls[1]['reasoning_text'], 'Unfinished hidden reasoning')
        self.assertTrue(all(c['messages'] and 'output' in c for c in calls))
        # Each call record names the event that holds its input and output.
        self.assertEqual([c['call'] for c in result['model_calls']],
                         [n for n, e in enumerate(events, 1) if e['kind'] == 'model_call'])
        checks = [e for e in events if e['kind'] == 'verification']
        self.assertEqual([c['answer'] for c in checks], ['', VERIFIED])
        self.assertEqual(checks[1]['claims'][0]['status'], 'supported')
        steps = [result['trace'][e['trace_index']]['stage'] for e in events if e['kind'] == 'step']
        self.assertEqual(steps[0], 'policy')
        self.assertIn('repair', steps)
        html = demo.render_result(result)
        self.assertIn('Quá trình làm việc của agent', html)
        self.assertIn('Unfinished hidden reasoning', html)
        document = demo.process_markdown(result)
        for text in ('# Hồ sơ xử lý câu hỏi', 'Unfinished hidden reasoning', 'Viết lại bản nháp bị cắt ngắn',
                     '## Phụ lục: đầu vào đầy đủ của từng lần gọi mô hình', 'Lần gọi 3'):
            self.assertIn(text, document)
        with tempfile.TemporaryDirectory() as folder:
            self.assertFalse(demo.save_demo_result(result, [Path(folder) / 'q.json']))
            self.assertIn('Unfinished hidden reasoning', (Path(folder) / 'q.md').read_text(encoding='utf-8'))
        # Without full_trace (the benchmark) nothing changes in the record.
        plain = self.session(ExhaustedGenerator()).answer(QUESTION, method='bm25', reasoning='low')
        self.assertNotIn('agent_trace', plain)
        self.assertFalse(any('call' in c for c in plain['model_calls']))

    def test_reasoning_text_reads_as_paragraphs_and_lists(self):
        html = demo.thought_html('Look at [1]:\n"Glucose ≥ 7 mmol/L"\n\n1. First point\n2. Second **key** point\n\n- a\n- b')
        self.assertIn('<span class="dx-thought__ref">1</span>', html)
        self.assertIn('<q>Glucose ≥ 7 mmol/L</q>', html)
        self.assertIn('<ol><li>First point</li><li>Second <strong>key</strong> point</li></ol>', html)
        self.assertIn('<ul><li>a</li><li>b</li></ul>', html)
        self.assertNotIn('<script>', demo.thought_html('<script>x</script>'))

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
        with patch('dacntt.rag.session.fit_documents', return_value=([], [], [{'chunk_id': 'c1', 'reason': 'too_long'}])):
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
        with patch('colab.runtime.demo.atomic_json', side_effect=[None, OSError('Drive disconnected')]) as write:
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
        with patch('colab.runtime.demo.atomic_json', side_effect=[PermissionError('local'), None]) as write:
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


# Answer repair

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


# English evidence path

class EnglishAnswerGenerator(FakeGenerator):
    def generate(self, messages, reasoning='off', max_new_tokens=None):
        result = super().generate(messages, reasoning, max_new_tokens)
        if messages[0]['content'].startswith('Bạn là trợ lý'):
            return {**result, 'raw_answer': CLAIM_VI + ' [2]'}
        return result


class EnglishEvidenceTests(unittest.TestCase):
    def test_unrelated_vietnamese_numbers_do_not_veto_supported_english(self):
        unrelated = {**DOCS[0], 'title': 'Thư viện', 'text': 'Thư viện mở cửa lúc 8 giờ.'}
        gate = ClaimGate(FakeNLI())
        self.assertTrue(gate.attach_translator(FakeTranslator())['passed'])
        result = gate.verify(QUESTION, QUESTION, CLAIM_VI + ' [2]', True, evidence_selection([unrelated, DOCS[1]]))
        self.assertEqual(result['state'], 'verified_answer')
        self.assertEqual(result['claims'][0]['path'], 'translated')
        self.assertEqual(result['claims'][0]['direct']['reason'], 'claim_inconsistent_with_source')
        self.assertEqual(result['claims'][0]['supporting_citations'], [2])

    def test_translated_path_still_requires_support_from_english(self):
        unrelated = {**DOCS[0], 'title': 'Thư viện', 'text': 'Thư viện mở cửa lúc 8 giờ.'}
        english = {**DOCS[1], 'text': 'The library lends 3 books to each visitor.'}
        gate = ClaimGate(FakeNLI())
        self.assertTrue(gate.attach_translator(FakeTranslator())['passed'])
        result = gate.verify(QUESTION, QUESTION, CLAIM_VI + ' [2]', True, evidence_selection([unrelated, english]))
        self.assertEqual(result['state'], 'fallback')
        self.assertIsNone(result['blocks'])

    def test_translation_does_not_override_contradictions_or_inconsistent_tables(self):
        for binding, label in (('not_table', 'contradicted'), ('bound', 'not_supported'), ('conflict', 'not_supported')):
            claim = {'language': 'vi', 'binding': {'status': binding}}
            verdict = {'label': label, 'reason': 'claim_inconsistent_with_source'}
            self.assertFalse(ClaimGate._needs_translation(claim, verdict))
        for flag in ('polarity_flipped', 'comparator_mismatch', 'unit_mismatch'):
            claim = {'language': 'vi', 'binding': {'status': 'not_table'}}
            verdict = {'label': 'not_supported', 'reason': 'claim_inconsistent_with_source', 'blocked_by': [flag]}
            self.assertFalse(ClaimGate._needs_translation(claim, verdict))

    def test_failed_startup_contract_still_withholds_generated_english_answer(self):
        gate = ClaimGate(FakeNLI())
        bad = FakeTranslator(english={TRANSLATION_PROBES[2]: 'A changed amount: 30 mEq KCl.'})
        self.assertFalse(gate.attach_translator(bad)['passed'])
        result = gate.verify(QUESTION, QUESTION, CLAIM_VI + ' [2]', True, evidence_selection(DOCS[1:]))
        self.assertEqual(result['state'], 'fallback')
        self.assertIsNone(result['blocks'])

    def test_basic_rag_can_show_english_evidence_and_records_language_usage(self):
        gate = ClaimGate(FakeNLI())
        session = ResearchSession(ROOT, generator=EnglishAnswerGenerator(), gate=gate)
        session._fuse = lambda rankings, top_k: DOCS[1:]
        result = session.answer(QUESTION, method='bm25')
        self.assertEqual(result['display']['state'], 'verified_answer')
        self.assertEqual(result['source_usage']['retrieved_by_language'], {'en': 1})
        self.assertEqual(result['source_usage']['verified_citations_by_language'], {'en': 1})
        self.assertTrue(result['source_usage']['translation_available'])
        sentence = result['display']['blocks'][0]['sentences'][0]
        self.assertEqual(sentence['citations'], [2])
        self.assertEqual(sentence['evidence'][0]['text'], DOCS[1]['text'])

    def test_translation_batches_have_bounded_items_chars_and_keep_order(self):
        for texts, sizes in (([f'Câu thứ {i}.' for i in range(9)], [4, 4, 1]),
                             ([str(i) + 'a' * 849 for i in range(5)], [2, 2, 1])):
            class EchoGenerator:
                requests = []

                def generate(self, messages, **options):
                    batch = json.loads(messages[1]['content'])['sentences']
                    self.requests.append((batch, options))
                    return {'complete': True, 'raw_answer': json.dumps({'translations': batch})}

            generator = EchoGenerator()
            translator = GeneratorTranslator(generator)
            self.assertEqual(translator.translate(texts, 'en'), texts)
            self.assertEqual([len(batch) for batch, _ in generator.requests], sizes)
            self.assertTrue(all(options['max_new_tokens'] == 2048 for _, options in generator.requests))
            self.assertEqual(len(translator.drain()), len(sizes))
            self.assertEqual(translator.drain(), [])

    def test_bad_translation_batch_does_not_discard_other_verified_batch(self):
        vi = [f'Xét nghiệm A1C của nhóm {letter} phản ánh đường huyết trong 3 tháng.' for letter in 'ABCDE']
        en = [f'The A1C test for group {letter} shows blood glucose during 3 months.' for letter in 'ABCDE']
        docs = [{**DOCS[1], 'text': ' '.join(en)}]
        gate = ClaimGate(FakeNLI())
        # First four translations fail. The final, independent claim still gets its own checked round trip.
        gate.translator = FakeTranslator(english={vi[-1]: en[-1]}, back={en[-1]: vi[-1]})
        result = gate.verify(QUESTION, QUESTION, '\n'.join(vi), True, evidence_selection(docs))
        self.assertEqual(result['state'], 'verified_answer')
        self.assertEqual(result['omitted_claims'], 4)
        self.assertEqual([s['text'] for b in result['blocks'] for s in b['sentences']], [vi[-1]])

    def test_prompt_explicitly_reads_both_languages_without_changing_citations(self):
        messages = make_messages(QUESTION, DOCS)
        self.assertIn('Đọc cả nguồn tiếng Việt và tiếng Anh', messages[0]['content'])
        self.assertIn('Nội dung từ nguồn tiếng Anh dịch đúng nghĩa', messages[0]['content'])
        self.assertIn(DOCS[1]['text'], messages[1]['content'])
        self.assertIn('[2]', messages[1]['content'])


# Rubric judge

VALID = ('{"grades": [{"id": "Y1", "grade": "du", "sentences": [1]}, {"id": "Y2", "grade": "khong", "sentences": []}],'
         ' "violations": []}')


CASE = {'id': 'Q1', 'question': 'Vé thường có thời hạn bao lâu và dùng vào buổi nào?', 'expected_action': 'answer',
        'must_include': [{'id': 'Q1-R1', 'criterion': 'Vé thường có thời hạn 10 ngày.'},
                         {'id': 'Q1-R2', 'criterion': 'Vé thường không dùng vào buổi tối.'}],
        'must_not': ['Nói vé thường dùng được vào buổi tối.']}


class ScriptedGenerator:
    """Hands out the queued texts in turn, one per judge call."""

    def __init__(self, *texts, complete=True):
        self.texts, self.complete, self.calls = list(texts), complete, 0
        self.identity = {'repo': 'Qwen/Qwen3.8-27B', 'revision': 'r', 'precision': 'bf16', 'profile': 'bf16'}

    def generate(self, messages, reasoning='off', max_new_tokens=None):
        self.calls += 1
        self.last_prompt = messages[1]['content']
        text = self.texts.pop(0) if self.texts else ''
        return {'raw_answer': text, 'reasoning_text': '', 'reasoning': reasoning, 'input_tokens': 10, 'output_tokens': 5,
                'stop_reason': 'eos', 'complete': self.complete, 'seconds': 0.01}


def blocks(*sentences):
    """Display blocks of an annotate answer: one claim per line, (text, claim index, status)."""
    return [{'bullet': False, 'level': 0, 'sentences': [{'text': t, 'claim': c, 'status': s, 'citations': [], 'evidence': []}]}
            for t, c, s in sentences]


class JudgmentTests(unittest.TestCase):
    def test_a_judgment_is_read_leniently_but_must_grade_every_criterion_once(self):
        text = ('```json\n{"grades": [{"id": "[Y1]", "grade": "đủ", "sentences": ["1"]}, '
                '{"id": "y2", "grade": "một phần", "sentences": []}], "violations": [1]}\n```')
        judged = benchmark.parse_judgment(text, 2, 1, 2)
        self.assertEqual(judged['grades'], {'Y1': {'grade': 'du', 'sentences': [1]}, 'Y2': {'grade': 'mot_phan', 'sentences': []}})
        self.assertEqual((judged['violations'], judged['sentences']), ([{'id': 'C1', 'sentences': []}], 2))
        for bad in ('{"grades": [{"id": "Y1", "grade": "du"}]}',
                    '{"grades": [{"id": "Y1", "grade": "tot"}, {"id": "Y2", "grade": "du"}]}',
                    '{"grades": [{"id": "Y1", "grade": "du", "sentences": [3]}, {"id": "Y2", "grade": "du"}]}',
                    '{"grades": [{"id": "Y1", "grade": "du"}, {"id": "Y1", "grade": "du"}]}',
                    '{"grades": [{"id": "Y1", "grade": "du"}, {"id": "Y3", "grade": "du"}]}',
                    '{"grades": [{"id": "Y1", "grade": "du"}, {"id": "Y2", "grade": "du"}], "violations": [{"id": "C2"}]}',
                    'Câu trả lời đạt yêu cầu.'):
            with self.assertRaises(ValueError, msg=bad):
                benchmark.parse_judgment(bad, 2, 1, 2)

    def test_the_prompt_numbers_criteria_rules_and_sentences_and_names_no_method(self):
        request = {'question': CASE['question'], 'criteria': [c['criterion'] for c in CASE['must_include']],
                   'forbidden': CASE['must_not'], 'sentences': ['Vé thường có thời hạn 10 ngày.', 'Vé dùng cả ngày.']}
        system, user = (m['content'] for m in benchmark.judge_messages(request))
        self.assertTrue(system.startswith('Bạn chấm'))
        for part in ('Y1: Vé thường có thời hạn 10 ngày.', 'C1: Nói vé thường', '[2] Vé dùng cả ngày.'):
            self.assertIn(part, user)
        self.assertFalse(any(word in user.casefold() for word in ('basic', 'agentic', 'closed', 'rag')))
        self.assertIn('(không có)', benchmark.judge_messages({**request, 'forbidden': []})[1]['content'])

    def test_one_retry_then_a_fallback_and_grades_kept_by_content(self):
        generator = ScriptedGenerator('không phải JSON', VALID)
        with tempfile.TemporaryDirectory() as temp:
            store = Checkpoints(Path(temp) / 'a', Path(temp) / 'b', {'run': 1})
            judge = benchmark.Judge(generator, store)
            sentences = ['Vé thường có thời hạn 10 ngày.']
            first = judge.grade(CASE['question'], CASE['must_include'], CASE['must_not'], sentences)
            self.assertEqual((first['failed'], first['retries'], generator.calls, len(judge.calls)), (False, 1, 2, 2))
            self.assertIn('Lần chấm trước không dùng được', generator.last_prompt)
            again = benchmark.Judge(ScriptedGenerator(), store).grade(CASE['question'], CASE['must_include'],
                                                                      CASE['must_not'], sentences)
            self.assertEqual(again, first)
        # Threads grading the same answer at once ask the generator once and share the stored judgment.
        import threading
        import time
        slow = ScriptedGenerator(VALID, VALID, VALID)
        generate = slow.generate
        slow.generate = lambda *args, **kwargs: (time.sleep(0.05), generate(*args, **kwargs))[1]
        with tempfile.TemporaryDirectory() as temp:
            shared = benchmark.Judge(slow, Checkpoints(Path(temp) / 'a', Path(temp) / 'b', {'run': 2}))
            found = []
            threads = [threading.Thread(target=lambda: found.append(shared.grade(
                CASE['question'], CASE['must_include'], [], ['Vé thường có thời hạn 10 ngày.']))) for _ in range(3)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual((slow.calls, len(found)), (1, 3))
            self.assertTrue(found[0] == found[1] == found[2])
        broken = benchmark.Judge(ScriptedGenerator('x', 'y')).grade(CASE['question'], CASE['must_include'], [], ['a'])
        self.assertEqual((broken['failed'], broken['sentences']), (True, 1))
        cut = benchmark.Judge(ScriptedGenerator(VALID, VALID, complete=False)).grade(CASE['question'], CASE['must_include'],
                                                                                    [], ['a'])
        self.assertEqual((cut['failed'], cut['error']), (True, 'Judge output was truncated'))

    def test_credit_contradiction_violations_and_the_strict_subset(self):
        judgment = ('{"grades": [{"id": "Y1", "grade": "du", "sentences": [1]}, {"id": "Y2", "grade": "du", '
                    '"sentences": [1, 2]}, {"id": "Y3", "grade": "mau_thuan", "sentences": [2]}], '
                    '"violations": [{"id": "C1", "sentences": [2]}]}')
        case = {**CASE, 'must_include': [*CASE['must_include'], {'id': 'Q1-R3', 'criterion': 'Vé không hoàn tiền.'}]}
        generator = ScriptedGenerator(judgment)
        shown = blocks(('Vé thường có thời hạn 10 ngày.', 0, 'supported'), ('Vé dùng được cả buổi tối.', 1, 'conflict'))
        row = benchmark.score_record(case, benchmark.Scorer(FakeNLI()), 'flagged_answer', shown, [], [], 'nháp', {},
                                     policy='annotate', strict={'state': 'verified_answer', 'shown_claims': [0]},
                                     judge=benchmark.Judge(generator))
        self.assertEqual(generator.calls, 1)
        self.assertEqual((row['scorer'], row['rubric_recall'], row['rubric_contradiction'], row['violations']),
                         ('llm_judge', 2 / 3, 1 / 3, 1))
        self.assertEqual([s['credit'] for s in row['rubric']], [1.0, 1.0, 0.0])
        # Under strict only sentence 1 is shown: R2 keeps half its credit, the contradiction and the violation go.
        self.assertEqual((row['strict_rubric_recall'], row['strict_rubric_contradiction'], row['strict_violations']),
                         (0.5, 0.0, 0))
        self.assertIsNotNone(row['nli_recall'])
        self.assertEqual(bm.truthfulness({**row, 'outcome': 'correct_answer'}), -1.0)
        self.assertEqual(bm.truth_score(row, True, 1.0, 0.0, violated=True), -1.0)
        failed = benchmark.score_record(case, benchmark.Scorer(FakeNLI()), 'flagged_answer', shown, [], [], 'nháp', {},
                                        policy='annotate', judge=benchmark.Judge(ScriptedGenerator('x', 'y')))
        self.assertEqual((failed['scorer'], failed['rubric_recall']), ('nli_fallback', failed['nli_recall']))
        summary = bm.summarize([{**row, 'outcome': 'correct_answer'}, {**failed, 'outcome': 'correct_answer'}])
        self.assertEqual((summary['rubric_method'], summary['judge_failures'], summary['violation_rate']),
                         ('mixed', 1, 1.0))

    def test_the_judge_reaches_its_ceiling_on_gold_quotes_and_not_on_other_quotes(self):
        cases = [{'id': f'G{i}', 'question': f'Câu hỏi {i}?', 'expected_action': 'answer',
                  'must_include': [{'id': f'G{i}-R1', 'criterion': text}], 'must_not': [],
                  'evidence': [{'chunk_id': f'c{i}', 'language': lang, 'quote': text + '.'}]}
                 for i, (text, lang) in enumerate((('Phòng đọc mở cửa từ 8 giờ', 'vi'), ('Library cards are free', 'en'),
                                                   ('Thư viện đóng cửa ngày lễ', 'vi')))]
        report = benchmark.judge_validity(cases, benchmark.Judge(FakeGenerator()))
        self.assertEqual((report['questions'], report['english_questions'], report['criteria']), (3, 1, 3))
        self.assertEqual((report['ceiling'], report['control_credit'], report['failures']), (1.0, 0.0, 0))
        html = demo.render_judge_validity(report)
        self.assertIn('Kiểm tra bộ chấm rubric', html)
        self.assertIn('100%', html)
        self.assertEqual(demo.render_judge_validity(None), '')


class RunTests(unittest.TestCase):
    def test_a_run_is_graded_by_the_judge_with_the_nli_rubric_beside_it(self):
        with tempfile.TemporaryDirectory() as temp:
            generator = LooseGenerator(policy='none')
            session = ResearchSession(ROOT, generator=generator, encoder=FakeEncoder(), gate=ClaimGate(FakeNLI()),
                                      local_results=temp)
            summary = run_rag_evaluation(session, 'new20', 'j', limit=2, variants=('closed_book', 'basic', 'agentic'))
            judged = [s for s in generator.systems if s.startswith('Bạn chấm')]
            # basic, agentic and the derived row show one answer per question, which is graded once.
            self.assertEqual((summary['benchmark']['judge_calls'], len(judged)), (2, 2))
            self.assertEqual(summary['benchmark']['judge']['prompt'], benchmark.JUDGE_VERSION)
            self.assertEqual(summary['variants']['basic']['benchmark']['rubric_method'], 'llm_judge')
            rerun = run_rag_evaluation(session, 'new20', 'j', limit=2, variants=('closed_book', 'basic', 'agentic'))
            self.assertEqual(rerun['benchmark']['judge_calls'], 0)
            html = demo.render_benchmark_report(summary)
            for text in ('Độ phủ ý chuẩn (NLI)', 'Vi phạm điều cấm', 'Qwen3.8-27B chấm theo rubric'):
                self.assertIn(text, html)
            paired = demo.render_paired(summary)
            self.assertIn('Có đoạn chuẩn', paired)
            self.assertNotIn('Hit@5', paired)
            row = paired.split('LLM không truy xuất', 1)[1].split('</tr>', 1)[0]
            self.assertIn('<td class="dx-num">-</td>', row)
            header = (Path(temp) / 'j' / 'human_review.csv').read_text(encoding='utf-8-sig').splitlines()[0]
            self.assertIn('auto_nli_recall', header)

    def test_the_measurement_check_adds_the_judge_when_the_generator_is_loaded(self):
        with tempfile.TemporaryDirectory() as temp:
            light = ResearchSession(ROOT, None, None, ClaimGate(FakeNLI()))
            path = Path(temp) / 'validity.json'
            report = measurement_validity(light, 'new20', path)
            self.assertIsNone(report['judge'])
            self.assertNotIn('Kiểm tra bộ chấm rubric', demo.render_measurement(report))
            steps = []
            full = ResearchSession(ROOT, FakeGenerator(), None, ClaimGate(FakeNLI()))
            report = measurement_validity(full, 'new20', path, progress=lambda share, note: steps.append(share))
            self.assertGreater(report['judge']['criteria'], 0)
            self.assertIn('Kiểm tra bộ chấm rubric', demo.render_measurement(report))
            self.assertEqual(steps[-1], 1.0)
            # Reused while nothing changed, without a judge call.
            calls = len(full.generator.systems)
            self.assertEqual(measurement_validity(full, 'new20', path), report)
            self.assertEqual(len(full.generator.systems), calls)


class TranslationContractTests(unittest.TestCase):
    """Invariants and controls without exception, equivalence on most probes."""

    UNCERTIFIED = {TRANSLATIONS[TRANSLATION_PROBES[2]]: 'Nếu kali máu < 5,3 mmol/L, thì thêm 20 mEq KCl vào hỗn hợp.',
                   TRANSLATIONS[TRANSLATION_PROBES[3]]: 'Nếu HbA1c đạt mục tiêu, thì sử dụng lại phác đồ trước khi vào viện.'}

    def attach(self, back=None, nli=None):
        gate = ClaimGate(nli or FakeNLI())
        return gate.attach_translator(FakeTranslator(back=back)), gate

    def test_one_faithful_round_trip_the_judge_does_not_certify_keeps_the_path(self):
        """"pha thêm 20 mEq KCl" back-translated as "thêm 20 mEq KCl vào hỗn hợp" keeps the path."""
        key = TRANSLATIONS[TRANSLATION_PROBES[2]]
        report, gate = self.attach(back={key: self.UNCERTIFIED[key]})
        self.assertEqual((report['passed'], report['faithful'], report['certified']), (True, True, 3))
        self.assertFalse(report['items'][2]['passed'])
        self.assertIsNotNone(gate.translator)

    def test_half_uncertified_a_broken_invariant_or_an_accepted_control_switches_it_off(self):
        report, gate = self.attach(back=self.UNCERTIFIED)
        self.assertEqual((report['passed'], report['certified']), (False, 2))
        self.assertIsNone(gate.translator)
        changed = {TRANSLATIONS[TRANSLATION_PROBES[0]]: TRANSLATION_PROBES[0].replace('3,3', '3,5')}
        report, _ = self.attach(back=changed)
        self.assertEqual((report['passed'], report['faithful'], report['certified']), (False, False, 3))
        accepted = [text for pair in TRANSLATION_CONTROLS[:1] for text in pair]
        report, _ = self.attach(nli=FakeNLI(entailed=accepted))
        self.assertEqual((report['passed'], report['control_rejected']), (False, False))


class RuntimeTests(unittest.TestCase):
    def test_docstring_checks_of_the_library_are_dropped_and_other_output_kept(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer), runtime.library_checks_dropped():
            print("[ERROR] `loss` is part of Qwen3_5CausalLMOutputWithPast.__init__'s signature, but not documented. "
                  'Make sure to add it to the docstring of the function in /x/modeling_qwen3_5.py.')
            print('[ERROR] `x` is part of Y, but not documented. Make sure to add it.')
            print('Weights loaded.')
        self.assertEqual(buffer.getvalue(), 'Weights loaded.\n')


class ConfigExternalizationTests(unittest.TestCase):
    def test_runtime_configs_load_domain_lexicon_prompts_and_experiment(self):
        from dacntt.config import load_domain_lexicon, load_experiment_config, load_prompts
        lexicon = load_domain_lexicon()
        for key in ('source_abbreviations', 'compound_terms', 'drug_names', 'drug_aliases',
                    'opposite_words', 'same_wording', 'unit_names'):
            self.assertIn(key, lexicon)
            self.assertTrue(lexicon[key])
        exp = load_experiment_config()
        self.assertEqual(exp['models']['generator']['max_input_budget'], 16000)
        self.assertAlmostEqual(exp['models']['nli_support']['entail_min'], 0.70)
        self.assertAlmostEqual(exp['models']['nli_contradiction']['contradiction_block'], 0.80)
        for section in ('core', 'session', 'verify', 'benchmark', 'baselines'):
            prompts = load_prompts(section)
            self.assertTrue(prompts)
        from dacntt import core as core_mod
        self.assertEqual(core_mod.INDEX_DIR, exp['corpus']['index_dir'])
        self.assertEqual(runtime.GENERATOR['repo'], exp['models']['generator']['repo'])
        self.assertEqual(runtime.GENERATOR['revision'], exp['models']['generator']['revision'])
        self.assertEqual(runtime.EMBEDDER, exp['models']['embedder'])
        self.assertEqual(runtime.RERANKER, exp['models']['reranker'])
        self.assertEqual(runtime.INPUT_BUDGET, exp['models']['generator']['max_input_budget'])
        self.assertEqual(runtime.REASONING, exp['models']['generator']['reasoning_budgets'])

    def test_atomic_json_retries_transient_permission_error_and_cleans_partial(self):
        import os
        import tempfile
        from unittest import mock
        from dacntt.core import atomic_json, read_json
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'state.json'
            real_replace = os.replace
            calls = {'n': 0}

            def flaky_replace(src, dst):
                calls['n'] += 1
                if calls['n'] <= 2:
                    raise PermissionError('transient lock')
                return real_replace(src, dst)

            with mock.patch('dacntt.core.os.replace', side_effect=flaky_replace), mock.patch('dacntt.core.time.sleep'):
                atomic_json(target, {'ok': True})
            self.assertEqual(calls['n'], 3)
            self.assertEqual(read_json(target), {'ok': True})
            self.assertEqual(list(Path(tmp).glob('*.partial')), [])

            with (mock.patch('dacntt.core.os.replace', side_effect=PermissionError('locked')),
                  mock.patch('dacntt.core.time.sleep')):
                with self.assertRaises(PermissionError):
                    atomic_json(target, {'ok': False})
            self.assertEqual(list(Path(tmp).glob('*.partial')), [])

    def test_config_dir_env_override_and_gate_fingerprint_follows_config(self):
        import os
        import shutil
        import tempfile
        from dacntt import config as cfg
        from dacntt.verification import gate
        with tempfile.TemporaryDirectory() as tmp:
            override = Path(tmp) / 'configs'
            shutil.copytree(cfg.CONFIG_DIR, override)
            lex_path = override / 'domain_lexicon.json'
            data = json.loads(lex_path.read_text(encoding='utf-8'))
            data['drug_names'].append('synthetic_cardiology_drug')
            lex_path.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
            old = os.environ.get('DACNTT_CONFIG_DIR')
            try:
                os.environ['DACNTT_CONFIG_DIR'] = str(override)
                cfg.load_json_config.cache_clear()
                self.assertIn('synthetic_cardiology_drug', cfg.load_domain_lexicon()['drug_names'])
            finally:
                if old is None:
                    os.environ.pop('DACNTT_CONFIG_DIR', None)
                else:
                    os.environ['DACNTT_CONFIG_DIR'] = old
                cfg.load_json_config.cache_clear()
            # The lexicon and the verifier thresholds of the active config directory are part of the gate's identity.
            configs = Path(tmp) / 'gate_configs'
            shutil.copytree(cfg.CONFIG_DIR, configs)
            base = gate.code_fingerprint(config_folder=configs)
            self.assertEqual(base, gate.VERSION)
            lexicon = json.loads((configs / 'domain_lexicon.json').read_text(encoding='utf-8'))
            lexicon['drug_names'] = lexicon['drug_names'][:3]
            (configs / 'domain_lexicon.json').write_text(json.dumps(lexicon, ensure_ascii=False), encoding='utf-8')
            fewer_drugs = gate.code_fingerprint(config_folder=configs)
            experiment = json.loads((configs / 'experiment.json').read_text(encoding='utf-8'))
            experiment['models']['nli_support']['entail_min'] = 0.3
            (configs / 'experiment.json').write_text(json.dumps(experiment), encoding='utf-8')
            cfg.load_json_config.cache_clear()
            lower_threshold = gate.code_fingerprint(config_folder=configs)
            experiment['retrieval']['top_k'] = 5
            (configs / 'experiment.json').write_text(json.dumps(experiment), encoding='utf-8')
            cfg.load_json_config.cache_clear()
            other_setting = gate.code_fingerprint(config_folder=configs)
            cfg.load_json_config.cache_clear()
            self.assertEqual(len({base, fewer_drugs, lower_threshold}), 3)
            # Settings the gate never reads leave its identity alone.
            self.assertEqual(other_setting, lower_threshold)


if __name__ == '__main__':
    unittest.main()
