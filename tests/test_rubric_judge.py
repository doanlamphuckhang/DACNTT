"""The rubric judge, the translation contract and the tables built on them.

Scripted backends only; no model inference.
"""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'colab'),
               str(Path(__file__).resolve().parents[1] / 'src')]
import benchmark
import benchmark_metrics as bm
from core import Checkpoints
import demo
from evaluate import measurement_validity, run_rag_evaluation
import runtime
from session import ResearchSession
from test_colab import (ROOT, TRANSLATION_PROBES, TRANSLATIONS, FakeEncoder, FakeGenerator, FakeNLI, FakeTranslator,
                        LooseGenerator)
from verify import TRANSLATION_CONTROLS, ClaimGate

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


if __name__ == '__main__':
    unittest.main()
