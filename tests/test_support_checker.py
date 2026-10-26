"""Gate v4.9.0: negation words of the pilot drafts, the MiniCheck support checker on the translated path and the
round-trip judge. No model inference: the checker and the translator are scripted.
"""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'colab'), str(ROOT / 'src')]
import claim_gate as gate
import demo
from evaluate import english_gate_validity, gate_validity
from session import ResearchSession
import support_checker as support
from test_colab import CLAIM_EN, CLAIM_VI, DOCS, QUESTION, FakeNLI, FakeTranslator
from verify import ClaimGate, evidence_selection

PARAPHRASE = 'Xét nghiệm A1C cho biết đường huyết trung bình trong 3 tháng vừa qua.'
TWO_SENTENCES = {'citation_id': 8, 'chunk_id': 'c8', 'document_id': 'niddk_diabetes_tests', 'source_label': 'NIDDK',
                 'title': 'A1C test', 'language': 'en', 'url': '', 'pages': [], 'regions': [],
                 'text': 'The A1C test is a blood test. It shows your average blood glucose level over the past 3 months. '
                         'You do not need to fast before it.'}


class FakeChecker:
    """Support only for scripted (premise text fragment, hypothesis) pairs; probes answered as expected."""
    probes = {(p['premise'], p['hypothesis']): p['expected'] for p in support.PROBES}

    def __init__(self, supports=(), contract_ok=True):
        self.supports, self.contract_ok, self.pairs = list(supports), contract_ok, []

    def support(self, pairs):
        scores = []
        for premise, hypothesis in pairs:
            expected = self.probes.get((premise, hypothesis))
            if expected is not None:
                scores.append(0.97 if expected == self.contract_ok else 0.02)
                continue
            self.pairs.append((premise, hypothesis))
            hit = any(fragment in premise and claim == hypothesis for fragment, claim in self.supports)
            scores.append(0.9 if hit else 0.1)
        return scores

    def check_padding_contract(self):
        return {'padding_invariance': True, 'max_abs_difference': 0.0}


class CountingNLI(FakeNLI):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.seen = []

    def probabilities(self, pairs):
        self.seen += list(pairs)
        return super().probabilities(pairs)


class JudgeTranslator(FakeTranslator):
    """A translator whose generator judge calls every claim pair `claim_same` and rejects every control."""

    def __init__(self, claim_same=True, **kwargs):
        super().__init__(**kwargs)
        self.claim_same, self.asked = claim_same, []

    def same_meaning(self, pairs):
        self.asked.append(list(pairs))
        from verify import MEANING_CONTROLS
        controls = set(MEANING_CONTROLS)
        return [False if tuple(pair) in controls else self.claim_same for pair in pairs]


def answer(claim=CLAIM_VI, citation=2):
    return claim.rstrip('.') + f' [{citation}].'


class NegationTests(unittest.TestCase):
    def test_a_yes_no_question_before_a_conjunction_is_no_negation(self):
        for text in ('có cần xét nghiệm ceton trong nước tiểu hay không và mức ceton nào là nguy hiểm',
                     'liệu có cần xét nghiệm hay không, và mức nào', 'whether a test is needed or not and when'):
            self.assertEqual(gate.negation_words(text), set(), text)
        for text in ('dùng thuốc hay không dùng thuốc', 'Không dùng metformin và insulin', 'do not drive'):
            self.assertTrue(gate.negation_words(text), text)

    def test_bat_dung_nap_is_the_negation_khong_dung_nap(self):
        self.assertEqual(gate.negation_words('bằng chứng về bất dung nạp glucose'), {'không'})
        self.assertEqual(gate.negation_words('Bất kỳ ai cũng cần kiểm tra'), set())
        source = 'Đái tháo đường do statin gặp ở người có bất dung nạp glucose, như BMI tăng.'
        english = 'Statin-induced diabetes is seen in people with glucose intolerance, such as increased BMI.'
        back = 'Đái tháo đường do statin gặp ở người có tình trạng không dung nạp glucose, như BMI tăng.'
        self.assertEqual(gate.translation_failures(source, english, back), [])
        # A negation the round trip drops still fails.
        dropped = 'Đái tháo đường do statin gặp ở người có dung nạp glucose, như BMI tăng.'
        self.assertEqual(gate.translation_failures(source, english, dropped), ['negation_changed'])


class ComparisonTests(unittest.TestCase):
    def test_vietnamese_or_higher_and_or_lower_are_comparisons(self):
        for text, expected in (('BMI của họ là 23 hoặc cao hơn', 'ge'), ('tăng 5 hoặc nhiều hơn', 'ge'),
                               ('HbA1c 7% hoặc thấp hơn', 'le'), ('giảm 2 kg hoặc ít hơn', 'le')):
            self.assertEqual(set(gate.relations(text).values()), {frozenset({expected})}, text)
        # A choice between two values states no comparison.
        self.assertEqual(gate.relations('BMI 23 hoặc 25'), {'23': frozenset({'eq'}), '25': frozenset({'eq'})})

    def test_years_of_age_or_older_is_a_comparison(self):
        self.assertEqual(gate.relations('people 65 years of age or older'), {'65': frozenset({'ge'})})
        self.assertEqual(gate.relations('adults 45 years of age and older'), {'45': frozenset({'ge'})})
        self.assertEqual(gate.relations('children 12 years of age or younger'), {'12': frozenset({'le'})})
        self.assertEqual(gate.relations('at 65 years of age'), {'65': frozenset({'eq'})})

    def test_round_trips_keep_these_comparisons(self):
        self.assertEqual(gate.translation_failures(
            'Người Mỹ gốc Á bị thừa cân nếu BMI của họ là 23 hoặc cao hơn.',
            'Asian Americans are overweight if their BMI is 23 or higher.',
            'Người Mỹ gốc Á bị thừa cân nếu chỉ số BMI là 23 trở lên.'), [])
        self.assertEqual(gate.translation_failures(
            'Nguy cơ cao hơn ở người 65 tuổi trở lên.', 'The risk is higher in people 65 years of age or older.',
            'Nguy cơ cao hơn ở người từ 65 tuổi trở lên.'), [])
        # Dropping the comparison still fails.
        self.assertEqual(gate.translation_failures(
            'Người Mỹ gốc Á bị thừa cân nếu BMI của họ là 23 hoặc cao hơn.',
            'Asian Americans are overweight if their BMI is 23.', 'Người Mỹ gốc Á bị thừa cân nếu BMI là 23.'),
            ['comparisons_changed'])


class CheckerModuleTests(unittest.TestCase):
    def test_chunks_follow_sentences_and_the_word_limit(self):
        text = ' '.join(f'Sentence {i} has five words.' for i in range(300))
        found = support.chunks(text, size=500)
        self.assertGreater(len(found), 1)
        self.assertTrue(all(len(c.split()) <= 500 for c in found))
        self.assertEqual(' '.join(found).split(), text.split())
        long = ' '.join(['word'] * 600)
        self.assertEqual(support.chunks(long, size=500), [long])
        self.assertEqual(support.chunks(''), [''])

    def test_probes_contract_and_layout(self):
        good = [0.9 if p['expected'] else 0.1 for p in support.PROBES]
        self.assertTrue(support.contract_passed(support.probe_results(good)))
        self.assertFalse(support.contract_passed(support.probe_results(good[:-1] + [0.6])))
        self.assertFalse(support.contract_passed(support.probe_results(good[:-1])))
        self.assertFalse(support.supported(support.THRESHOLD))
        self.assertAlmostEqual(sum(support.as_probabilities(0.3)), 1.0)
        self.assertEqual(support.as_probabilities(0.7)[2], 0.0)
        self.assertEqual((support.MODEL_ID, support.LICENSE), ('lytang/MiniCheck-Flan-T5-Large', 'MIT'))

    def test_probes_are_not_taken_from_the_question_sets(self):
        gold = ''
        for suite in ('t2dm_30_v1', 't2dm_heldout30_v1', 't2dm_test_v1', 't2dm_multi_v1', 'cm_test_v1'):
            gold += (ROOT / 'data/evaluation' / suite / 'gold.jsonl').read_text(encoding='utf-8')
        for probe in support.PROBES:
            self.assertNotIn(probe['premise'], gold)

    def test_window_premises_join_neighbouring_sentences_of_the_claim_language(self):
        selection = evidence_selection([TWO_SENTENCES, DOCS[0]])
        windows = gate.window_premises(CLAIM_EN, selection)
        self.assertTrue(windows)
        self.assertEqual({w['citation_id'] for w in windows}, {8})
        self.assertEqual(sorted(len(w['unit_indices']) for w in windows), [2, 2, 3])
        for w in windows:
            self.assertEqual(w['unit_indices'], list(range(w['unit_indices'][0], w['unit_indices'][-1] + 1)))

    def test_a_checker_threshold_replaces_the_nli_entailment_rule(self):
        plan = gate.plan_claim(CLAIM_EN, CLAIM_EN + ' extra', evidence_selection([DOCS[1]]))
        scored = gate.score_premises(plan, [[0.6, 0.4, 0.0]] * len(plan['premises']))
        self.assertEqual(gate.judge(plan, scored)['label'], 'not_supported')
        self.assertEqual(gate.judge(plan, scored, support.THRESHOLD)['label'], 'supported')


class CheckerGateTests(unittest.TestCase):
    def gate(self, checker=None, translator=None, nli=None):
        gate_object = ClaimGate(nli or FakeNLI(), checker=checker)
        gate_object.translator = translator or FakeTranslator()
        return gate_object

    def test_checker_contract_decides_whether_it_is_used(self):
        used = ClaimGate(FakeNLI(), checker=FakeChecker())
        self.assertIs(used.checker.__class__, FakeChecker)
        self.assertTrue(used.contract['checker']['passed'])
        self.assertEqual(used.identity()['checker']['model'], support.MODEL_ID)
        refused = ClaimGate(FakeNLI(), checker=FakeChecker(contract_ok=False))
        self.assertIsNone(refused.checker)
        self.assertFalse(refused.contract['checker']['passed'])
        self.assertNotIn('checker', refused.identity())
        self.assertIsNone(ClaimGate(FakeNLI()).contract['checker'])

    def test_the_checker_reads_the_english_side_and_points_at_sentences(self):
        paraphrase = 'Xét nghiệm A1C phản ánh đường huyết trung bình trong 3 tháng.'
        english = 'The A1C test reflects the average blood glucose in the past 3 months.'
        translator = FakeTranslator(english={paraphrase: english}, back={english: paraphrase})
        # The NLI model reads the paraphrase as unsupported; the checker supports it from two neighbouring sentences.
        nli_only = self.gate(translator=translator)
        outcome = nli_only.verify(QUESTION, QUESTION, answer(paraphrase, 8), True, evidence_selection([TWO_SENTENCES]))
        self.assertEqual(outcome['claims'][0]['status'], 'unconfirmed')
        self.assertEqual(outcome['claims'][0]['failure'], 'claim_not_verified')
        checker = FakeChecker(supports=[('The A1C test is a blood test. It shows', english)])
        checked = self.gate(checker, translator)
        outcome = checked.verify(QUESTION, QUESTION, answer(paraphrase, 8), True, evidence_selection([TWO_SENTENCES]))
        claim = outcome['claims'][0]
        self.assertEqual((claim['status'], claim['path']), ('supported', 'translated'))
        self.assertEqual(claim['translation']['support_model'], support.MODEL_ID)
        self.assertEqual([i for _, i in claim['supporting_units']], [0, 1])
        self.assertTrue(all(premise.startswith('NIDDK / A1C test: ') for premise, _ in checker.pairs))
        self.assertFalse([p for p, _ in checker.pairs if p.count('.') > 3], 'whole documents are not sent')

    def test_premises_sharing_few_words_are_not_sent_to_the_checker(self):
        claim = 'Nên hỏi nhân viên y tế liều insulin trước khi tập luyện.'
        english = 'Healthcare workers should be asked about the insulin dose before exercise.'
        source = dict(TWO_SENTENCES, citation_id=9, chunk_id='c9',
                      text='Ask your health care professional how much insulin you should take before physical activity.')
        translator = FakeTranslator(english={claim: english}, back={english: claim})
        plan = gate.plan_claim(claim, english, evidence_selection([source]))
        self.assertTrue(all('few_shared_words' in gate.premise_flags(english, p) for p in plan['premises']))
        # Without the word rule the checker accepted short, general claims from unrelated sentences, so the rule
        # holds on its path as on the NLI path, even where the checker would support the claim.
        checker = FakeChecker(supports=[('how much insulin', english)])
        outcome = self.gate(checker, translator).verify(QUESTION, QUESTION, answer(claim, 9), True,
                                                        evidence_selection([source]))
        self.assertEqual((outcome['claims'][0]['status'], outcome['claims'][0]['failure']),
                         ('unconfirmed', 'claim_not_verified'))
        self.assertFalse([pair for pair in checker.pairs if pair[1] == english])
        plain = self.gate(translator=translator).verify(QUESTION, QUESTION, answer(claim, 9), True,
                                                        evidence_selection([source]))
        self.assertEqual(plain['claims'][0]['status'], 'unconfirmed')
        # The number check still applies before the checker reads a premise: a claim stating a number the source
        # does not state is never sent to it.
        dosed = 'Nên hỏi nhân viên y tế về 10 đơn vị insulin trước khi tập luyện.'
        dosed_en = 'Healthcare workers should be asked about 10 units of insulin before exercise.'
        counted = FakeChecker(supports=[('how much insulin', dosed_en)])
        translator = FakeTranslator(english={dosed: dosed_en}, back={dosed_en: dosed})
        outcome = self.gate(counted, translator).verify(QUESTION, QUESTION, answer(dosed, 9), True,
                                                        evidence_selection([source]), review=True)
        self.assertEqual(outcome['claims'][0]['status'], 'unconfirmed')
        self.assertFalse([pair for pair in counted.pairs if pair[1] == dosed_en])

    def test_an_unsupported_english_side_is_not_called_a_translation_failure(self):
        checked = self.gate(FakeChecker())
        outcome = checked.verify(QUESTION, QUESTION, answer(), True, evidence_selection(DOCS[1:]))
        claim = outcome['claims'][0]
        self.assertEqual((claim['status'], claim['failure']), ('unconfirmed', 'claim_not_verified'))
        self.assertEqual(claim['translation']['label'], 'not_supported')

    def test_the_generator_judges_round_trips_and_nli_is_not_asked(self):
        nli = CountingNLI()
        translator = JudgeTranslator(back={CLAIM_EN: PARAPHRASE})
        checked = self.gate(FakeChecker(supports=[('A1C', CLAIM_EN)]), translator, nli)
        checked.meaning_judge = translator
        seen = len(nli.seen)
        outcome = checked.verify(QUESTION, QUESTION, answer(), True, evidence_selection(DOCS[1:]))
        self.assertEqual(outcome['claims'][0]['status'], 'supported')
        self.assertEqual(outcome['claims'][0]['translation']['meaning'], 'same')
        self.assertNotIn((CLAIM_VI, PARAPHRASE), nli.seen[seen:])
        self.assertNotIn('equivalence', outcome['claims'][0]['translation'])
        different = JudgeTranslator(claim_same=False, back={CLAIM_EN: PARAPHRASE})
        refused = self.gate(FakeChecker(supports=[('A1C', CLAIM_EN)]), different)
        refused.meaning_judge = different
        claim = refused.verify(QUESTION, QUESTION, answer(), True, evidence_selection(DOCS[1:]))['claims'][0]
        self.assertEqual((claim['status'], claim['failure']), ('unconfirmed', 'translation_not_equivalent'))

    def test_a_passing_generator_judge_enables_the_path_when_nli_equivalence_fails(self):
        neutral = FakeNLI(neutral=True)
        neutral.probes = FakeNLI.probes
        translator = JudgeTranslator(back={})
        # NLI certifies no probe round trip apart from identical wording, but the generator judge passes its controls.
        report = ClaimGate(FakeNLI(neutral=True)).attach_translator(translator)
        self.assertTrue(report['passed'])
        self.assertEqual(report['equivalence'], 'meaning')
        broken = FakeTranslator(english={'Nếu kali máu < 5,3 mmol/L thì pha thêm 20 mEq KCl.':
                                         'If blood potassium is < 5.3 mmol/L, add 30 mEq KCl.'})
        self.assertFalse(ClaimGate(FakeNLI()).attach_translator(broken)['passed'])


class EnglishValidityTests(unittest.TestCase):
    def test_the_english_check_needs_the_translation_path(self):
        session = ResearchSession(ROOT, gate=ClaimGate(FakeNLI()))
        self.assertEqual(english_gate_validity(session, ('heldout',)), {'available': False,
                                                                      'reason': 'translation_path_off'})
        report = gate_validity(session, 'dev', english_suites=('heldout',))
        self.assertFalse(report['english']['available'])
        self.assertEqual(report['control_accepted'], [])
        listed = demo.accepted_controls({'control_accepted': [{'id': 'H2D-003', 'quotes_from': 'H2D-004',
                                                                'claim': 'Không phải ai cũng cần đếm carb.'}]})
        self.assertIn('H2D-003 với câu trích của H2D-004', listed)
        self.assertEqual(demo.accepted_controls({}), '')
        self.assertIn('chưa kiểm tra được', demo.render_gate_validity(report))

    def test_failed_translations_are_counted_and_nothing_is_judged(self):
        gate_object = ClaimGate(FakeNLI())
        gate_object.translator = FakeTranslator()
        session = ResearchSession(ROOT, gate=gate_object)
        report = english_gate_validity(session, ('dev', 'heldout'))
        self.assertTrue(report['available'])
        self.assertEqual(report['claims'], 0)
        self.assertGreater(report['translation_failures'], 10)
        self.assertEqual(report['suites'], ['dev', 'heldout'])
        self.assertEqual(report['control_accepted'], [])
        self.assertEqual(demo.render_english_gate_validity(report), '')


if __name__ == '__main__':
    unittest.main()
