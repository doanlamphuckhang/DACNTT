"""Unit tests for dacntt.verification models (evidence units, multilingual NLI, MiniCheck support checker)."""

import unittest
from dacntt.verification.evidence_units import split_units
from dacntt.verification import nli
from pathlib import Path
from dacntt.verification import gate
from colab.runtime import demo
from colab.benchmark.evaluate import english_gate_validity, gate_validity
from dacntt.rag.session import ResearchSession
from dacntt.verification import support_checker as support
from test_colab import CLAIM_EN, CLAIM_VI, DOCS, QUESTION, FakeNLI, FakeTranslator
from dacntt.verification.pipeline import ClaimGate, evidence_selection


# Evidence units

TABLE = ('Bảng 9: Lịch mở cửa\n\nPhòng: A | Giờ mở: 8-17\n\nPhòng: B | Giờ mở: 10-15\n\n'
         '* Ngày lễ có thể thay đổi.\n\n- Phòng B đóng cửa khi\n\nbảo trì định kỳ.')


PROSE = 'The library opens at 8 a.m. on weekdays. It closes at 5 p.m. Dr. Smith leads tours. Tours are free.'


class SplitUnitTests(unittest.TestCase):
    def test_exact_spans_whole_rows_and_rejoined_lines(self):
        units = split_units(TABLE)
        self.assertTrue(all(TABLE[u['start']:u['end']] == u['text'] for u in units))
        self.assertEqual([u['kind'] for u in units], ['caption', 'table_row', 'table_row', 'note', 'note'])
        self.assertIn('bảo trì định kỳ.', units[4]['text'])

    def test_sentences_respect_abbreviations(self):
        self.assertEqual([u['text'] for u in split_units(PROSE)],
                         ['The library opens at 8 a.m. on weekdays.', 'It closes at 5 p.m.',
                          'Dr. Smith leads tours.', 'Tours are free.'])

    def test_country_abbreviation_does_not_cut_a_sentence(self):
        text = 'Inclisiran is approved by the U.S. Food and Drug Administration (FDA). It lowers LDL cholesterol.'
        self.assertEqual([u['text'] for u in split_units(text)],
                         ['Inclisiran is approved by the U.S. Food and Drug Administration (FDA).',
                          'It lowers LDL cholesterol.'])

    def test_lettered_list_items_are_separate_units(self):
        text = ('Tiêu chuẩn gồm 1 trong 2 tiêu chí sau đây: a) Glucose lúc đói từ 126 mg/dL (hay 7 mmol/L) hoặc: '
                'b) HbA1c từ 6,5% (48 mmol/mol) c) Có triệu chứng kinh điển. d) Thực hiện đánh giá mỗi năm. '
                'e) Tất cả các BN phải được kiểm tra bàn chân.')
        units = split_units(text)
        self.assertEqual([u['text'] for u in units],
                         ['Tiêu chuẩn gồm 1 trong 2 tiêu chí sau đây:', 'a) Glucose lúc đói từ 126 mg/dL (hay 7 mmol/L) hoặc:',
                          'b) HbA1c từ 6,5% (48 mmol/mol)', 'c) Có triệu chứng kinh điển.', 'd) Thực hiện đánh giá mỗi năm.',
                          'e) Tất cả các BN phải được kiểm tra bàn chân.'])
        self.assertTrue(all(text[u['start']:u['end']] == u['text'] for u in units))
        # Letters followed by a parenthesis inside a sentence are not list items.
        self.assertEqual([u['text'] for u in split_units('Xem (mục a) và b) của bảng.')], ['Xem (mục a) và b) của bảng.'])

    def test_items_run_together_without_punctuation_are_split(self):
        text = ('a) Hỏi kỹ các cơn hạ đường huyết mỗi lần thăm khám b) Với người bệnh dùng insulin cần theo dõi '
                'c) Điều trị bằng 15-20g glucose.')
        self.assertEqual([u['text'] for u in split_units(text)],
                         ['a) Hỏi kỹ các cơn hạ đường huyết mỗi lần thăm khám', 'b) Với người bệnh dùng insulin cần theo dõi',
                          'c) Điều trị bằng 15-20g glucose.'])

    def test_an_inline_bullet_starts_a_unit_of_its_own(self):
        text = ('- Người bệnh dùng insulin: • Tiêm nhiều mũi: đo 4 lần/ngày • Tiêm 2 mũi/ngày: đo 3 lần/ngày. '
                'Đo thêm khi hạ đường huyết. Khoảng 2 - 4 mmHg và +5% không phải mục.')
        self.assertEqual([u['text'] for u in split_units(text)],
                         ['- Người bệnh dùng insulin:', '• Tiêm nhiều mũi: đo 4 lần/ngày',
                          '• Tiêm 2 mũi/ngày: đo 3 lần/ngày.', 'Đo thêm khi hạ đường huyết.',
                          'Khoảng 2 - 4 mmHg và +5% không phải mục.'])

    def test_long_unit_is_capped_without_losing_words(self):
        text = 'word ' * 300
        units = split_units(text)
        self.assertTrue(all(len(u['text']) <= 500 for u in units))
        self.assertEqual(sum(u['text'].count('word') for u in units), 300)


# NLI contract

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
        below = nli.ENTAIL_MIN - 0.01
        self.assertEqual(nli.judge_claim([{'citation_id': 3, 'probs': [below, 0.94 - below, 0.06]}])['label'],
                         'not_supported')
        at = nli.ENTAIL_MIN
        self.assertEqual(nli.judge_claim([{'citation_id': 3, 'probs': [at, 0.94 - at, 0.06]}])['label'], 'supported')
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
        from dacntt.verification import gate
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


# Support checker

ROOT = Path(__file__).resolve().parents[1]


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
        from dacntt.verification.pipeline import MEANING_CONTROLS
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
        for suite in ('diabetes_dev_30', 'diabetes_heldout_30', 'diabetes_test_72', 'diabetes_multi_evidence_old_20', 'multi_evidence_60', 'hypertension_lipid_test_67'):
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
        # Neither reader supports the English side: the checker refuses it and the NLI model reads it as neutral.
        checked = self.gate(FakeChecker(), nli=FakeNLI(neutral=True))
        outcome = checked.verify(QUESTION, QUESTION, answer(), True, evidence_selection(DOCS[1:]))
        claim = outcome['claims'][0]
        self.assertEqual((claim['status'], claim['failure']), ('unconfirmed', 'claim_not_verified'))
        self.assertEqual(claim['translation']['label'], 'not_supported')

    def test_nli_confirms_an_english_side_the_checker_refuses(self):
        # MiniCheck scores "... usually do not cause symptoms." near zero against the same sentence; the NLI model
        # entails it. A pair the NLI model does not entail at ENTAIL_MIN keeps the checker's refusal.
        checked = self.gate(FakeChecker())
        outcome = checked.verify(QUESTION, QUESTION, answer(), True, evidence_selection(DOCS[1:]))
        self.assertEqual((outcome['claims'][0]['status'], outcome['claims'][0]['path']), ('supported', 'translated'))
        self.assertEqual(checked._nli_support([('premise', 'hypothesis')]), {})
        long_pair = (' '.join(['word'] * 600), 'hypothesis')
        self.assertEqual(checked._nli_support([long_pair]), {})

    def test_judge_quote_of_a_bound_table_row_still_enforces_row_flags(self):
        row = 'Đối tượng: Người cao tuổi | Glucose trước ăn (mg/dL): 90 | Glucose sau ăn (mg/dL): 130'
        docs = [{'citation_id': 1, 'chunk_id': 'tbl', 'title': 'Bảng mục tiêu glucose', 'language': 'vi', 'text': row}]
        sel = evidence_selection(docs)
        wrong_col = 'Người cao tuổi có glucose trước ăn 130 mg/dL và sau ăn 90 mg/dL.'
        plan = gate.plan_claim(wrong_col, wrong_col, sel)
        self.assertEqual(plan['binding']['status'], 'bound')
        record = ClaimGate._judge_record(plan, {'label': 'supported', 'source': 1, 'quote': row}, sel)
        self.assertIn('value_in_wrong_column', record['failures'])
        self.assertFalse(record['accepted'])
        negated = 'Người cao tuổi không có glucose trước ăn 90 mg/dL và sau ăn 130 mg/dL.'
        plan_neg = gate.plan_claim(negated, negated, sel)
        record_neg = ClaimGate._judge_record(plan_neg, {'label': 'supported', 'source': 1, 'quote': row}, sel)
        self.assertIn('negation_not_in_row', record_neg['failures'])
        self.assertFalse(record_neg['accepted'])

    def test_judgeable_allows_english_bound_claim_when_vietnamese_table_is_unbound(self):
        claim = {'binding': {'status': 'unbound'}}
        en_prose = {'label': 'not_supported', 'reason': 'translation_not_equivalent',
                    'translation': {'binding': 'not_table'}}
        en_table = {'label': 'not_supported', 'reason': 'translation_not_equivalent',
                    'translation': {'binding': 'bound'}}
        en_unbound = {'label': 'not_supported', 'reason': 'translation_not_equivalent',
                      'translation': {'binding': 'unbound'}}
        vi_only = {'label': 'not_supported', 'reason': 'table_row_unbound'}
        self.assertEqual(ClaimGate._judgeable(claim, en_prose), 'confirm')
        self.assertEqual(ClaimGate._judgeable(claim, en_table), 'confirm')
        self.assertIsNone(ClaimGate._judgeable(claim, en_unbound))
        self.assertIsNone(ClaimGate._judgeable(claim, vi_only))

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
