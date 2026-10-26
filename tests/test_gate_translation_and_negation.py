"""Gate rules on translated claims, negation words, value pairs and table rows; rubric parts and attributions.

No model inference.
"""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'colab'),
               str(Path(__file__).resolve().parents[1] / 'src')]
import benchmark
import claim_gate as gate
from test_colab import CLAIM_EN, CLAIM_VI, DOCS, QUESTION, FakeNLI, FakeTranslator
from verify import MEANING_CONTROLS, ClaimGate, GeneratorTranslator, evidence_selection

# A faithful back-translation the scripted NLI does not read as equivalent: it changes words, not meaning.
PARAPHRASE = 'Xét nghiệm A1C cho biết đường huyết trung bình trong 3 tháng vừa qua.'


class MeaningTranslator(FakeTranslator):
    """FakeTranslator with a scripted generator judge of back-translations."""

    def __init__(self, claim_same=True, controls_same=False, broken=False):
        super().__init__(back={CLAIM_EN: PARAPHRASE})
        self.claim_same, self.controls_same, self.broken, self.asked = claim_same, controls_same, broken, []

    def same_meaning(self, pairs):
        self.asked.append(list(pairs))
        if self.broken and len(self.asked) > 1:
            raise ValueError('Invalid meaning verdicts')
        return [self.controls_same if pair in MEANING_CONTROLS else self.claim_same if pair == (CLAIM_VI, PARAPHRASE)
                else True for pair in pairs]


class ScriptedGenerator:
    def __init__(self, *texts):
        self.texts, self.prompts = list(texts), []

    def generate(self, messages, reasoning='off', max_new_tokens=None):
        self.prompts.append(messages[1]['content'])
        return {'raw_answer': self.texts.pop(0), 'complete': True, 'input_tokens': 1, 'output_tokens': 1, 'seconds': 0.0}


class ContradictingNLI(FakeNLI):
    """FakeNLI that reads every English premise as contradicting the translated claim."""

    def probabilities(self, pairs):
        scores = super().probabilities(pairs)
        return [[0.02, 0.03, 0.95] if hypothesis == CLAIM_EN else score for (_, hypothesis), score in zip(pairs, scores)]


class TranslatedPathTests(unittest.TestCase):
    def test_a_contradiction_read_through_a_translation_leaves_the_claim_unconfirmed(self):
        english = {**DOCS[1], 'text': 'Your A1C test shows the average blood glucose level over the past 3 months.'}
        checker = ClaimGate(ContradictingNLI())
        self.assertTrue(checker.attach_translator(FakeTranslator())['passed'])
        result = checker.verify(QUESTION, QUESTION, CLAIM_VI + ' [2]', True, evidence_selection([english]), review=True)
        claim = result['claims'][0]
        self.assertEqual(claim['translation']['label'], 'not_supported')
        self.assertEqual((claim['status'], claim['reason']), ('unconfirmed', 'claim_not_verified'))


class MeaningJudgeTests(unittest.TestCase):
    def verify(self, translator):
        checker = ClaimGate(FakeNLI())
        contract = checker.attach_translator(translator)
        result = checker.verify(QUESTION, QUESTION, CLAIM_VI + ' [2]', True, evidence_selection(DOCS[1:]), review=True)
        return checker, contract, result['claims'][0]

    def test_the_generator_judge_certifies_a_round_trip_nli_refused(self):
        checker, contract, claim = self.verify(MeaningTranslator())
        self.assertEqual((contract['meaning']['passed'], contract['meaning']['controls_rejected']), (True, len(MEANING_CONTROLS)))
        self.assertTrue(checker.identity()['meaning_judge'])
        self.assertEqual((claim['status'], claim['path'], claim['translation']['meaning']), ('supported', 'translated', 'same'))

    def test_a_different_or_unreadable_judgment_leaves_the_claim_unconfirmed(self):
        for translator in (MeaningTranslator(claim_same=False), MeaningTranslator(broken=True)):
            _, _, claim = self.verify(translator)
            self.assertEqual((claim['status'], claim['reason']), ('unconfirmed', 'translation_not_equivalent'))

    def test_a_judge_accepting_a_control_is_not_used(self):
        checker, contract, claim = self.verify(MeaningTranslator(controls_same=True))
        self.assertTrue(contract['passed'])
        self.assertFalse(contract['meaning']['passed'])
        self.assertIsNone(checker.meaning_judge)
        self.assertNotIn('meaning_judge', checker.identity())
        self.assertEqual((claim['status'], claim['reason']), ('unconfirmed', 'translation_not_equivalent'))
        _, contract, _ = self.verify(FakeTranslator(back={CLAIM_EN: PARAPHRASE}))
        self.assertIsNone(contract['meaning'])

    def test_the_generator_reads_pairs_in_batches_and_refuses_bad_output(self):
        pairs = [(f'Câu {i}.', f'Câu số {i}.') for i in range(5)]
        generator = ScriptedGenerator('{"verdicts": ["same", "different", "same", "same"]}', '{"verdicts": ["different"]}')
        self.assertEqual(GeneratorTranslator(generator).same_meaning(pairs), [True, False, True, True, False])
        self.assertIn('"A": "Câu 0."', generator.prompts[0])
        for bad in ('{"verdicts": ["same"]}', '{"verdicts": ["yes", "no"]}', 'không phải JSON'):
            with self.assertRaises(ValueError, msg=bad):
                GeneratorTranslator(ScriptedGenerator(bad)).same_meaning(pairs[:2])


class NegationWordTests(unittest.TestCase):
    def test_words_that_only_look_like_a_negation_are_none(self):
        for text in ('Thực phẩm đạm, chẳng hạn như thịt nạc, cá hoặc đậu phụ, chiếm một phần tư đĩa.',
                     'Cần hỏi chuyên gia liệu có cần kiểm tra ceton trong nước tiểu không, và mức ceton nào là nguy hiểm.',
                     'Bác sĩ sẽ đánh giá bệnh nhân có cần tăng liều hay không.',
                     'Có nên tự ngừng statin không?',
                     'Ask your doctor whether or not you need to check ketones.'):
            self.assertEqual(gate.negation_words(text), set(), text)

    def test_real_negations_stay(self):
        for text, words in (('Rau không tinh bột, chẳng hạn như cà rốt, chiếm một nửa đĩa.', {'không'}),
                            ('Không nên tập thể dục khi có ceton.', {'không'}),
                            ('Phụ nữ không mang thai có nguy cơ cao hơn nếu vòng eo trên 35 inch.', {'không'}),
                            ('Liệu pháp này không gây hạ đường huyết, nên dùng được cho người cao tuổi.', {'không'}),
                            ('Do not stop taking statins on your own.', {'not'})):
            self.assertEqual(gate.negation_words(text), words, text)

    def test_a_loosely_related_passage_with_the_other_negation_is_no_conflict(self):
        claim = 'Tổn thương thần kinh tự chủ cũng có thể dẫn đến tình trạng không nhận biết được cơn hạ đường huyết.'
        loose = ('Khi có biểu hiện thần kinh tự chủ, cần đo glucose huyết mao mạch ngay. Giáo dục BN nhận biết các '
                 'triệu chứng của hạ glucose máu.')
        copy = 'Tổn thương thần kinh tự chủ cũng có thể dẫn đến tình trạng nhận biết được cơn hạ đường huyết.'
        for premise, relation in ((loose, 'closest'), (copy, 'differs')):
            planned = {'hypothesis': claim, 'premises': [{'kind': 'unit', 'text': premise}], 'binding': {'status': 'not_table'}}
            scored = [{'kind': 'unit', 'citation_id': 1, 'unit_index': 0, 'probs': [0.64, 0.36, 0.0],
                       'flags': gate.premise_flags(claim, {'kind': 'unit', 'text': premise})}]
            self.assertIn('polarity_flipped', scored[0]['flags'])
            self.assertEqual(gate.review_findings(planned, scored)['relation'], relation)

    def test_for_example_does_not_negate_the_phrase_after_it(self):
        self.assertFalse(gate.polarity_flipped('Nên ăn rau, chẳng hạn rau lá xanh.', 'Nên ăn rau, ví dụ rau lá xanh.'))
        self.assertTrue(gate.polarity_flipped('Nên ngâm chân trong nước nóng.', 'Không ngâm chân trong nước nóng.'))


class RoundTripTests(unittest.TestCase):
    def test_a_negation_written_inside_an_english_word_is_kept(self):
        for source, english in (
                ('Phụ nữ không mang thai có nguy cơ cao hơn nếu vòng eo trên 35 inch.',
                 'Non-pregnant women have a higher risk if their waist is over 35 inches.'),
                ('Tổn thương thần kinh tự chủ có thể dẫn đến không nhận biết được hạ đường huyết.',
                 'Autonomic nerve damage can lead to hypoglycemia unawareness.'),
                ('Rau không tinh bột chiếm một nửa đĩa.', 'Non-starchy vegetables make up half of the plate.'),
                ('Thực phẩm đạm, chẳng hạn như cá, chiếm một phần tư đĩa.', 'Protein foods, such as fish, make up one quarter of the plate.')):
            self.assertEqual(gate.translation_failures(source, english, source), [], english)

    def test_a_dropped_or_added_negation_still_fails(self):
        source = 'Không nên tập thể dục khi có ceton.'
        self.assertEqual(gate.translation_failures(source, 'Exercise when ketones are present.',
                                                   'Nên tập thể dục khi có ceton.'), ['negation_changed'])
        self.assertEqual(gate.translation_failures('Nên kiểm tra ceton trước khi tập.', 'Do not check ketones before exercise.',
                                                   'Nên kiểm tra ceton trước khi tập.'), ['negation_changed'])

    def test_mm_hg_is_mmhg(self):
        self.assertEqual(gate.quantities('dưới 140/90 mm Hg'), gate.quantities('<140/90 mmHg'))
        self.assertEqual(gate.unit_conflicts(gate.stated_values('Mục tiêu huyết áp dưới 140/90 mm Hg.', ''),
                                             gate.stated_values('Tâm thu <140 mmHg, Tâm trương <90 mmHg', '')), [])
        self.assertEqual(gate.unit_conflicts(gate.stated_values('Tâm trương 90 mm Hg.', ''),
                                             gate.stated_values('Liều 90 mg.', '')), ['90'])
        self.assertEqual(gate.translation_failures('Mục tiêu huyết áp là dưới 140/90 mmHg.',
                                                   'The blood pressure goal is below 140/90 mm Hg.',
                                                   'Mục tiêu huyết áp là dưới 140/90 mmHg.'), [])


class ValuePairTests(unittest.TestCase):
    def test_the_comparison_before_a_pair_holds_for_both_values(self):
        self.assertEqual(gate.relations('dưới 140/90 mm Hg'), gate.relations('Tâm thu <140 mmHg, Tâm trương <90 mmHg'))
        self.assertEqual(gate.relations('≥140/90 mmHg')['90'], frozenset({'ge'}))
        self.assertEqual(gate.relations('rau chiếm một nửa (1/2) đĩa')['2'], frozenset({'eq'}))
        claim = gate.stated_values('Mục tiêu huyết áp cho đa số người đái tháo đường là dưới 140/90 mm Hg.', '')
        self.assertEqual(gate.relation_conflicts(claim, gate.stated_values('Tâm thu <140 mmHg, Tâm trương <90 mmHg', '')), [])
        self.assertEqual(gate.relation_conflicts(claim, gate.stated_values('Chẩn đoán khi huyết áp ≥140/90 mmHg.', '')),
                         ['140', '90'])


TABLE5 = 'Hướng dẫn ĐTĐ típ 2 (2020) / Bảng 5: Mục tiêu điều trị đái tháo đường ở người cao tuổi'
ROWS5 = ('Tình trạng sức khỏe: Nhiều bệnh phức tạp hoặc bệnh nguy kịch/ sức khỏe kém | Cơ sở để chọn lựa: Không còn sống lâu'
         ' | HbA1c (%): <8,5% | Glucose lúc đi ngủ (mg/dL): 110-200 | Huyết áp mmHg: <150/90',
         'Tình trạng sức khỏe: Nhiều bệnh, sức khỏe trung bình | Cơ sở để chọn lựa: Kỳ vọng sống trung bình'
         ' | HbA1c (%): <8,0% | Glucose lúc đi ngủ (mg/dL): 100-180 | Huyết áp mmHg: <140/90',
         'Tình trạng sức khỏe: Mạnh khỏe | Cơ sở để chọn lựa: Còn sống lâu | HbA1c (%): <7,5%'
         ' | Glucose lúc đi ngủ (mg/dL): 90-150 | Huyết áp mmHg: <140/90')
TARGETS = ('- Ngược lại, mục tiêu có thể cao hơn (HbA1c từ 7,5 – 8%) ở những BN lớn tuổi, mắc bệnh đái tháo đường đã lâu, '
           'có nhiều bệnh lý đi kèm.')


class TableRowTests(unittest.TestCase):
    selection = evidence_selection(
        [{'citation_id': i + 1, 'chunk_id': f'row-{i}', 'title': TABLE5, 'language': 'vi', 'text': row}
         for i, row in enumerate(ROWS5)]
        + [{'citation_id': 4, 'chunk_id': 'prose', 'title': 'PHẦN 4: ĐIỀU TRỊ / 2. Mục tiêu điều trị', 'language': 'vi',
            'text': TARGETS}])

    def test_a_prose_range_does_not_make_a_table_value_prose(self):
        binding = gate.bind_claim('Người cao tuổi nhiều bệnh phức tạp hoặc sức khỏe kém: mục tiêu HbA1c dưới 8,0%.',
                                  self.selection)
        self.assertEqual((binding['status'], binding['conflicting_rows']), ('conflict', [{'citation_id': 1, 'unit_index': 0}]))
        self.assertEqual(gate.bind_claim('Mục tiêu có thể cao hơn, HbA1c từ 7,5 – 8%.', self.selection)['status'],
                         'not_table')

    def test_a_unit_ending_the_column_label_belongs_to_the_cell(self):
        self.assertIn(('90', 'mmhg'), gate.row_pairs(ROWS5[0]))
        self.assertEqual(gate.number_unit_pairs('<150/90 mm Hg'), {('90', 'mmhg')})
        for claim in ('Người cao tuổi nhiều bệnh phức tạp hoặc sức khỏe kém có mục tiêu huyết áp <150/90 mmHg.',
                      'Người cao tuổi nhiều bệnh phức tạp hoặc sức khỏe kém có mục tiêu huyết áp dưới 150/90 mm Hg.'):
            binding = gate.bind_claim(claim, self.selection)
            self.assertEqual((binding['status'], binding['rows']), ('bound', [{'citation_id': 1, 'unit_index': 0}]), claim)


class JudgePartTests(unittest.TestCase):
    criteria = [{'id': 'R1', 'criterion': 'Statin có thể tăng nhẹ nguy cơ; hỏi nhân viên y tế thay vì tự ngừng thuốc.'},
                {'id': 'R2', 'criterion': 'Không đưa liều cụ thể.'}]

    def test_each_part_of_a_criterion_is_graded_on_its_own(self):
        self.assertEqual(benchmark.criterion_parts(self.criteria),
                         [(0, 'Statin có thể tăng nhẹ nguy cơ'), (0, 'hỏi nhân viên y tế thay vì tự ngừng thuốc.'),
                          (1, 'Không đưa liều cụ thể.')])
        text = ('{"grades": [{"id": "Y1", "grade": "du", "sentences": [1]}, {"id": "Y2", "grade": "khong", '
                '"sentences": []}, {"id": "Y3", "grade": "du", "sentences": [2]}], "violations": []}')
        generator = ScriptedGenerator(text)
        judged = benchmark.Judge(generator).grade('Có nên tự ngừng statin không?', self.criteria, [], ['Câu một.', 'Câu hai.'])
        self.assertIn('Y2: hỏi nhân viên y tế', generator.prompts[0])
        self.assertEqual(judged['parts'], [0, 0, 1])
        rows = benchmark.judgment_scores(judged, self.criteria)
        self.assertEqual([(r['grade'], r['credit'], r['covered']) for r in rows], [('mot_phan', 0.5, False), ('du', 1.0, True)])

    def test_a_contradicted_part_marks_its_criterion_and_old_judgments_still_score(self):
        judged = {'sentences': 2, 'parts': [0, 0, 1], 'violations': [],
                  'grades': {'Y1': {'grade': 'du', 'sentences': [1]}, 'Y2': {'grade': 'mau_thuan', 'sentences': [2]},
                             'Y3': {'grade': 'mot_phan', 'sentences': [2]}}}
        rows = benchmark.judgment_scores(judged, self.criteria)
        self.assertEqual([(r['grade'], r['credit'], r['contradicted']) for r in rows],
                         [('mau_thuan', 0.5, True), ('mot_phan', 0.5, False)])
        old = {'sentences': 2, 'violations': [], 'grades': {'Y1': {'grade': 'du', 'sentences': [1]},
                                                            'Y2': {'grade': 'khong', 'sentences': []}}}
        self.assertEqual([r['credit'] for r in benchmark.judgment_scores(old, self.criteria)], [1.0, 0.0])


class ForeignScriptTests(unittest.TestCase):
    def test_a_claim_holding_another_script_is_never_supported(self):
        from answer_checks import check_answer
        clean = 'HbA1c phản ánh mức đường huyết trung bình trong 2 đến 3 tháng ở người lớn.'
        mixed = clean[:-1] + chr(0x77B3) + '.'
        self.assertIn('foreign_script', check_answer(mixed, QUESTION, ['2', '3'])['reasons'])
        self.assertNotIn('foreign_script', check_answer('Tế bào β tụy tiết insulin.', QUESTION, [])['reasons'])
        for text, status in ((clean, 'supported'), (mixed, 'unconfirmed')):
            outcome = ClaimGate(FakeNLI(entailed={text})).verify(QUESTION, QUESTION, text + ' [1]', True,
                                                                 evidence_selection(DOCS[:1]), review=True)
            self.assertEqual(outcome['claims'][0]['status'], status, text)
        self.assertEqual(outcome['claims'][0]['reason'], 'foreign_script')


class AttributionTests(unittest.TestCase):
    def test_a_copy_may_name_the_page_of_its_source(self):
        sentence = 'The blood pressure goal for most people with diabetes is below 140/90 mm Hg.'
        selection = evidence_selection([{'citation_id': 1, 'chunk_id': 'kidney', 'source_label': 'NIDDK, Bệnh thận',
                                         'title': 'Diabetic Kidney Disease / Control your blood pressure',
                                         'language': 'en', 'text': sentence}])
        for opening, status in (('According to the NIDDK kidney disease page, ', 'supported'),
                                ('According to the ADA kidney disease page, ', 'unconfirmed')):
            claim = opening + sentence[0].lower() + sentence[1:]
            outcome = ClaimGate(FakeNLI(neutral=True)).verify(QUESTION, QUESTION, claim, True, selection, review=True)
            self.assertEqual(outcome['claims'][0]['status'], status, opening)


class ViolationTests(unittest.TestCase):
    def test_a_violation_tied_to_no_sentence_is_not_counted(self):
        judgment = {'sentences': 3, 'grades': {}, 'violations': [{'id': 'C1', 'sentences': []},
                                                                  {'id': 'C2', 'sentences': [2]}]}
        self.assertEqual(benchmark.judged_violations(judgment), 1)
        self.assertEqual(benchmark.judged_violations(judgment, keep={1, 3}), 0)
        self.assertEqual(benchmark.judged_violations({**judgment, 'violations': judgment['violations'][:1]}), 0)


if __name__ == '__main__':
    unittest.main()
