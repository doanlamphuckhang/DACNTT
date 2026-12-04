"""Regression tests for Claim Gate (demo fixes, review regressions, translation and negation invariants)."""

import unittest
from dacntt.verification import gate
from dacntt.verification.pipeline import ClaimGate
from dacntt.verification.pipeline import evidence_selection
from colab.benchmark import benchmark
from test_colab import CLAIM_EN, CLAIM_VI, DOCS, QUESTION, FakeNLI, FakeTranslator
from dacntt.verification.pipeline import MEANING_CONTROLS, GeneratorTranslator


# Demo answer regressions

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


# Review regressions

TICKET = 'Loại vé: Vé thường | Thời hạn (ngày): 10'


TICKET_QUESTION = 'Vé thường có thời hạn bao lâu?'


FAITHFUL = 'Vé thường có thời hạn 10 ngày.'


class ScriptedNLI:
    def __init__(self, supported=(), max_pair_length=None, truncate_probes=False):
        self.supported = set(supported)
        self.max_pair_length = max_pair_length
        self.truncate_probes = truncate_probes
        self.calls = []

    def count(self, premise, hypothesis):
        return self.max_pair_length(premise, hypothesis) if self.max_pair_length else 20

    def check_padding_contract(self):
        return {'padding_invariance': True}

    def probabilities(self, pairs):
        self.calls.extend(pairs)
        probes = {(p['premise'], p['hypothesis']): p for p in gate.PROBES}
        result = []
        for pair in pairs:
            probe = probes.get(pair)
            supported = probe['expected'] == 'supported' if probe else pair[1] in self.supported
            result.append([0.95, 0.03, 0.02] if supported else [0.04, 0.90, 0.06])
        return result[:1] if self.truncate_probes else result


def documents(text):
    return [{'citation_id': 1, 'chunk_id': 'synthetic-ticket', 'title': 'Bảng thông tin',
             'language': 'vi', 'text': text}]


class ReviewedGateTests(unittest.TestCase):
    def verify(self, text, answer, question=TICKET_QUESTION, backend=None, model_question=None):
        verifier = ClaimGate(backend or ScriptedNLI())
        return verifier.verify(question, model_question or question, answer, True, evidence_selection(documents(text)))

    def test_neutral_nli_cannot_validate_footnote_inversion_or_text_column_swap(self):
        cases = [
            (TICKET + '\n* Vé thường không dùng vào buổi tối.',
             'Vé thường có thời hạn 10 ngày, dùng vào buổi tối.'),
            ('Người gửi: An | Người nhận: Bình | Thời hạn (ngày): 10',
             'Người gửi Bình, người nhận An, thời hạn 10 ngày.'),
            (TICKET, FAITHFUL),
        ]
        for source, answer in cases:
            with self.subTest(answer=answer):
                result = self.verify(source, answer)
                self.assertEqual((result['state'], result['reason']), ('fallback', 'claim_not_verified'))
                self.assertEqual(result['claims'][0]['rule'], 'bound_row_requires_entailment')
                self.assertIsNone(result['blocks'])
                self.assertFalse(result['spans'])

    def test_entailed_table_answer_keeps_verified_citations_and_notes(self):
        source = TICKET + '\n* Chỉ dùng vào ngày thường.'
        backend = ScriptedNLI(supported=[FAITHFUL])
        result = self.verify(source, FAITHFUL, backend=backend)
        self.assertEqual(result['state'], 'verified_answer')
        self.assertEqual(result['blocks'][0]['sentences'][0]['citations'], [1])
        self.assertTrue(result['spans'][1])
        scored = [(p, h) for p, h in backend.calls if h == FAITHFUL]
        self.assertTrue(scored)
        self.assertTrue(all('Chỉ dùng vào ngày thường.' in p for p, _ in scored))

    def test_question_and_rewrite_numbers_are_not_evidence_even_with_entailment(self):
        answer = 'Vé thường có thời hạn 10 ngày cho 99 người.'
        asked = 'Vé thường dùng cho 99 người thì thời hạn là bao lâu?'
        for question, rewritten in ((asked, asked), (TICKET_QUESTION, asked)):
            with self.subTest(question=question):
                result = self.verify(TICKET, answer, question, ScriptedNLI(supported=[answer]), rewritten)
                self.assertEqual((result['state'], result['reason']), ('fallback', 'deterministic_checks'))
                self.assertEqual(result['check']['numbers_not_in_evidence'], ['99'])

    def test_number_from_another_document_cannot_support_bound_row(self):
        answer = 'Vé thường có thời hạn 10 ngày cho 99 người.'
        selection = evidence_selection(documents(TICKET) + [
            {'citation_id': 2, 'chunk_id': 'unrelated', 'title': 'Storage', 'language': 'en',
             'text': 'The storage room has 99 boxes.'}])
        verifier = ClaimGate(ScriptedNLI(supported=[answer]))
        result = verifier.verify(TICKET_QUESTION, TICKET_QUESTION, answer, True, selection)
        self.assertEqual(result['reason'], 'claim_inconsistent_with_source')
        self.assertIn('number_not_in_premise', result['claims'][0]['flags'])

    def test_overlong_notes_are_never_removed_before_verification(self):
        source = TICKET + '\n* Vé thường không dùng vào buổi tối.'
        backend = ScriptedNLI(supported=[FAITHFUL],
                              max_pair_length=lambda p, h: 513 if 'buổi tối' in p else 20)
        result = self.verify(source, FAITHFUL, backend=backend)
        self.assertEqual((result['state'], result['reason']), ('fallback', 'premise_exceeds_nli_window'))
        self.assertFalse(any(h == FAITHFUL for _, h in backend.calls))

    def test_long_candidate_does_not_erase_short_evidence_for_every_claim(self):
        claims = [f'Phòng đọc số {i} mở cửa vào ngày thường.' for i in range(1, 8)]
        extra = 'Đoạn bổ sung: ' + 'thông tin khác ' * 25 + '.'
        for same_document in (True, False):
            with self.subTest(same_document=same_document):
                docs = documents('\n'.join(claims + ([extra] if same_document else [])))
                if not same_document:
                    docs += [{'citation_id': 2, 'chunk_id': 'extra', 'title': 'Phụ lục',
                              'language': 'vi', 'text': extra}]
                backend = ScriptedNLI(supported=claims,
                                      max_pair_length=lambda p, h: 513 if 'Đoạn bổ sung' in p else 512)
                result = ClaimGate(backend).verify(TICKET_QUESTION, TICKET_QUESTION, '\n'.join(claims), True,
                                                   evidence_selection(docs))
                self.assertEqual((result['state'], result['reason']), ('verified_answer', 'all_claims_supported'))
                self.assertEqual(len(result['claims']), 7)
                scored = [(p, h) for p, h in backend.calls if h in claims]
                self.assertTrue(scored)
                self.assertFalse(any('Đoạn bổ sung' in p for p, _ in scored))
                self.assertTrue(all(c['premise_window']['omitted'] for c in result['claims']))

    def test_short_unrelated_evidence_cannot_replace_overlong_support(self):
        answer = 'Phòng đọc mở cửa vào ngày thường.'
        source = 'Đoạn bổ sung: ' + answer + '\nThư viện có cửa sổ.'
        backend = ScriptedNLI(max_pair_length=lambda p, h: 513 if 'Đoạn bổ sung' in p else 20)
        result = self.verify(source, answer, backend=backend)
        self.assertEqual((result['state'], result['reason']), ('fallback', 'claim_not_verified'))
        self.assertIsNone(result['blocks'])

    def test_all_overlong_prose_still_falls_back_without_scoring(self):
        source = 'Phòng đọc mở cửa vào ngày thường.'
        answer = 'Vào ngày thường, phòng đọc có mở cửa đón khách.'
        backend = ScriptedNLI(supported=[answer], max_pair_length=lambda p, h: 513)
        result = self.verify(source, answer, backend=backend)
        self.assertEqual((result['state'], result['reason']), ('fallback', 'premise_exceeds_nli_window'))
        self.assertFalse(any(h == answer for _, h in backend.calls))

    def test_a_copied_sentence_needs_no_score_however_long_it_is(self):
        # The copy rule reads no NLI score, so a sentence too long for the window is still its own copy.
        source = 'Phòng đọc mở cửa vào ngày thường.'
        backend = ScriptedNLI(max_pair_length=lambda p, h: 513)
        result = self.verify(source, source, backend=backend)
        self.assertEqual((result['state'], result['reason']), ('verified_answer', 'all_claims_supported'))
        self.assertEqual(result['claims'][0]['rule'], 'copied_source_unit')
        self.assertEqual(result['claims'][0]['top_premises'][0]['unscored'], 'copy_exceeds_nli_window')
        self.assertFalse(any(h == source for _, h in backend.calls))
        # A changed number is no copy: the sentence stays outside the window and the claim unconfirmed.
        changed = self.verify('Phòng đọc mở cửa 5 ngày mỗi tuần.', 'Phòng đọc mở cửa 6 ngày mỗi tuần.', backend=backend)
        self.assertEqual(changed['state'], 'fallback')

    def test_missing_language_is_distinct_from_overlong_evidence(self):
        answer = 'Phòng đọc mở cửa vào ngày thường.'
        docs = [{'citation_id': 1, 'chunk_id': 'english', 'title': 'Library', 'language': 'en',
                 'text': 'The reading room opens on weekdays.'}]
        result = ClaimGate(ScriptedNLI()).verify(TICKET_QUESTION, TICKET_QUESTION, answer, True, evidence_selection(docs))
        self.assertEqual((result['state'], result['reason']), ('fallback', 'no_same_language_evidence'))

    def test_window_failure_does_not_hide_other_unverified_claims(self):
        short = 'Phòng đọc mở cửa vào ngày thường.'
        source = 'Thư viện tổ chức các hoạt động đọc sách vào ngày nghỉ.'
        long = 'Vào ngày nghỉ, thư viện có tổ chức các hoạt động đọc sách.'
        backend = ScriptedNLI(max_pair_length=lambda p, h: 513 if h == long else 20)
        # Both claims paraphrase their source; a word for word copy would be supported without NLI, whatever its
        # length.
        result = self.verify(short + '\n' + source, 'Phòng đọc mở vào các ngày thường.\n' + long, backend=backend)
        self.assertEqual(result['state'], 'fallback')
        self.assertEqual(result['failure_counts'], {'claim_not_verified': 1, 'premise_exceeds_nli_window': 1})
        self.assertEqual(result['claims'][1]['reason'], 'premise_exceeds_nli_window')
        self.assertEqual(result['claims'][1]['premise_window']['kept'], 0)

    def test_identical_back_translation_is_equivalent(self):
        from dacntt.verification.pipeline import equivalent
        weak = [0.61, 0.19, 0.2]
        source = 'Khách từ 65 tuổi trở lên được giảm giá vé.'
        self.assertTrue(equivalent(weak, weak, source, source.lower()))
        self.assertFalse(equivalent(weak, weak, source, 'Khách từ 65 tuổi được giảm giá.'))
        self.assertFalse(equivalent(weak, weak))

    def test_partial_startup_probes_disable_answer_display(self):
        backend = ScriptedNLI(supported=[FAITHFUL], truncate_probes=True)
        answer = FAITHFUL + ' Loại vé thường được ghi trong bảng thông tin.'
        result = self.verify(TICKET, answer, backend=backend)
        self.assertFalse(result['contract_passed'])
        self.assertEqual((result['state'], result['reason']), ('fallback', 'verifier_contract_failed'))
        self.assertEqual(len(backend.calls), len(gate.PROBES))


# Translation path and negation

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
        # No clause of the loose passage states what the claim states, so its other negation flips nothing.
        for premise, relation, flipped in ((loose, 'closest', False), (copy, 'differs', True)):
            planned = {'hypothesis': claim, 'premises': [{'kind': 'unit', 'text': premise}], 'binding': {'status': 'not_table'}}
            scored = [{'kind': 'unit', 'citation_id': 1, 'unit_index': 0, 'probs': [0.64, 0.36, 0.0],
                       'flags': gate.premise_flags(claim, {'kind': 'unit', 'text': premise})}]
            self.assertEqual('polarity_flipped' in scored[0]['flags'], flipped)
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
        from dacntt.guardrails.checks import check_answer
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
