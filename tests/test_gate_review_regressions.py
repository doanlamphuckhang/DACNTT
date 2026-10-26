"""Synthetic integration regressions for the September 23 review; no model inference."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'src'),
               str(Path(__file__).resolve().parents[1] / 'colab')]
import claim_gate as gate
from verify import ClaimGate, evidence_selection


TICKET = 'Loại vé: Vé thường | Thời hạn (ngày): 10'
QUESTION = 'Vé thường có thời hạn bao lâu?'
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
    def verify(self, text, answer, question=QUESTION, backend=None, model_question=None):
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
        for question, rewritten in ((asked, asked), (QUESTION, asked)):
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
        result = verifier.verify(QUESTION, QUESTION, answer, True, selection)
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
                result = ClaimGate(backend).verify(QUESTION, QUESTION, '\n'.join(claims), True,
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
        result = ClaimGate(ScriptedNLI()).verify(QUESTION, QUESTION, answer, True, evidence_selection(docs))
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
        from verify import equivalent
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


if __name__ == '__main__':
    unittest.main()
