import unittest

import answer_checks as checks

SELECTION = [{'citation_id': 1, 'title': 'Lịch A', 'units': [
    {'index': 0, 'text': 'Phòng A mở 8-17 giờ.', 'score': 0.9, 'reason': 'retrieved'}]},
    {'citation_id': 2, 'title': 'Lịch B', 'units': [
    {'index': 0, 'text': 'Phòng B mở 10 giờ.', 'score': 0.5, 'reason': 'retrieved'}]}]


class AnswerCheckTests(unittest.TestCase):
    def test_numbers_language_and_abstention(self):
        allowed = checks.evidence_numbers(SELECTION)
        self.assertEqual(allowed, {'8', '17', '10'})
        self.assertIn('number_not_in_evidence',
                      checks.check_answer('Phòng A mở lúc 9 giờ sáng.', 'Phòng A mở mấy giờ?', allowed)['reasons'])
        asked = checks.check_answer('Phòng A mở lúc 9 giờ sáng.', 'Có mở lúc 9 giờ không?', allowed)
        self.assertIn('number_not_in_evidence', asked['reasons'])
        self.assertEqual(asked['numbers_not_in_evidence'], ['9'])
        english = 'The library is open from eight to five every weekday and closed on Sunday.'
        self.assertIn('not_vietnamese', checks.check_answer(english, 'Hỏi', allowed)['reasons'])
        self.assertTrue(checks.check_answer('KHÔNG ĐỦ BẰNG CHỨNG.', 'Giá vé bao nhiêu?', allowed)['abstained'])
        self.assertIn('incomplete_generation', checks.check_answer('Phòng A mở', 'Hỏi', allowed, False)['reasons'])

    def test_lines_saying_one_point_lacks_evidence_are_removed(self):
        answer = 'Phòng A mở 8-17 giờ.\nVề giá vé: KHÔNG ĐỦ BẰNG CHỨNG'
        self.assertEqual(checks.split_abstentions(answer), ('Phòng A mở 8-17 giờ.', 1))
        self.assertEqual(checks.split_abstentions('Về giá vé: KHÔNG ĐỦ BẰNG CHỨNG'), (checks.ABSTAIN, 1))
        self.assertEqual(checks.split_abstentions('KHÔNG ĐỦ BẰNG CHỨNG.\nPhòng A mở 8-17 giờ.'),
                         ('Phòng A mở 8-17 giờ.', 1))
        self.assertEqual(checks.split_abstentions('Phòng A mở 8-17 giờ.'), ('Phòng A mở 8-17 giờ.', 0))

    def test_short_fragments_merge(self):
        self.assertEqual(len(checks.answer_sentences('Câu này đủ dài để đứng riêng. Có.')), 1)

    def test_a_semicolon_ends_a_claim(self):
        parts = checks.answer_sentences('Sau 15 phút cần thử lại glucose huyết mao mạch; nếu vẫn còn thấp thì điều trị nhắc lại.')
        self.assertEqual(parts, ['Sau 15 phút cần thử lại glucose huyết mao mạch;', 'nếu vẫn còn thấp thì điều trị nhắc lại.'])

    def test_value_with_glued_unit_is_a_number_and_names_are_not(self):
        self.assertEqual(checks.numbers('HbA1c < 7% (53mmol/mol), eGFR 1,73m2'), {'7', '53', '1.73'})
        self.assertEqual(checks.squash('  a \n  b '), 'a b')


if __name__ == '__main__':
    unittest.main()

    def test_semicolons_in_brackets_and_source_years(self):
        text = 'Truyền bicarbonate cho BN nhiễm toan lactic nặng (pH < 7,1; bicarbonate ≤ 6 mEq/L) khi có tổn thương thận.'
        self.assertEqual(checks.answer_sentences(text), [text])
        selection = [{'citation_id': 1, 'title': 'PHẦN 4', 'source': 'Bộ Y tế 2020', 'units': [{'text': 'Không có số.'}]}]
        self.assertIn('2020', checks.evidence_numbers(selection))
