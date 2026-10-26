import unittest
from evidence_units import split_units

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
