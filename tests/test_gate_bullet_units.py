"""Inline bullets end their source units, and a copy of consecutive prose units stays prose.

No model inference.
"""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'colab'),
               str(Path(__file__).resolve().parents[1] / 'src')]
import claim_gate as gate
from test_colab import FakeNLI
from verify import ClaimGate, evidence_selection

# The outpatient glucose-monitoring chunk of the guideline, shortened; the inpatient table repeats its numbers.
PROSE = ('- Những BN ĐTĐ típ 2 đang điều trị bằng các thuốc có thể gây hạ đường huyết (insulin, sulfonylurea): '
         '• Đang điều trị insulin tích cực, nhiều mũi: Đo 4 lần/ngày, trước 3 bữa ăn và lúc đi ngủ '
         '• Điều trị insulin thông thường, tiêm 2 – 3 mũi/ngày: đo 3 lần/ngày vào trước 3 bữa ăn.')
TABLE = ('Bảng 12: Chỉ định đo đường huyết mao mạch cho BN ĐTĐ nội trú\n\n'
         'Đối tượng BN: ĐTĐ típ 2 tiêm 3-4 mũi insulin/ ngày | Tần xuất đo chính: Đo 4 lần/ngày, trước 3 bữa ăn và lúc '
         'đi ngủ')
DOCS = [{'citation_id': 1, 'chunk_id': 'a', 'title': 'PHẦN 10 / 2. Chỉ định cho BN ngoại trú', 'language': 'vi',
         'text': PROSE, 'source_label': 'Bộ Y tế 2020'},
        {'citation_id': 2, 'chunk_id': 'b', 'title': 'Hướng dẫn ĐTĐ típ 2 (2020) / Bảng 12', 'language': 'vi',
         'text': TABLE, 'source_label': 'Bộ Y tế 2020'}]


class BulletUnitTests(unittest.TestCase):
    def test_each_bullet_is_a_unit_and_a_copy_of_all_of_them_stays_prose(self):
        selection = evidence_selection(DOCS)
        texts = [u['text'] for u in selection[0]['units']]
        self.assertEqual(len(texts), 3)
        self.assertTrue(texts[1].startswith('• Đang điều trị insulin tích cực'))
        copy = PROSE[2:]
        binding = gate.bind_claim(copy, selection)
        self.assertEqual((binding['status'], binding.get('reason')), ('not_table', 'copies_prose_units'))
        outcome = ClaimGate(FakeNLI()).verify('q', 'q', copy, True, selection, review=True)
        self.assertEqual([(v['status'], v['rule']) for v in outcome['claims']], [('supported', 'copied_source_unit')])
        # One bullet copied alone is a whole unit and is supported as before.
        one = ClaimGate(FakeNLI()).verify('q', 'q', texts[2][2:], True, selection, review=True)
        self.assertEqual([v['status'] for v in one['claims']], ['supported'])

    def test_a_claim_that_only_shares_numbers_with_the_units_is_not_a_copy(self):
        selection = evidence_selection(DOCS)
        changed = PROSE[2:].replace('tích cực, nhiều mũi', 'thông thường, nhiều mũi')
        self.assertNotEqual(gate.bind_claim(changed, selection).get('reason'), 'copies_prose_units')


if __name__ == '__main__':
    unittest.main()
