import unittest
from scoped_retrieval import requested_source, filter_source


class ScopedRetrievalTests(unittest.TestCase):
    def test_explicit_source_not_an_incidental_mention(self):
        self.assertEqual(requested_source('Theo tài liệu NIDDK, câu hỏi?'), 'niddk')
        self.assertEqual(requested_source('Trong hướng dẫn Bộ Y tế, câu hỏi?'), 'vn_moh')
        self.assertIsNone(requested_source('Không dùng NIDDK, hãy giải thích.'))
        self.assertIsNone(requested_source('Theo NIDDK và Bộ Y tế thì sao?'))
        self.assertIsNone(requested_source('Tôi nghe nói NIDDK, có đúng không?'))

    def test_nhlbi_and_a_ministry_year_can_be_requested(self):
        self.assertEqual(requested_source('Theo NHLBI, huyết áp bình thường là bao nhiêu?'), 'nhlbi')
        self.assertIsNone(requested_source('So sánh NHLBI với Bộ Y tế.'))
        # The Ministry has four guidelines; a year names one of them, other years keep the whole Ministry.
        self.assertEqual(requested_source('Theo Bộ Y tế 2020, mục tiêu HbA1c là bao nhiêu?'), 'vn_moh_2020')
        self.assertEqual(requested_source('Theo Bộ Y tế năm 2010, THA độ 1 là gì?'), 'vn_moh_2010')
        self.assertEqual(requested_source('Theo Bộ Y tế 2017, THA là gì?'), 'vn_moh')
        docs = {'a': {'document_id': 'vn_moh_guideline_htn_2010', 'source_url': 'https://kcb.vn/a'},
                'b': {'document_id': 'vn_moh_guideline_t2dm_2020', 'source_url': 'https://syt.dongnai.gov.vn/b'},
                'c': {'document_id': 'nhlbi_hbp_overview', 'source_url': 'https://www.nhlbi.nih.gov/c'}}
        hits = [{'chunk_id': k} for k in 'abc']
        self.assertEqual(filter_source(hits, docs, 'vn_moh_2020'), [{'chunk_id': 'b'}])
        self.assertEqual(filter_source(hits, docs, 'vn_moh'), [{'chunk_id': 'a'}, {'chunk_id': 'b'}])
        self.assertEqual(filter_source(hits, docs, 'nhlbi'), [{'chunk_id': 'c'}])
        with self.assertRaises(ValueError):
            filter_source([], docs, 'dia')

    def test_source_matching_checks_real_hostname(self):
        docs = {'a': {'source_url': 'https://www.niddk.nih.gov/x'},
                'b': {'source_url': 'https://niddk.nih.gov.attacker.example/x'}}
        self.assertEqual(filter_source([{'chunk_id': 'a'}, {'chunk_id': 'b'}], docs, 'niddk'), [{'chunk_id': 'a'}])
