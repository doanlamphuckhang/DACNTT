"""Unit tests for dacntt.retrieval (BM25, multilingual RRF fusion, and source scoping)."""

import math
import unittest
import unicodedata
from dacntt.retrieval.bm25 import BM25, tokenize
from dacntt.retrieval.fusion import rank_parents, reciprocal_rank_fusion
from dacntt.retrieval.scoping import requested_source, filter_source


# BM25

def chunk(cid, text):
    return {'chunk_id': cid, 'text': text}


class BM25Tests(unittest.TestCase):
    def test_formula_and_length_normalization(self):
        index = BM25([chunk('short', 'insulin'), chunk('long', 'insulin glucose glucose')])
        hits = index.search('insulin')
        expected = math.log(1 + .5 / 2.5) * 2.2 / (1 + 1.2 * (.25 + .75 / 2))
        self.assertEqual(hits[0]['chunk_id'], 'short')
        self.assertAlmostEqual(hits[0]['score'], expected)

    def test_unicode_and_numbers(self):
        text = 'ĐƯỜNG HbA1c 7.5 6,4'
        self.assertEqual(tokenize(text), tokenize(unicodedata.normalize('NFD', text)))
        self.assertIn('7.5', tokenize(text))
        self.assertNotEqual(tokenize('đường'), tokenize('duong'))

    def test_empty_unknown_and_query_repetition(self):
        index = BM25([chunk('a', 'insulin')])
        self.assertEqual(index.search('unseen'), [])
        self.assertEqual(index.search(''), [])
        self.assertEqual(BM25([]).search('insulin'), [])
        self.assertEqual(index.search('insulin'), index.search('insulin insulin'))

    def test_deterministic_tie_and_top_k(self):
        index = BM25([chunk('z', 'glucose'), chunk('a', 'glucose')])
        self.assertEqual(index.search('glucose', 1)[0]['chunk_id'], 'a')

    def test_reject_invalid_input(self):
        with self.assertRaises(ValueError):
            BM25([chunk('a', 'x'), chunk('a', 'y')])
        with self.assertRaises(ValueError):
            BM25([], b=2)
        with self.assertRaises(ValueError):
            BM25([]).search('x', 0)


# Multilingual retrieval

class MultilingualRetrievalTests(unittest.TestCase):
    def test_window_parent_dedup_and_negative_similarity(self):
        hits = rank_parents([-.5, -.2, -.3], [{'chunk_id': 'a'}, {'chunk_id': 'a'}, {'chunk_id': 'b'}])
        self.assertEqual([h['chunk_id'] for h in hits], ['a', 'b'])
        self.assertEqual(hits[0]['score'], -.2)

    def test_rrf_uses_rank_not_incompatible_score_scales(self):
        hits = reciprocal_rank_fusion([['a', 'b'], ['b', 'c']])
        self.assertEqual(hits[0]['chunk_id'], 'b')
        self.assertAlmostEqual(hits[0]['score'], 1 / 62 + 1 / 61)
        self.assertEqual(reciprocal_rank_fusion([[], []]), [])

    def test_invalid_inputs_fail_closed(self):
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([['a', 'a']])
        with self.assertRaises(ValueError):
            rank_parents([float('nan')], [{'chunk_id': 'a'}])


# Source scope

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


if __name__ == '__main__':
    unittest.main()
