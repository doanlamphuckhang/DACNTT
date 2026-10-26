import math
import unittest
import unicodedata
from bm25_retrieval import BM25, tokenize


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
