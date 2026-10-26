import unittest
from multilingual_retrieval import rank_parents, reciprocal_rank_fusion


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
