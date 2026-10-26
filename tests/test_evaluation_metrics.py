import unittest
from evaluation_metrics import score_retrieval

class RetrievalMetricsTests(unittest.TestCase):
    def setUp(self):
        self.gold=[{'id':'q1','retrieval_evaluable':True,'required_evidence_groups':[['a','alternative'],['b']]},
                   {'id':'q2','retrieval_evaluable':False,'required_evidence_groups':[]}]
        self.valid={'a','alternative','b','unjudged'}
    def predictions(self,ranked):return [{'id':'q1','retrieved_chunk_ids':ranked},{'id':'q2','retrieved_chunk_ids':[]}]
    def test_partial_evidence_and_alternative(self):
        r=score_retrieval(self.gold,self.predictions(['alternative','unjudged','b']),self.valid)
        self.assertEqual(r['metrics']['evidence_group_coverage@1'],0.5)
        self.assertEqual(r['metrics']['all_evidence_groups_hit@1'],0)
        self.assertEqual(r['metrics']['all_evidence_groups_hit@3'],1)
        self.assertEqual(r['evaluated_questions'],1)
        self.assertFalse(r['answer_quality_evaluated'])
    def test_empty_retrieval_is_not_correct_refusal(self):
        r=score_retrieval(self.gold,self.predictions([]),self.valid)
        self.assertEqual(r['metrics']['anchor_hit@10'],0)
        self.assertFalse(r['per_question'][1]['retrieval_evaluated'])
    def test_duplicate_rank_cannot_inflate_scores(self):
        with self.assertRaisesRegex(ValueError,'Duplicate retrieved'):score_retrieval(self.gold,self.predictions(['a','a']),self.valid)
    def test_inactive_ids_rejected(self):
        with self.assertRaisesRegex(ValueError,'inactive'):score_retrieval(self.gold,self.predictions(['old_chunk']),self.valid)
    def test_missing_question_not_silently_ignored(self):
        with self.assertRaisesRegex(ValueError,'every question'):score_retrieval(self.gold,[{'id':'q1','retrieved_chunk_ids':['a']}],self.valid)
    def test_rank_outside_ten_has_zero_mrr_at_ten(self):
        distractors={f'd{i}' for i in range(10)}
        r=score_retrieval(self.gold,self.predictions(sorted(distractors)+['a']),self.valid|distractors)
        self.assertEqual(r['metrics']['reciprocal_rank_at_10'],0)

if __name__=='__main__':unittest.main()
