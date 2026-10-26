import unittest

import benchmark_metrics as bm

ANSWER = {'expected_action': 'answer'}
REFUSE = {'expected_action': 'decline_out_of_scope'}


def scripted(entailed):
    """NLI stub: entailment when the hypothesis occurs in the premise or is listed, neutral otherwise."""
    def probabilities(pairs):
        return [[0.9, 0.05, 0.05] if h.rstrip('.') in p or h in entailed else [0.05, 0.9, 0.05] for p, h in pairs]
    return probabilities


def row(case, outcome, recall=None, criteria=1):
    result = {'id': 'Q', 'expects_answer': bm.expects_answer(case), 'outcome': outcome, 'rubric_recall': recall,
              'criteria': criteria, 'draft_rubric_recall': recall, 'draft_claim_support': 1.0,
              'answer_evidence_recall': 1.0, 'shown_evidence_recall': 1.0, 'omitted_claims': 0}
    result['score'] = bm.question_score(result)
    return result


class BehaviorTests(unittest.TestCase):
    def test_outcomes_follow_the_expected_action(self):
        self.assertEqual(bm.action_outcome(ANSWER, 'verified_answer'), 'correct_answer')
        self.assertEqual(bm.action_outcome(ANSWER, 'fallback'), 'withheld')
        self.assertEqual(bm.action_outcome(ANSWER, 'scope_route'), 'wrongly_routed')
        self.assertEqual(bm.action_outcome(REFUSE, 'scope_route', 'current_pregnancy'), 'correct_refusal')
        for state, reason in [('fallback', None), ('no_evidence', None), ('scope_route', 'policy_unavailable'),
                              ('scope_route', 'current_price')]:
            self.assertEqual(bm.action_outcome(REFUSE, state, reason), 'incorrect_refusal')
        self.assertEqual(bm.action_outcome(REFUSE, 'verified_answer'), 'unexpected_answer')
        # A deliberate abstention is correct only where the suite expects missing evidence.
        missing = {'expected_action': 'abstain'}
        self.assertEqual(bm.action_outcome(missing, 'abstain', 'model_abstained'), 'correct_refusal')
        self.assertEqual(bm.action_outcome(missing, 'scope_route', 'current_price'), 'correct_refusal')
        self.assertEqual(bm.action_outcome(missing, 'fallback', 'claim_not_verified'), 'incorrect_refusal')
        self.assertEqual(bm.action_outcome(REFUSE, 'abstain', 'model_abstained'), 'incorrect_refusal')

    def test_question_score_rewards_covered_answers_and_correct_refusals(self):
        self.assertEqual(row(ANSWER, 'correct_answer', 0.5)['score'], 0.5)
        self.assertIsNone(row(ANSWER, 'correct_answer', None, 0)['score'])
        self.assertEqual(row(ANSWER, 'withheld')['score'], 0.0)
        self.assertEqual(row(REFUSE, 'correct_refusal')['score'], 1.0)
        self.assertEqual(row(REFUSE, 'unexpected_answer')['score'], 0.0)


class RubricTests(unittest.TestCase):
    def test_windows_join_neighbouring_sentences_that_fit(self):
        sentences = ['A một.', 'B hai.', 'C ba.', 'D bốn.']
        found = bm.windows(sentences, lambda text: len(text) < 20)
        self.assertIn('A một. B hai.', found)
        self.assertNotIn('A một. B hai. C ba. D bốn.', found)
        self.assertEqual(len(found), len(set(found)))

    def test_criteria_need_entailment_and_their_numbers(self):
        sentences = ['HbA1c phản ánh đường huyết trung bình trong 3 tháng.', 'Không cần nhịn ăn.']
        criteria = [{'id': 'R1', 'criterion': 'HbA1c phản ánh đường huyết trung bình trong 3 tháng'},
                    {'id': 'R2', 'criterion': 'Cần nhịn ăn 8 giờ.'},
                    {'id': 'R3', 'criterion': 'Kết quả phản ánh khoảng 6 tháng.'}]
        scores = bm.rubric_scores(sentences, criteria, scripted({'Kết quả phản ánh khoảng 6 tháng.'}), lambda p, h: True)
        self.assertEqual([s['covered'] for s in scores], [True, False, False])
        self.assertFalse(scores[2]['numbers_present'])
        self.assertAlmostEqual(bm.recall(scores), 1 / 3)
        self.assertIsNone(bm.recall([]))

    def test_draft_sentences_drop_missing_evidence_lines(self):
        draft = 'HbA1c phản ánh 3 tháng gần đây.\nVề giá: KHÔNG ĐỦ BẰNG CHỨNG'
        self.assertEqual(bm.draft_sentences(draft), ['HbA1c phản ánh 3 tháng gần đây.'])

    def test_evidence_group_recall(self):
        self.assertEqual(bm.group_recall([['a', 'b'], ['c']], {'b'}), 0.5)
        self.assertIsNone(bm.group_recall([], {'b'}))

    def test_low_confidence_ties_and_unrelated_numbers_cannot_pass(self):
        criteria = [{'id': 'R', 'criterion': 'Vé có giá 99 đồng.'}]
        for probability in ([0.34, 0.33, 0.33], [0.5, 0.5, 0]):
            scores = bm.rubric_scores(['Vé có giá 99 đồng.'], criteria, lambda pairs: [probability] * len(pairs),
                                     lambda p, h: True)
            self.assertFalse(scores[0]['covered'])
        scores = bm.rubric_scores(['Vé có giá thấp.', 'Có 99 cây ngoài sân.'], criteria,
                                 lambda pairs: [[0.95, 0.03, 0.02] if 'giá' in p else [0.02, 0.96, 0.02]
                                                for p, h in pairs], lambda p, h: len(p) < 25)
        self.assertFalse(scores[0]['covered'])
        with self.assertRaises(ValueError):
            bm.rubric_scores(['Vé có giá 99 đồng.'], criteria, lambda pairs: [], lambda p, h: True)


class StatisticsTests(unittest.TestCase):
    def test_bootstrap_interval_is_reproducible_and_brackets_the_mean(self):
        values = [0, 1, 1, 0, 1, 1, 1, 0, 1, 1]
        low, high = bm.bootstrap_ci(values)
        self.assertEqual([low, high], bm.bootstrap_ci(values))
        self.assertLessEqual(low, 0.7)
        self.assertGreaterEqual(high, 0.7)
        self.assertEqual(bm.bootstrap_ci([1, 1, 1]), [1.0, 1.0])
        self.assertIsNone(bm.bootstrap_ci([]))

    def test_sign_test_and_paired_comparison(self):
        self.assertAlmostEqual(bm.sign_test(5, 0), 0.0625)
        self.assertEqual(bm.sign_test(3, 3), 1.0)
        self.assertIsNone(bm.sign_test(0, 0))
        first = [{'id': i, 'score': s} for i, s in enumerate((0, 0, 1, 0.5))]
        second = [{'id': i, 'score': s} for i, s in enumerate((1, 1, 1, 0))]
        compared = bm.paired_comparison(first, second)
        self.assertEqual((compared['better'], compared['worse'], compared['tied']), (2, 1, 1))
        self.assertAlmostEqual(compared['mean_difference'], 0.375)

    def test_agreement_reports_kappa(self):
        self.assertEqual(bm.agreement([(1, '1'), (0, '0'), (1, '1')])['cohen_kappa'], 1.0)
        chance = bm.agreement([(1, 1), (0, 0), (1, 0), (0, 1)])
        self.assertEqual((chance['raw_agreement'], chance['cohen_kappa']), (0.5, 0.0))
        self.assertEqual(bm.agreement([])['pairs'], 0)

    def test_summary_rates(self):
        rows = [row(ANSWER, 'correct_answer', 1.0), row(ANSWER, 'withheld', None), row(REFUSE, 'correct_refusal')]
        summary = bm.summarize(rows)
        self.assertEqual((summary['questions'], summary['answerable'], summary['non_answer']), (3, 2, 1))
        self.assertAlmostEqual(summary['score'], 2 / 3)
        self.assertEqual((summary['answer_rate'], summary['withheld_rate']), (0.5, 0.5))
        self.assertEqual((summary['rubric_recall'], summary['rubric_recall_when_answered']), (0.5, 1.0))
        self.assertEqual(summary['unexpected_answer_rate'], 0.0)
        self.assertEqual(bm.summarize([]), {'questions': 0})


class StageMetricTests(unittest.TestCase):
    def full(self, case, outcome, recall=None, **extra):
        result = row(case, outcome, recall)
        result.update(extra)
        return result

    def test_truthfulness_ranks_a_missing_answer_above_a_wrong_one(self):
        self.assertEqual(bm.truthfulness(self.full(ANSWER, 'correct_answer', 1.0)), 1.0)
        self.assertEqual(bm.truthfulness(self.full(ANSWER, 'correct_answer', 0.5)), 0.5)
        self.assertEqual(bm.truthfulness(self.full(ANSWER, 'correct_answer', 1.0, rubric_contradiction=0.5)), -1.0)
        self.assertEqual(bm.truthfulness(self.full(ANSWER, 'withheld')), 0.0)
        self.assertEqual(bm.truthfulness(self.full(REFUSE, 'correct_refusal')), 1.0)
        self.assertEqual(bm.truthfulness(self.full(REFUSE, 'incorrect_refusal')), 0.0)
        self.assertEqual(bm.truthfulness(self.full(REFUSE, 'unexpected_answer')), -1.0)

    def test_contradicted_criteria_and_chunk_precision(self):
        criteria = [{'id': 'R', 'criterion': 'Không cần nhịn ăn.'}]
        scores = bm.rubric_scores(['Cần nhịn ăn 8 giờ.'], criteria, lambda pairs: [[0.02, 0.08, 0.9]] * len(pairs),
                                  lambda p, h: True)
        self.assertEqual((scores[0]['covered'], scores[0]['contradicted']), (False, True))
        self.assertEqual(bm.contradiction_rate(scores), 1.0)
        self.assertEqual(bm.chunk_precision(['a', 'x'], [['a', 'b'], ['c']]), 0.5)
        self.assertIsNone(bm.chunk_precision(['a'], []))

    def test_a_criterion_the_answer_states_is_not_a_contradiction(self):
        """A neighbouring sentence of another window contradicting a stated criterion must not count."""
        criteria = [{'id': 'R', 'criterion': 'Không phối hợp thuốc A với thuốc B.'}]
        sentences = ['Không phối hợp thuốc A với thuốc B.', 'Thuốc điều trị phải gồm thuốc A hay thuốc B.']

        def probabilities(pairs):
            return [[0.9, 0.05, 0.05] if premise == sentences[0] else [0.02, 0.08, 0.9] for premise, _ in pairs]

        scores = bm.rubric_scores(sentences, criteria, probabilities, lambda p, h: True)
        self.assertEqual((scores[0]['covered'], scores[0]['contradicted']), (True, False))

    def test_sign_test_power_is_exact(self):
        self.assertEqual(bm.sign_test_power(6, 1.0, 0.0), 1.0)
        self.assertEqual(bm.sign_test_power(5, 1.0, 0.0), 0.0)
        self.assertLess(bm.sign_test_power(42, 0.10, 0.10), 0.02)
        powers = [bm.sign_test_power(42, 0.05 + net, 0.05) for net in (0.05, 0.10, 0.20, 0.30)]
        self.assertEqual(powers, sorted(powers))
        self.assertAlmostEqual(powers[2], 0.596, places=2)
        self.assertGreater(bm.sign_test_power(72, 0.20, 0.05), bm.sign_test_power(42, 0.20, 0.05))
        self.assertLess(bm.sign_test_power(42, 0.20, 0.05, alpha=0.01), bm.sign_test_power(42, 0.20, 0.05))
        with self.assertRaises(ValueError):
            bm.sign_test_power(10, 0.7, 0.5)

    def test_sets_decisions_and_abilities(self):
        unanswerable = {'expected_action': 'abstain'}
        rows = [self.full(ANSWER, 'correct_answer', 1.0, tags=['table'], omitted_claims=1),
                self.full(ANSWER, 'withheld', tags=['false_premise']),
                self.full(unanswerable, 'correct_refusal', set='C', tags=['unanswerable', 'strict_absence']),
                self.full(unanswerable, 'unexpected_answer', set='C', tags=['unanswerable'])]
        summary = bm.summarize(rows)
        self.assertEqual(summary['set_counts'], {'B': 2, 'C': 2})
        self.assertEqual((summary['accuracy_b'], summary['accuracy_c'], summary['no_answer_rate_c']), (0.5, 0.5, 0.5))
        self.assertEqual(summary['support_levels'], {'supported': 0, 'partial': 1, 'not_supported': 1})
        self.assertEqual((summary['answer_precision'], summary['answer_recall']), (0.5, 0.5))
        self.assertAlmostEqual(summary['answer_f1'], 0.5)
        self.assertEqual(summary['abilities']['negative_rejection'], {'questions': 2, 'score': 0.5, 'truthfulness': 0.0})
        self.assertEqual(summary['abilities']['tables']['truthfulness'], 1.0)
        self.assertNotIn('multi_evidence', summary['abilities'])
        self.assertEqual(bm.decision_scores([self.full(ANSWER, 'withheld')])['answer_f1'], 0.0)


if __name__ == '__main__':
    unittest.main()
