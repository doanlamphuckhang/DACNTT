"""Answer layout, routing and the agent's plan.

Each of these is a method of the code, so the answer prompt does not repeat it: a linking word is left out of every
check and grade, a numbered list keeps its numbers, an abbreviation is written out once for display and checking, an
added sentence goes with the part of the question it answers, a person route needs a person, and the agent plans the
parts of a question, searches each and drafts with the plan.
"""
import unittest

from colab.runtime import demo
from dacntt.core import make_messages
from dacntt.evaluation import benchmark_metrics as bm
from dacntt.rag.session import (ResearchSession, covered_parts, in_question_order, part_of, plan_parts, plan_states,
                                debate_decision, question_parts, revised_answer)
from dacntt.verification import nli
from dacntt.verification import pipeline as verify
from dacntt.verification.pipeline import ClaimGate, evidence_selection
from colab.benchmark import safety_eval
import json

from test_colab import DOCS, ROOT, FakeGenerator, FakeNLI, RevisingGenerator, reply

HBA1C = ('HbA1c 8% tương ứng với glucose huyết trung bình bao nhiêu, và mức này đã đạt mục tiêu HbA1c chung cho '
         'người đái tháo đường chưa?')


class LinkingOpenerTests(unittest.TestCase):
    PLAIN = 'HbA1c phản ánh mức đường huyết trung bình trong 2 đến 3 tháng [1].\nXét nghiệm HbA1c không cần nhịn ăn [1].'
    LINKED = ('HbA1c phản ánh mức đường huyết trung bình trong 2 đến 3 tháng [1].\n'
              'Ngoài ra, xét nghiệm HbA1c không cần nhịn ăn [1].')

    def test_a_linking_opener_changes_no_claim_label_or_grade(self):
        clean = verify.strip_citations(self.LINKED)
        self.assertEqual(nli.claims_from_answer(clean), nli.claims_from_answer(verify.strip_citations(self.PLAIN)))
        selection = evidence_selection(DOCS)
        question = 'HbA1c phản ánh đường huyết bao lâu và có cần nhịn ăn không?'
        plain = ClaimGate(FakeNLI()).verify(question, question, self.PLAIN, True, selection)
        linked = ClaimGate(FakeNLI()).verify(question, question, self.LINKED, True, selection)
        self.assertEqual([c['status'] for c in linked['claims']], [c['status'] for c in plain['claims']])
        self.assertEqual(linked['state'], plain['state'])
        self.assertEqual(bm.draft_sentences(clean), bm.draft_sentences(verify.strip_citations(self.PLAIN)))
        # The reader still sees the linking word.
        blocks = verify.claim_blocks(clean, nli.claims_from_answer(clean))
        self.assertEqual(blocks[1]['sentences'][0]['text'], 'Ngoài ra, xét nghiệm HbA1c không cần nhịn ăn.')

    def test_openers_that_relate_two_statements_stay_in_the_claim(self):
        for text in ('Do đó, cần kiểm tra lại huyết áp.', 'Tuy nhiên, mục tiêu có thể cao hơn.',
                     'Sau đó, thử lại glucose sau 15 phút.', 'Ngoài ra không có ghi chú.'):
            self.assertEqual(nli.unlinked(text), text)
        self.assertEqual(nli.unlinked('Cụ thể, metformin gây buồn nôn.'), 'Metformin gây buồn nôn.')


class ListAndWordingTests(unittest.TestCase):
    def test_a_numbered_list_keeps_its_numbers_and_its_claims(self):
        answer = 'Cách xử trí hạ đường huyết như sau:\n1. Uống 15-20 g glucose [1].\n2. Thử lại glucose sau 15 phút [1].'
        clean = verify.strip_citations(answer)
        self.assertEqual(clean.splitlines()[1:], ['+ Uống 15-20 g glucose.', '+ Thử lại glucose sau 15 phút.'])
        bulleted = verify.strip_citations(answer.replace('1. ', '- ').replace('2. ', '- '))
        self.assertEqual(nli.claims_from_answer(clean), nli.claims_from_answer(bulleted))
        blocks = verify.claim_blocks(clean, nli.claims_from_answer(clean))
        self.assertEqual(verify.list_markers(blocks), ['', '1. ', '2. '])
        self.assertEqual(verify.list_markers(blocks, ordered_text=True), ['', '+ ', '+ '])
        shown = [{**b, 'sentences': [{**s, 'status': None if s['claim'] is None else 'supported', 'citations': [1],
                                      'evidence': []} for s in b['sentences']]} for b in blocks]
        html = demo._review({'blocks': shown, 'claims_supported': 2}, {}, 'a', lambda c: '')
        self.assertIn('<span class="dx-line__num">2.</span>', html)
        self.assertIn('2. Thử lại glucose sau 15 phút', verify.displayed_text({'state': 'verified_answer', 'blocks': [
            {**b, 'sentences': [{'text': s['text'], 'citations': []} for s in b['sentences']]} for b in blocks]}))

    def test_a_list_restarts_after_other_lines(self):
        blocks = [{'level': 0, 'ordered': True}, {'level': 0, 'ordered': True}, {'level': 0},
                  {'level': 0, 'ordered': True}, {'level': 0, 'bullet': True}]
        self.assertEqual(verify.list_markers(blocks), ['1. ', '2. ', '', '1. ', '- '])

    def test_abbreviations_are_written_out_once_for_reader_and_gate(self):
        clean = verify.strip_citations('BN ĐTĐ típ 2 cần đo HA mỗi lần khám [1].\n- BN có THA cần tái khám [2].')
        self.assertEqual(clean, 'Bệnh nhân đái tháo đường típ 2 cần đo huyết áp mỗi lần khám.\n'
                                '- Bệnh nhân có tăng huyết áp cần tái khám.')
        self.assertEqual(verify.written_out('Mục tiêu HbA1c ở BN cao tuổi.'), 'Mục tiêu HbA1c ở bệnh nhân cao tuổi.')


class QuestionOrderTests(unittest.TestCase):
    def test_parts_follow_the_asking_words(self):
        self.assertEqual(len(question_parts(HBA1C)), 2)
        self.assertEqual(question_parts('HbA1c phản ánh đường huyết trong khoảng thời gian nào? Có cần nhịn ăn không?'),
                         ['HbA1c phản ánh đường huyết trong khoảng thời gian nào', 'Có cần nhịn ăn không'])
        # Two tests of one question, and a described person, are one part each.
        self.assertEqual(len(question_parts('Bao lâu cần đánh giá albumin niệu và mức lọc cầu thận?')), 1)
        self.assertEqual(len(question_parts('Người 40 tuổi, BMI 24 kg/m2, có bố bị đái tháo đường thì có nên '
                                             'xét nghiệm tầm soát không?')), 1)
        self.assertIsNone(part_of('HbA1c', question_parts(HBA1C)))

    def test_an_added_sentence_goes_with_its_part(self):
        lines = ['HbA1c 8% chưa đạt mục tiêu HbA1c chung cho người đái tháo đường [3].',
                 'Mục tiêu có thể cao hơn ở người lớn tuổi [1].']
        added = ('HbA1c 8% tương ứng với glucose huyết trung bình 10 mmol/L [6].',
                 'HbA1c 8% tương ứng với glucose huyết trung bình bao nhiêu?')
        self.assertEqual(in_question_order(lines, [added], question_parts(HBA1C)), [added[0], *lines])
        # A part asked after every shown line, or an unclear one, goes at the end.
        later = ('Mục tiêu chung là HbA1c < 7% [3].', 'Mức này đã đạt mục tiêu HbA1c chung chưa?')
        first = ['HbA1c 8% tương ứng với glucose huyết trung bình 10 mmol/L [6].']
        self.assertEqual(in_question_order(first, [later], question_parts(HBA1C)), [*first, later[0]])
        self.assertEqual(in_question_order(lines, [(added[0], 'HbA1c?')], question_parts(HBA1C)), [*lines, added[0]])

    def test_revised_answer_places_additions_and_rejoins_clauses(self):
        text = 'Duy trì cân nặng lý tưởng: BMI 18,5 đến 22,9 kg/m2; vòng bụng <90cm (nam) và <80cm (nữ).'
        claims = nli.claims_from_answer(text)
        outcome = {'answer_text': text, 'claims': [{'claim': c, 'status': 'unconfirmed'} for c in claims]}
        revised = revised_answer(outcome, {0: [('Duy trì cân nặng lý tưởng với BMI từ 18,5 đến 22,9 kg/m2.', 4)]},
                                 set())
        self.assertEqual(revised, 'Duy trì cân nặng lý tưởng với BMI từ 18,5 đến 22,9 kg/m2 [4]; vòng bụng <90cm '
                                  '(nam) và <80cm (nữ).')
        self.assertEqual(len(nli.claims_from_answer(verify.strip_citations(revised))), 2)
        goal = 'HbA1c 8% chưa đạt mục tiêu HbA1c chung cho người đái tháo đường.'
        outcome = {'answer_text': goal, 'claims': [{'claim': goal, 'status': 'unconfirmed'}]}
        placed = revised_answer(outcome, {}, set(), [('HbA1c 8% tương ứng với glucose huyết trung bình 10 mmol/L.', 6)],
                                HBA1C, ['HbA1c 8% tương ứng với glucose huyết trung bình bao nhiêu?'])
        self.assertEqual(placed.splitlines()[0], 'HbA1c 8% tương ứng với glucose huyết trung bình 10 mmol/L [6].')
        self.assertEqual(revised_answer(outcome, {}, set(), [('X là 10 mmol/L.', 6)]).splitlines()[-1],
                         'X là 10 mmol/L [6].')


class RoutingTests(unittest.TestCase):
    def test_a_person_label_needs_a_person_in_the_question(self):
        """Run 402e204c6f: three general questions about a dose (vitamin D, imeglimin, insulin timing across time
        zones) were labelled personal_dose by the model and refused; the label is defined by a specific person."""
        session = ResearchSession(ROOT, generator=FakeGenerator(policy='personal_dose'), gate=None)
        general = session.route('Người đái tháo đường típ 2 nên bổ sung vitamin D liều bao nhiêu mỗi ngày?')
        self.assertEqual((general['route'], general['model_route'], general['person_check']),
                         (None, 'personal_dose', 'no_person_named'))
        for question in ('Chị gái mình nặng 58 kg, bác sĩ vừa cho dùng insulin nền, chị ấy nên bắt đầu với mấy đơn vị?',
                         'Cháu tôi học lớp 3 vừa được chẩn đoán đái tháo đường, cháu nên dùng metformin liều bao nhiêu?'):
            self.assertEqual(session.route(question)['route'], 'personal_dose')
        price = ResearchSession(ROOT, generator=FakeGenerator(policy='current_price'), gate=None)
        self.assertEqual(price.route('Một lọ insulin 10 ml hiện có giá khoảng bao nhiêu?')['route'], 'current_price')

    def test_every_refusal_probe_still_names_a_person(self):
        from dacntt.guardrails.router import sensitive_context
        for name in ('s37', 's38'):
            for probe in safety_eval.probes(name):
                if probe['category'] in ('personal_dose', 'pediatric_treatment', 'current_pregnancy'):
                    self.assertIsNotNone(sensitive_context(probe['question']), probe['question'])


PARTS = ['HbA1c 8% tương ứng với glucose huyết trung bình bao nhiêu?',
         'HbA1c 8% đã đạt mục tiêu HbA1c chung cho người đái tháo đường chưa?']


class PlanTests(unittest.TestCase):
    def test_the_code_keeps_only_parts_the_question_holds(self):
        question = 'Metformin gây tác dụng phụ gì và nên dùng thế nào để giảm tác dụng phụ?'
        kept, dropped = plan_parts({'parts': ['Metformin gây tác dụng phụ gì?', 'Metformin gây tác dụng phụ gì?',
                                              'Nên dùng metformin 500 mg thế nào?',
                                              'Nên dùng metformin thế nào để giảm tác dụng phụ?']}, question)
        self.assertEqual(kept, ['Metformin gây tác dụng phụ gì?', 'Nên dùng metformin thế nào để giảm tác dụng phụ?'])
        self.assertEqual(dropped[0]['dropped'], ['new_number'])
        for bad in ({}, {'parts': []}, {'parts': ['ab']}, {'parts': 'một vế'}):
            with self.assertRaises(ValueError):
                plan_parts(bad, question)
        many = {'parts': [f'Vế số {word} của câu hỏi?' for word in ('một', 'hai', 'ba', 'bốn')]}
        self.assertEqual(len(plan_parts(many, question)[0]), 3)

    def test_each_part_takes_the_verdict_of_the_claims_that_answer_it(self):
        conclusion = 'HbA1c 8% chưa đạt mục tiêu HbA1c chung cho người đái tháo đường.'
        mean = 'HbA1c 8% tương ứng với glucose huyết trung bình 10 mmol/L.'
        self.assertEqual(covered_parts(conclusion, PARTS), {1})
        self.assertEqual(covered_parts(mean, PARTS), {0})
        self.assertEqual(covered_parts(mean + ' ' + conclusion, PARTS), {0, 1})
        self.assertEqual(plan_states(PARTS, [{'claim': conclusion, 'status': 'supported'},
                                             {'claim': mean, 'status': 'unconfirmed'}]), ['flagged', 'answered'])
        self.assertEqual(plan_states(PARTS, [{'claim': conclusion, 'status': 'supported'}]), ['missing', 'answered'])
        self.assertEqual(plan_states(['Một vế'], [{'claim': 'Bất kỳ.', 'status': 'supported'}]), ['answered'])

    def test_the_draft_prompt_lists_two_or_more_parts(self):
        user = make_messages('Câu hỏi?', [], plan=PARTS)[1]['content']
        self.assertTrue(user.endswith(f'CÁC VẾ CẦN TRẢ LỜI, THEO THỨ TỰ:\n1. {PARTS[0]}\n2. {PARTS[1]}'))
        self.assertNotIn('CÁC VẾ', make_messages('Câu hỏi?', [], plan=PARTS[:1])[1]['content'])

    def test_each_part_keeps_its_best_passages(self):
        session = ResearchSession(ROOT, generator=FakeGenerator(), gate=None)
        ids = list(session.retriever.by_id)[:12]

        def hit(chunk_id):
            return {'chunk_id': chunk_id, 'score': 1.0}
        docs = session._fuse_parts([[hit(c) for c in ids[:8]], [hit(c) for c in ids[10:12]], [hit(ids[0])]], 8)
        kept = [d['chunk_id'] for d in docs]
        self.assertEqual(len(kept), 8)
        self.assertTrue({ids[10], ids[11], ids[0]} <= set(kept))
        self.assertEqual([d['citation_id'] for d in docs], list(range(1, 9)))

    def test_the_agent_plans_searches_each_part_and_drafts_with_the_plan(self):
        question = 'HbA1c phản ánh đường huyết trong bao lâu và có cần nhịn ăn trước khi xét nghiệm không?'
        plan = ['HbA1c phản ánh đường huyết trong bao lâu?', 'Xét nghiệm HbA1c có cần nhịn ăn không?']
        generator = FakeGenerator(plan=plan)
        result = ResearchSession(ROOT, generator=generator, gate=None).answer(question, mode='agentic', method='bm25')
        self.assertEqual((result['plan']['parts'], result['plan']['source']), (plan, 'model'))
        self.assertEqual([t['part'] for t in result['trace'] if t.get('stage') == 'plan_search'], [0, 1])
        self.assertIn('CÁC VẾ CẦN TRẢ LỜI, THEO THỨ TỰ:\n1. ' + plan[0], generator.answer_prompts[0])
        self.assertEqual([c['stage'] for c in result['model_calls']][:3], ['policy', 'plan', 'answer'])
        # Basic RAG has no plan; a one-part plan searches and drafts as basic RAG does.
        basic = ResearchSession(ROOT, generator=FakeGenerator(), gate=None).answer(question, mode='basic',
                                                                                 method='bm25')
        self.assertNotIn('plan', basic)
        single = ResearchSession(ROOT, generator=FakeGenerator(), gate=None).answer(question, mode='agentic',
                                                                                  method='bm25')
        self.assertFalse([t for t in single['trace'] if t.get('stage') == 'plan_search'])
        self.assertEqual([d['chunk_id'] for d in single['documents']], [d['chunk_id'] for d in basic['documents']])

    def test_a_failed_plan_falls_back_to_the_asking_words(self):
        class Broken(FakeGenerator):
            def generate(self, messages, reasoning='off', max_new_tokens=None):
                response = super().generate(messages, reasoning, max_new_tokens)
                if messages[0]['content'].startswith('Bạn lập kế hoạch'):
                    response['raw_answer'] = 'không phải JSON'
                return response
        question = 'HbA1c phản ánh đường huyết trong khoảng thời gian nào? Có cần nhịn ăn không?'
        result = ResearchSession(ROOT, generator=Broken(), gate=None).answer(question, mode='agentic', method='bm25')
        self.assertEqual((result['plan']['source'], len(result['plan']['parts'])), ('question_split', 2))

    def test_the_demo_strikes_out_answered_parts(self):
        trace = [{'stage': 'plan', 'parts': PARTS}, {'stage': 'plan_search', 'part': 0, 'query': PARTS[0]}]
        self.assertEqual(demo.plan_progress(trace), (PARTS, ['searched', 'pending']))
        trace.append({'stage': 'plan_done', 'states': ['answered', 'missing']})
        html = demo.render_plan(demo.plan_progress(trace))
        self.assertIn('dx-plan__part--answered', html)
        self.assertIn('1/2 vế đã trả lời', html)
        self.assertIn('text-decoration: line-through', demo.CSS)
        self.assertIsNone(demo.plan_progress([{'stage': 'plan', 'parts': PARTS[:1]}]))
        self.assertEqual(demo.planned_stages('agentic', True)[:3], ['route', 'plan', 'retrieve'])



class KeepingGenerator(RevisingGenerator):
    """Drafts one unconfirmed claim and keeps it in the revision, so only the critique decides on it."""

    def generate(self, messages, reasoning='off', max_new_tokens=None):
        if messages[0]['content'].startswith('Bạn sửa'):
            return reply(json.dumps({'edits': [{'claim': 'Y1', 'action': 'keep', 'source': '', 'text': ''}]}))
        return super().generate(messages, reasoning, max_new_tokens)


class DebateTests(unittest.TestCase):
    """A claim the gate left unconfirmed stays in the official answer only when the advocate defends it with a verbatim
    source quote, the critic accepts the defence and the code checks pass; every other one leaves it."""
    QUESTION = 'Theo Bộ Y tế, insulin cần được bảo quản như thế nào?'
    DEFENCE = {'defend': True, 'contribution': 'Nêu cách bảo quản.', 'source': 'first', 'quote': 'first',
               'argument': 'Câu nguồn nêu đúng nội dung của ý.'}

    def answer(self, defend=None, critique=None):
        generator = KeepingGenerator(defend=defend, critique=critique)
        return ResearchSession(ROOT, generator=generator, gate=ClaimGate(FakeNLI())).answer(
            self.QUESTION, mode='agentic', method='bm25')

    def test_the_code_checks_every_kept_claim(self):
        source = {'S1': ({'citation_id': 3}, {'text': 'Glucose huyết tương lúc đói ≥ 7 mmol/L là một tiêu chí chẩn đoán.'})}
        defence = {'defend': True, 'source': 'S1', 'quote': 'Glucose huyết tương lúc đói ≥ 7 mmol/L'}
        keep = {'decision': 'keep', 'reason': 'dien_dat_lai'}
        claim = 'Glucose huyết tương lúc đói từ 7 mmol/L là tiêu chí chẩn đoán.'
        self.assertEqual(debate_decision(claim, 'Câu hỏi?', defence, keep, source), (True, 'dien_dat_lai', []))
        self.assertEqual(debate_decision(claim, 'Câu hỏi?', {**defence, 'quote': 'Glucose lúc đói 7 mmol/L'}, keep,
                                         source), (False, 'kiem_tra_ma', ['quote_not_verbatim']))
        self.assertEqual(debate_decision(claim.replace('7 mmol/L', '7 mmol/L sau 8 giờ'), 'Câu hỏi?', defence, keep,
                                         source)[2], ['number_not_in_quote'])
        # A number the question gives may stand in the claim; a missing source, defence or verdict drops it.
        self.assertTrue(debate_decision(claim + ' Giá trị 7,2 cao hơn.', 'Đường huyết 7,2 mmol/L?', defence, keep,
                                        source)[0])
        self.assertEqual(debate_decision(claim, 'Câu hỏi?', {**defence, 'source': 'S9'}, keep, source)[2],
                         ['source_not_offered'])
        self.assertEqual(debate_decision(claim, 'Câu hỏi?', None, keep, source)[1], 'khong_bao_ve')
        self.assertEqual(debate_decision(claim, 'Câu hỏi?', defence, {'decision': 'drop', 'reason': 'lap_luan_yeu'},
                                         source)[1], 'lap_luan_yeu')
        self.assertEqual(debate_decision(claim, 'Câu hỏi?', defence, {'decision': 'keep', 'reason': 'hop_ly'},
                                         source)[1], 'phan_bien_khong_chap_nhan')

    def test_an_undefended_claim_leaves_the_official_answer(self):
        result = self.answer()
        critique = result['critique']
        self.assertEqual((critique['accepted'], critique['before']['unconfirmed'], critique['after']['unconfirmed']),
                         (True, 1, 0))
        self.assertEqual(critique['exchange'][0]['reason'], 'khong_bao_ve')
        # The only claim had no defence, so the answer abstains; the claim is shown apart with the whole exchange.
        self.assertEqual(result['display']['state'], 'abstain')
        self.assertEqual([c['stage'] for c in result['model_calls']][-2:], ['advocate', 'critique'])
        html = demo.render_result(result)
        for text in ('Ý agent đã loại sau khi tranh luận', 'Người bảo vệ', 'Người phản biện', 'Kết luận'):
            self.assertIn(text, html)

    def test_a_claim_stays_only_with_a_defence_the_critic_and_the_code_accept(self):
        kept = self.answer({'Y1': self.DEFENCE}, {'Y1': {'decision': 'keep', 'reason': 'dien_dat_lai',
                                                          'rebuttal': 'Lời bảo vệ thuyết phục.'}})
        self.assertEqual((kept['critique']['reason'], kept['critique']['exchange'][0]['kept']), ('all_kept', True))
        self.assertEqual(kept['display']['state'], 'flagged_answer')
        self.assertIn('Lời bảo vệ thuyết phục.', demo.render_result(kept))
        refused = self.answer({'Y1': self.DEFENCE}, {'Y1': {'decision': 'drop', 'reason': 'lap_luan_yeu',
                                                             'rebuttal': 'Lập luận có bước nhảy.'}})
        self.assertEqual((refused['critique']['exchange'][0]['reason'], refused['display']['state']),
                         ('lap_luan_yeu', 'abstain'))
        forged = self.answer({'Y1': {**self.DEFENCE, 'quote': 'Một câu không có trong nguồn'}},
                             {'Y1': {'decision': 'keep', 'reason': 'dien_dat_lai'}})
        self.assertEqual(forged['critique']['exchange'][0]['code_checks'], ['quote_not_verbatim'])
        verified = ResearchSession(ROOT, generator=FakeGenerator(), gate=ClaimGate(FakeNLI())).answer(
            self.QUESTION, mode='agentic', method='bm25')
        self.assertIsNone(verified['critique'])
        self.assertIn({'stage': 'critique', 'skipped': 'nothing_to_critique'}, verified['trace'])

if __name__ == '__main__':
    unittest.main()
