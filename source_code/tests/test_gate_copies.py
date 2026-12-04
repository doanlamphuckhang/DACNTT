"""Unit tests for Claim Gate copy rules (headings, verbatim copies, lead-in copies, bullet units)."""

import unittest
from dacntt.verification import gate
from test_colab import FakeNLI
from dacntt.verification.pipeline import ClaimGate, evidence_selection
from dacntt.verification.evidence_units import split_units
from dacntt.verification.pipeline import source_quotes


# Bullet units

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
        self.assertEqual((binding['status'], binding.get('reason')), ('not_table', 'numbers_in_prose_run'))
        outcome = ClaimGate(FakeNLI()).verify('q', 'q', copy, True, selection, review=True)
        self.assertEqual([(v['status'], v['rule']) for v in outcome['claims']], [('supported', 'copied_source_unit')])
        # One bullet copied alone is a whole unit and is supported as before.
        one = ClaimGate(FakeNLI()).verify('q', 'q', texts[2][2:], True, selection, review=True)
        self.assertEqual([v['status'] for v in one['claims']], ['supported'])

    def test_a_lead_in_without_numbers_opens_its_list_from_the_unit_it_copies(self):
        """The draft copies the source lead-in and an item it does not follow directly; the span from the lead-in unit
        holds the item, and the claim judge's quote of the item alone is read with that unit."""
        selection = evidence_selection(DOCS)
        doc = selection[0]
        lead_in = ('Những người bệnh đái tháo đường típ 2 đang điều trị bằng các thuốc có thể gây hạ đường huyết '
                   '(insulin, sulfonylurea)')
        item = 'Điều trị insulin thông thường, tiêm 2 – 3 mũi/ngày: đo 3 lần/ngày vào trước 3 bữa ăn.'
        spans = gate.lead_in_spans(f'{lead_in}: {item}', lead_in, doc, doc['units'])
        self.assertIn([0, 2], [s['unit_indices'] for s in spans])
        # A lead-in the passage does not hold anchors nothing; nor does another list opening before the item.
        self.assertEqual(gate.lead_in_spans(f'Thuốc uống: {item}', 'Thuốc uống', doc, doc['units']), [])
        opened = {**doc, 'units': [*doc['units'][:2], {'index': 5, 'kind': 'sentence', 'text': '- Ở BN nội trú:'},
                                   {**doc['units'][2], 'index': 6}]}
        self.assertNotIn(6, [s['unit_indices'][1] for s in gate.lead_in_spans(f'{lead_in}: {item}', lead_in, opened,
                                                                               opened['units'])])
        answer = f'{lead_in}:\n- Đang điều trị insulin tích cực, nhiều mũi: Đo 4 lần/ngày, trước 3 bữa ăn và lúc đi ngủ\n- {item}'
        plan = gate.plan_claims(answer, selection)[1]
        self.assertEqual(plan['lead_in'], lead_in)
        result = {'label': 'supported', 'source': 1, 'quote': doc['units'][2]['text']}
        record = ClaimGate._judge_record(plan, result, selection)
        self.assertEqual((record['accepted'], record['units']), (True, [0, 2]))
        # Without its lead-in unit the quote lacks the drug the lead-in names.
        alone = ClaimGate._judge_record({**plan, 'lead_in': ''}, result, selection)
        self.assertIn('name_not_in_premise', alone['failures'])

    def test_a_claim_that_only_shares_numbers_with_the_units_is_not_a_copy(self):
        selection = evidence_selection(DOCS)
        changed = PROSE[2:].replace('tích cực, nhiều mũi', 'thông thường, nhiều mũi')
        changed_plan = gate.plan_claims(changed, selection)[0]
        self.assertFalse(any('copies_unit' in gate.premise_flags(changed_plan['hypothesis'], p)
                             for p in changed_plan['premises']))


# Section headings and verbatim copies

SOURCE = 'Bộ Y tế 2020, Hướng dẫn chẩn đoán và điều trị ĐTĐ típ 2'


STORAGE_TITLE = 'PHỤ LỤC 02: CÁC LOẠI INSULIN / 3. Bảo quản'


STORAGE = ('3. Bảo quản Tốt nhất để ở 2–8°C sẽ giữ được tới khi hết hạn sử dụng. '
           'Không được để trong ngăn đá làm hỏng insulin.')


TRIAL_TITLE = 'PHỤ LỤC 01: CÁC THUỐC / 7. Thuốc ức chế SGLT2'


TRIAL = ('Thuốc ức chế SGLT2 làm tăng thải glucose qua đường tiểu. Đặc biệt, nghiên cứu DAPA - CKD cho thấy dapagliflozin '
         'làm giảm tỷ lệ biến cố gộp trên thận ( giảm duy trì ≥ 50% độ lọc cầu thận) so với với giả dược.')


def documents(*items):
    return [{'citation_id': i + 1, 'chunk_id': f'chunk-{i + 1}', 'title': title, 'source_label': SOURCE, 'language': 'vi',
             'text': text} for i, (title, text) in enumerate(items)]


class Backend:
    """Every pair neutral, apart from the start-up probes and the hypotheses listed; `window` is the pair length."""

    def __init__(self, entail=(), contradict=(), window=20):
        self.entail, self.contradict, self.window = set(entail), set(contradict), window
        self.scored = []

    def count(self, premise, hypothesis):
        return self.window

    def check_padding_contract(self):
        return {'padding_invariance': True}

    def probabilities(self, pairs):
        probes = {(p['premise'], p['hypothesis']): p for p in gate.PROBES}
        scores = []
        for premise, hypothesis in pairs:
            probe = probes.get((premise, hypothesis))
            if probe:
                scores.append([0.95, 0.03, 0.02] if probe['expected'] == 'supported' else [0.04, 0.90, 0.06])
                continue
            self.scored.append(hypothesis)
            # Case is ignored, as the encoders do: the shown answer writes "BN" out as "Bệnh nhân" at a line start.
            said = hypothesis.casefold()
            scores.append([0.95, 0.03, 0.02] if said in {h.casefold() for h in self.entail} else
                          [0.02, 0.03, 0.95] if said in {h.casefold() for h in self.contradict} else [0.04, 0.90, 0.06])
        return scores


def review(docs, answer, backend=None, question='Câu hỏi'):
    return ClaimGate(backend or Backend()).verify(question, question, answer, True, evidence_selection(docs), review=True)


def unit_premise(text, title='Mục'):
    heading = f'{SOURCE} / {title}'
    return {'citation_id': 1, 'kind': 'unit', 'unit_index': 0, 'unit_kind': 'sentence', 'text': f'{heading}: {text}',
            'heading': heading, 'unit_text': text, 'source_text': text}


class SectionHeadingTests(unittest.TestCase):
    """A numbered section heading the PDF ran into the first sentence of its section."""

    def test_the_heading_is_cut_from_the_first_sentence(self):
        units = split_units(STORAGE, '3. Bảo quản')
        self.assertEqual([(u['kind'], u['text']) for u in units],
                         [('heading', '3. Bảo quản'), ('sentence', 'Tốt nhất để ở 2–8°C sẽ giữ được tới khi hết hạn sử dụng.'),
                          ('sentence', 'Không được để trong ngăn đá làm hỏng insulin.')])
        self.assertTrue(all(STORAGE[u['start']:u['end']] == u['text'] for u in units))
        self.assertEqual([u['index'] for u in units], [0, 1, 2])
        # Without the heading the text is split as before, the section number aside.
        self.assertEqual(split_units(STORAGE)[0]['text'], 'Bảo quản Tốt nhất để ở 2–8°C sẽ giữ được tới khi hết hạn sử dụng.')

    def test_a_table_caption_after_the_heading_is_a_caption_again(self):
        text = '2. Mục tiêu điều trị Bảng 4: Mục tiêu điều trị cho BN ĐTĐ ở người trưởng thành, không có thai'
        self.assertEqual([u['kind'] for u in split_units(text, '2. Mục tiêu điều trị')], ['heading', 'caption'])

    def test_only_a_numbered_heading_that_opens_the_text_is_cut(self):
        whole = lambda text, heading: [u['kind'] for u in split_units(text, heading)]
        # The first line of a numbered sentence was filed as its heading: the sentence stays whole.
        sentence = ('2. Nếu lần tầm soát đầu tiên cho kết quả bình thường (không có biến chứng võng mạc do ĐTĐ), '
                    'người bệnh sẽ được tầm soát mỗi 1-2 năm một lần.')
        self.assertEqual(whole(sentence, '2. Nếu lần tầm soát đầu tiên cho kết quả bình thường (không có biến chứng võng'),
                         ['sentence'])
        # A heading without a number, a heading the text does not open with, a heading with nothing after it.
        self.assertEqual(whole('Statins LDL cholesterol lowering is the main effect.', 'Statins'), ['sentence'])
        self.assertEqual(whole('Tốt nhất để ở 2–8°C. 3. Bảo quản Không để ngăn đá.', '3. Bảo quản')[0], 'sentence')
        self.assertEqual(whole('3. Bảo quản', '3. Bảo quản'), ['sentence'])
        # A lettered list item may follow a heading although it opens with a lowercase letter.
        self.assertEqual(whole('1. Khuyến cáo: a) Cần hỏi bệnh kỹ các cơn hạ đường huyết.', '1. Khuyến cáo:'),
                         ['heading', 'sentence'])

    def test_a_section_number_alone_is_no_unit(self):
        text = '6.1. Tăng huyết áp 6.1.1. Theo dõi huyết áp: Phải đo huyết áp định kỳ ở mỗi lần thăm khám.'
        self.assertEqual([u['text'] for u in split_units(text, '6.1. Tăng huyết áp')],
                         ['6.1. Tăng huyết áp', 'Theo dõi huyết áp: Phải đo huyết áp định kỳ ở mỗi lần thăm khám.'])
        self.assertEqual([u['text'] for u in split_units('1.1. Chẩn đoán. HbA1c từ 6,5% trở lên.')],
                         ['Chẩn đoán.', 'HbA1c từ 6,5% trở lên.'])

    def test_a_copied_first_sentence_is_the_sources_statement_and_a_heading_is_never_quoted(self):
        """Gold quote of H2D-024: the heading "Bảo quản" is a unit of its own, so the first sentence is copied whole."""
        docs = documents((STORAGE_TITLE, STORAGE))
        claim = 'Tốt nhất để ở 2–8°C sẽ giữ được tới khi hết hạn sử dụng.'
        verdict = review(docs, claim)['claims'][0]
        self.assertEqual((verdict['status'], verdict['rule'], verdict['supporting_units']),
                         ('supported', 'copied_source_unit', [(1, 1)]))
        # A heading long enough to be quoted is still left out of the source quotes.
        long_heading = documents(('PHỤ LỤC 02 / 3. Bảo quản và vận chuyển insulin trong mùa nóng',
                                  '3. Bảo quản và vận chuyển insulin trong mùa nóng Tốt nhất để ở 2–8°C.'))
        selection = evidence_selection(long_heading)
        self.assertEqual([u['kind'] for u in selection[0]['units']], ['heading', 'sentence'])
        self.assertEqual(source_quotes(selection, long_heading, limit=4), [])


class CopyRuleTests(unittest.TestCase):
    """A copy of one source unit is compared word by word; form may differ, a word, a number or a sign may not."""

    UNIT = ('Đặc biệt, nghiên cứu DAPA - CKD cho thấy dapagliflozin làm giảm tỷ lệ biến cố gộp trên thận '
            '( giảm duy trì ≥ 50% độ lọc cầu thận) so với với giả dược.')

    def test_spacing_marks_and_a_doubled_word_are_form(self):
        premise = unit_premise(self.UNIT)
        for claim in ('Đặc biệt, nghiên cứu DAPA-CKD cho thấy dapagliflozin làm giảm tỷ lệ biến cố gộp trên thận '
                      '(giảm duy trì ≥ 50% độ lọc cầu thận) so với giả dược.',
                      'Nghiên cứu DAPA–CKD cho thấy dapagliflozin làm giảm tỷ lệ biến cố gộp trên thận, '
                      'giảm duy trì ≥50% độ lọc cầu thận, so với giả dược',
                      f'Theo Bộ Y tế 2020, {self.UNIT[0].lower()}{self.UNIT[1:]}'):
            self.assertTrue(gate.copies(claim, premise), claim)
            self.assertIn('copies_unit', gate.premise_flags(claim, premise), claim)
        pairs = (('Glucose huyết <3,9 mmol/L hay 70mg/dL cần 15-20g glucose.', 'Glucose huyết < 3,9 mmol/L hay 70 mg/dL cần 15 – 20 g glucose.'),
                 ('Nhịn đói qua đêm từ 8 -14 giờ.', 'Nhịn đói qua đêm từ 8 - 14 giờ.'),
                 ('Mục tiêu HbA1c là 7,0%.', 'Mục tiêu HbA1c là 7%.'))
        for unit, claim in pairs:
            self.assertTrue(gate.copies(claim, unit_premise(unit)), claim)

    def test_a_changed_word_number_or_sign_is_no_copy(self):
        premise = unit_premise(self.UNIT)
        base = 'Nghiên cứu DAPA-CKD cho thấy dapagliflozin làm giảm tỷ lệ biến cố gộp trên thận (giảm duy trì ≥ 50% độ lọc cầu thận) so với giả dược.'
        self.assertTrue(gate.copies(base, premise))
        for changed in (base.replace('≥ 50%', '≥ 40%'), base.replace('≥ 50%', '50%'), base.replace('≥', '<'),
                        base.replace('giảm tỷ lệ', 'tăng tỷ lệ'), base.replace('dapagliflozin', 'empagliflozin'),
                        base.replace(' so với giả dược', ''), base.replace('làm giảm', 'không làm giảm'),
                        'Tuy nhiên, ' + base[0].lower() + base[1:]):
            self.assertFalse(gate.copies(changed, premise), changed)
        pairs = (('Điểm T-score từ -2,5 trở xuống.', 'Điểm T-score từ 2,5 trở xuống.'),
                 ('Huyết áp mục tiêu <130/80 mmHg.', 'Huyết áp mục tiêu <130 80 mmHg.'),
                 ('Liều 5-10 mg mỗi ngày.', 'Liều 5 10 mg mỗi ngày.'),
                 ('Năng lượng ăn vào = năng lượng tiêu hao.', 'Năng lượng ăn vào năng lượng tiêu hao.'),
                 ('Uống 2 viên, 2 lần mỗi ngày.', 'Uống 2 viên mỗi ngày.'),
                 ('Giảm liều insulin 2 2 đơn vị.', 'Giảm liều insulin 2 đơn vị.'))
        for unit, claim in pairs:
            self.assertFalse(gate.copies(claim, unit_premise(unit)), claim)

    def test_only_openers_that_add_stress_or_contrast_may_be_left_out(self):
        dropped = {'Ngoài ra, cần đo huyết áp ở mỗi lần khám.': 'Cần đo huyết áp ở mỗi lần khám.',
                   '- Ngược lại, mục tiêu có thể cao hơn ở BN lớn tuổi.': 'Mục tiêu có thể cao hơn ở BN lớn tuổi.',
                   'Tuy nhiên metformin không gây hạ glucose máu.': 'Metformin không gây hạ glucose máu.',
                   'Lưu ý: - Glucose huyết đói được đo khi BN nhịn ăn ít nhất 8 giờ.':
                       'Glucose huyết đói được đo khi bệnh nhân nhịn ăn ít nhất 8 giờ.',
                   # The note under a table and its label (demo of 2026-11-17).
                   'Chú thích: Thời gian tác dụng của insulin có thể thay đổi tùy cơ địa BN, vị trí tiêm chích.':
                       'Thời gian tác dụng của insulin có thể thay đổi tùy cơ địa bệnh nhân, vị trí tiêm chích.',
                   'Ghi chú: Không trộn insulin glargine với human insulin.':
                       'Không trộn insulin glargine với human insulin.',
                   # A list letter the answer keeps because another line names it ("tiêu chí a, b, hoặc c").
                   'c) HbA1c ≥ 6,5% (48 mmol/mol).': 'c) HbA1c ≥ 6,5% (48 mmol/mol).'}
        for unit, claim in dropped.items():
            self.assertTrue(gate.copies(claim, unit_premise(unit)), claim)
        # A conclusion or a condition leans on the sentence before it; a word that only starts like an opener stays.
        kept = {'Do đó cần giảm liều insulin.': 'Cần giảm liều insulin.',
                'Khi đó cần giảm liều insulin.': 'Cần giảm liều insulin.',
                'Nếu vậy, cần giảm liều insulin.': 'Cần giảm liều insulin.',
                'Chống chỉ định: suy thận nặng.': 'Suy thận nặng.'}
        for unit, claim in kept.items():
            self.assertFalse(gate.copies(claim, unit_premise(unit)), claim)
        whole = 'Ngoài rau xanh, cần ăn thêm trái cây.'
        self.assertEqual(gate.without_opening(whole), whole)
        self.assertEqual(gate.without_opening('a) - Đặc biệt, cần đo huyết áp.'), 'cần đo huyết áp.')
        # An opener with nothing after it leaves no sentence to copy.
        self.assertFalse(gate.copies('.', unit_premise('Đặc biệt.')))

    def test_a_restatement_is_a_paraphrase_that_needs_entailment(self):
        docs = documents(('Mục', 'Metformin là thuốc đầu tay. Ngoài ra, metformin cần được uống sau bữa ăn để giảm tác dụng phụ.'))
        claim = 'Để giảm tác dụng phụ, metformin cần được uống sau bữa ăn.'
        verdict = review(docs, claim, Backend(entail=[claim]))['claims'][0]
        self.assertEqual((verdict['status'], verdict['rule']), ('supported', 'prose_same_language_entailment'))
        self.assertEqual(review(docs, claim)['claims'][0]['status'], 'unconfirmed')

    def test_a_copy_longer_than_the_nli_window_is_supported_without_a_score(self):
        """A copied sentence longer than the NLI window is supported by the copy rule."""
        docs = documents((TRIAL_TITLE, TRIAL))
        copied = ('Nghiên cứu DAPA-CKD cho thấy dapagliflozin làm giảm tỷ lệ biến cố gộp trên thận '
                  '(giảm duy trì ≥ 50% độ lọc cầu thận) so với giả dược.')
        backend = Backend(window=600)
        outcome = review(docs, copied, backend)
        verdict = outcome['claims'][0]
        self.assertEqual((verdict['status'], verdict['rule'], verdict['supporting_units']),
                         ('supported', 'copied_source_unit', [(1, 1)]))
        self.assertEqual(verdict['premise_window']['kept'], 1)
        self.assertEqual(backend.scored, [])
        wrong = review(docs, copied.replace('≥ 50%', '≥ 40%'), Backend(window=600))['claims'][0]
        self.assertEqual((wrong['status'], wrong['failure']), ('unconfirmed', 'premise_exceeds_nli_window'))


class VerdictTests(unittest.TestCase):
    """A bare verdict on the proposition of the question."""

    PROPOSITION = 'Xét nghiệm HbA1c không cần nhịn ăn.'
    DOCS = documents(('Xét nghiệm HbA1c', 'HbA1c phản ánh đường huyết trung bình trong 3 tháng. Xét nghiệm HbA1c không cần nhịn ăn.'))

    def verdict(self, answer, backend):
        question = gate.PROPOSITION + self.PROPOSITION
        return ClaimGate(backend).verify(question, question, answer, True, evidence_selection(self.DOCS), review=True)

    def test_true_needs_entailment_and_no_contradiction(self):
        entailed = self.verdict('Đúng.', Backend(entail=[self.PROPOSITION]))['claims'][0]
        self.assertEqual((entailed['status'], entailed['rule'], entailed['supporting_citations']),
                         ('supported', 'verdict_true_requires_entailment', [1]))
        self.assertEqual(self.verdict('Đúng.', Backend())['claims'][0]['label'], 'not_supported')
        self.assertEqual(self.verdict('Đúng.', Backend(contradict=[self.PROPOSITION]))['claims'][0]['label'], 'contradicted')
        # With the sentence that restates the proposition the whole draft passes the strict decision too.
        answer = 'Đúng.\nXét nghiệm HbA1c không cần nhịn ăn.'
        self.assertEqual(self.verdict(answer, Backend(entail=[self.PROPOSITION]))['state'], 'verified_answer')

    def test_false_needs_a_contradiction_and_no_entailment(self):
        refuted = self.verdict('Sai.', Backend(contradict=[self.PROPOSITION]))['claims'][0]
        self.assertEqual((refuted['status'], refuted['rule']), ('supported', 'verdict_false_requires_contradiction'))
        self.assertEqual(self.verdict('Sai.', Backend(entail=[self.PROPOSITION]))['claims'][0]['label'], 'not_supported')
        # Without a proposition in the question a bare verdict cannot be checked.
        plain = review(self.DOCS, 'Đúng.')
        self.assertEqual(plain['claims'][0]['failure'], 'unverifiable_verdict')


# Lead-in spans

TITLE = 'PHẦN 1. ĐÁI THÁO ĐƯỜNG / 1.1. Chẩn đoán đái tháo đường'


TEXT = ('1.1. Chẩn đoán đái tháo đường Tiêu chuẩn chẩn đoán đái tháo đường dựa vào 1 trong 4 tiêu chí sau đây: '
        'a) Glucose huyết tương lúc đói ≥ 126 mg/dL (hay 7 mmol/L) hoặc: b) Glucose huyết tương ở thời điểm sau 2 giờ '
        'làm nghiệm pháp dung nạp với 75g glucose bằng đường uống ≥ 200 mg/dL (hay 11,1 mmol/L) c) HbA1c ≥ 6,5% '
        '(48 mmol/mol). Xét nghiệm HbA1c phải được thực hiện bằng phương pháp đã chuẩn hóa theo tiêu chuẩn quốc tế. '
        'd) BN có triệu chứng kinh điển của tăng glucose huyết hoặc của cơn tăng glucose huyết cấp kèm mức glucose '
        'huyết tương bất kỳ ≥ 200 mg/dL (hay 11,1 mmol/L). Chẩn đoán xác định nếu có 2 kết quả trên ngưỡng chẩn đoán '
        'trong cùng 1 mẫu máu xét nghiệm hoặc ở 2 thời điểm khác nhau đối với tiêu chí a, b, hoặc c; riêng tiêu chí d: '
        'chỉ cần một lần xét nghiệm duy nhất.')


LEAD_IN = 'Tiêu chuẩn chẩn đoán đái tháo đường dựa vào 1 trong 4 tiêu chí sau đây'


ITEM_D = ('BN có triệu chứng kinh điển của tăng glucose huyết hoặc của cơn tăng glucose huyết cấp kèm mức glucose huyết '
          'tương bất kỳ ≥ 200 mg/dL (hay 11,1 mmol/L).')


ITEM_C = 'HbA1c ≥ 6,5% (48 mmol/mol).'


class Neutral:
    """Every pair neutral apart from the start-up probes, so only the rules can confirm a claim."""

    def count(self, premise, hypothesis):
        return 20

    def check_padding_contract(self):
        return {'padding_invariance': True}

    def probabilities(self, pairs):
        probes = {(p['premise'], p['hypothesis']): p for p in gate.PROBES}
        return [([0.95, 0.03, 0.02] if probes[pair]['expected'] == 'supported' else [0.04, 0.90, 0.06])
                if pair in probes else [0.04, 0.90, 0.06] for pair in pairs]


def _lead_in_review(answer, entail=()):
    docs = [{'citation_id': 1, 'chunk_id': 'chunk-1', 'title': TITLE, 'source_label': SOURCE, 'language': 'vi',
             'text': TEXT}]
    backend = Backend(entail=entail) if entail else Neutral()
    return ClaimGate(backend).verify('Câu hỏi', 'Câu hỏi', answer, True, evidence_selection(docs), review=True)


def item_premise(item, lead_in=LEAD_IN):
    """The shortest span premise plan_claims offers from the lead-in anchor to the unit holding `item`."""
    doc = evidence_selection([{'citation_id': 1, 'chunk_id': 'c', 'title': TITLE, 'text': TEXT}])[0]
    spans = gate.lead_in_spans(f'{lead_in}: {item}', LEAD_IN, doc, doc['units'])
    return next(s for s in spans if item[:30] in s['source_text'])


class LeadInSpanTests(unittest.TestCase):

    def test_a_lead_in_span_requires_entailment_and_preserves_invariants(self):
        premise = item_premise(ITEM_D)
        flags = gate.premise_flags(f'{LEAD_IN}: {ITEM_D}', premise, ITEM_D)
        self.assertEqual(flags, [])
        wrong = LEAD_IN.replace('1 trong 4', '1 trong 5')
        self.assertIn('number_not_in_premise', gate.premise_flags(f'{wrong}: {ITEM_D}', premise, ITEM_D))
        negated = 'Tiêu chuẩn chẩn đoán đái tháo đường không dựa vào 1 trong 4 tiêu chí sau đây'
        self.assertIn('polarity_flipped', gate.premise_flags(f'{negated}: {ITEM_D}', premise, ITEM_D))
        changed = ITEM_D.replace('≥ 200 mg/dL', '≥ 300 mg/dL')
        self.assertIn('number_not_in_premise', gate.premise_flags(f'{LEAD_IN}: {changed}', premise, changed))

    def test_every_criterion_under_a_lead_in_passes_entailment_and_blocks_tampered_lead_ins(self):
        answer = (f'{LEAD_IN}:\n'
                  '- Glucose huyết tương lúc đói ≥ 126 mg/dL (hay 7 mmol/L) [1].\n'
                  f'- {ITEM_C[:-1]} [1].\n'
                  f'- {ITEM_D[:-1]} [1].')
        claims = [f'{LEAD_IN}: Glucose huyết tương lúc đói ≥ 126 mg/dL (hay 7 mmol/L).',
                  f'{LEAD_IN}: {ITEM_C}',
                  f'{LEAD_IN}: {ITEM_D}']
        # Neutral NLI does not bypass a span without entailment; entailing NLI supports every criterion.
        self.assertNotIn('supported', {c['status'] for c in _lead_in_review(answer)['claims'] if 'BN có' in c['claim']})
        outcome = _lead_in_review(answer, entail=[gate.spelled_out(c) for c in claims])
        statuses = {c['claim'].split(': ', 1)[-1][:20]: c['status'] for c in outcome['claims']}
        self.assertEqual(set(statuses.values()), {'supported'}, statuses)
        wrong = _lead_in_review(answer.replace('1 trong 4', '1 trong 5'),
                                entail=[c.replace('1 trong 4', '1 trong 5') for c in claims])
        self.assertNotIn('supported', {c['status'] for c in wrong['claims']})

    def test_a_lead_in_span_ends_only_at_a_unit_adding_part_of_the_item(self):
        lead_in = 'Có 3 việc cần làm mỗi ngày'
        units = [{'index': 0, 'kind': 'sentence', 'text': f'{lead_in}:'},
                 {'index': 1, 'kind': 'sentence', 'text': 'Kiểm tra bàn chân.'},
                 {'index': 2, 'kind': 'sentence', 'text': 'Uống đủ nước.'},
                 {'index': 3, 'kind': 'sentence', 'text': 'Đi bộ buổi sáng.'},
                 {'index': 4, 'kind': 'sentence', 'text': 'Thư viện mở cửa lúc 8 giờ.'}]
        doc = {'citation_id': 1, 'title': 'Tự chăm sóc', 'source': '', 'units': units}
        spans = gate.lead_in_spans(f'{lead_in}: Uống đủ nước.', lead_in, doc, units)
        # Units 1, 3 and 4 add no word of the item, so the only span ends at unit 2.
        self.assertEqual([s['unit_indices'] for s in spans], [[0, 2]])
        # The span from the anchor to the item's own unit stays for every criterion of the guideline list.
        for item in (ITEM_C, ITEM_D):
            self.assertIn(item[:30], item_premise(item)['source_text'])


if __name__ == '__main__':
    unittest.main()
