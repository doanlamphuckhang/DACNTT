"""English retrieval and translated answers remain separate, independently checked stages."""
from pathlib import Path
import json
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'colab'),
               str(Path(__file__).resolve().parents[1] / 'src')]
from core import make_messages
from session import ResearchSession
from test_colab import (CLAIM_VI, DOCS, ROOT, QUESTION, TRANSLATION_PROBES,
                        FakeGenerator, FakeNLI, FakeTranslator)
from verify import ClaimGate, GeneratorTranslator, evidence_selection


class EnglishAnswerGenerator(FakeGenerator):
    def generate(self, messages, reasoning='off', max_new_tokens=None):
        result = super().generate(messages, reasoning, max_new_tokens)
        if messages[0]['content'].startswith('Bạn là trợ lý'):
            return {**result, 'raw_answer': CLAIM_VI + ' [2]'}
        return result


class EnglishEvidenceTests(unittest.TestCase):
    def test_unrelated_vietnamese_numbers_do_not_veto_supported_english(self):
        unrelated = {**DOCS[0], 'title': 'Thư viện', 'text': 'Thư viện mở cửa lúc 8 giờ.'}
        gate = ClaimGate(FakeNLI())
        self.assertTrue(gate.attach_translator(FakeTranslator())['passed'])
        result = gate.verify(QUESTION, QUESTION, CLAIM_VI + ' [2]', True, evidence_selection([unrelated, DOCS[1]]))
        self.assertEqual(result['state'], 'verified_answer')
        self.assertEqual(result['claims'][0]['path'], 'translated')
        self.assertEqual(result['claims'][0]['direct']['reason'], 'claim_inconsistent_with_source')
        self.assertEqual(result['claims'][0]['supporting_citations'], [2])

    def test_translated_path_still_requires_support_from_english(self):
        unrelated = {**DOCS[0], 'title': 'Thư viện', 'text': 'Thư viện mở cửa lúc 8 giờ.'}
        english = {**DOCS[1], 'text': 'The library lends 3 books to each visitor.'}
        gate = ClaimGate(FakeNLI())
        self.assertTrue(gate.attach_translator(FakeTranslator())['passed'])
        result = gate.verify(QUESTION, QUESTION, CLAIM_VI + ' [2]', True, evidence_selection([unrelated, english]))
        self.assertEqual(result['state'], 'fallback')
        self.assertIsNone(result['blocks'])

    def test_translation_does_not_override_contradictions_or_inconsistent_tables(self):
        for binding, label in (('not_table', 'contradicted'), ('bound', 'not_supported'), ('conflict', 'not_supported')):
            claim = {'language': 'vi', 'binding': {'status': binding}}
            verdict = {'label': label, 'reason': 'claim_inconsistent_with_source'}
            self.assertFalse(ClaimGate._needs_translation(claim, verdict))
        for flag in ('polarity_flipped', 'comparator_mismatch', 'unit_mismatch'):
            claim = {'language': 'vi', 'binding': {'status': 'not_table'}}
            verdict = {'label': 'not_supported', 'reason': 'claim_inconsistent_with_source', 'blocked_by': [flag]}
            self.assertFalse(ClaimGate._needs_translation(claim, verdict))

    def test_failed_startup_contract_still_withholds_generated_english_answer(self):
        gate = ClaimGate(FakeNLI())
        bad = FakeTranslator(english={TRANSLATION_PROBES[2]: 'A changed amount: 30 mEq KCl.'})
        self.assertFalse(gate.attach_translator(bad)['passed'])
        result = gate.verify(QUESTION, QUESTION, CLAIM_VI + ' [2]', True, evidence_selection(DOCS[1:]))
        self.assertEqual(result['state'], 'fallback')
        self.assertIsNone(result['blocks'])

    def test_basic_rag_can_show_english_evidence_and_records_language_usage(self):
        gate = ClaimGate(FakeNLI())
        session = ResearchSession(ROOT, generator=EnglishAnswerGenerator(), gate=gate)
        session._fuse = lambda rankings, top_k: DOCS[1:]
        result = session.answer(QUESTION, method='bm25')
        self.assertEqual(result['display']['state'], 'verified_answer')
        self.assertEqual(result['source_usage']['retrieved_by_language'], {'en': 1})
        self.assertEqual(result['source_usage']['verified_citations_by_language'], {'en': 1})
        self.assertTrue(result['source_usage']['translation_available'])
        sentence = result['display']['blocks'][0]['sentences'][0]
        self.assertEqual(sentence['citations'], [2])
        self.assertEqual(sentence['evidence'][0]['text'], DOCS[1]['text'])

    def test_translation_batches_have_bounded_items_chars_and_keep_order(self):
        for texts, sizes in (([f'Câu thứ {i}.' for i in range(9)], [4, 4, 1]),
                             ([str(i) + 'a' * 849 for i in range(5)], [2, 2, 1])):
            class EchoGenerator:
                requests = []

                def generate(self, messages, **options):
                    batch = json.loads(messages[1]['content'])['sentences']
                    self.requests.append((batch, options))
                    return {'complete': True, 'raw_answer': json.dumps({'translations': batch})}

            generator = EchoGenerator()
            translator = GeneratorTranslator(generator)
            self.assertEqual(translator.translate(texts, 'en'), texts)
            self.assertEqual([len(batch) for batch, _ in generator.requests], sizes)
            self.assertTrue(all(options['max_new_tokens'] == 2048 for _, options in generator.requests))
            self.assertEqual(len(translator.drain()), len(sizes))
            self.assertEqual(translator.drain(), [])

    def test_bad_translation_batch_does_not_discard_other_verified_batch(self):
        vi = [f'Xét nghiệm A1C của nhóm {letter} phản ánh đường huyết trong 3 tháng.' for letter in 'ABCDE']
        en = [f'The A1C test for group {letter} shows blood glucose during 3 months.' for letter in 'ABCDE']
        docs = [{**DOCS[1], 'text': ' '.join(en)}]
        gate = ClaimGate(FakeNLI())
        # First four translations fail. The final, independent claim still gets its own checked round trip.
        gate.translator = FakeTranslator(english={vi[-1]: en[-1]}, back={en[-1]: vi[-1]})
        result = gate.verify(QUESTION, QUESTION, '\n'.join(vi), True, evidence_selection(docs))
        self.assertEqual(result['state'], 'verified_answer')
        self.assertEqual(result['omitted_claims'], 4)
        self.assertEqual([s['text'] for b in result['blocks'] for s in b['sentences']], [vi[-1]])

    def test_prompt_explicitly_reads_both_languages_without_changing_citations(self):
        messages = make_messages(QUESTION, DOCS)
        self.assertIn('Đọc cả nguồn tiếng Việt và tiếng Anh', messages[0]['content'])
        self.assertIn('Với nguồn tiếng Anh, dịch sát trọn câu', messages[0]['content'])
        self.assertIn(DOCS[1]['text'], messages[1]['content'])
        self.assertIn('[2]', messages[1]['content'])


if __name__ == '__main__':
    unittest.main()
