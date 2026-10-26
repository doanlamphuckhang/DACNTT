"""The cardiometabolic release: rules that cut new sources, and invariants of the accepted release on disk."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'colab')]
import corpus_pipeline as cp
import corpus_release as cr
from corpus_pipeline import DOM


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


class RuleTests(unittest.TestCase):
    def test_glyph_corrections_name_only_damaged_glyphs_present(self):
        text = 'ngưƣi bệnh \uf0b7 THA'
        self.assertEqual(cr.glyph_corrections(text), {'ƣ': 'ư', '\uf0b7': '\u2022'})
        self.assertEqual(cr.corrected('BƢỚC 1', cr.glyph_corrections('BƢỚC 1')), 'BƯỚC 1')
        self.assertTrue(cr.PRIVATE_USE.search('\uf0e1 TG'))

    def test_table_text_and_overlaid_lettering_are_recognized(self):
        self.assertTrue(cr.table_like('140 \u2013 150\n160 \u2013 179\n\u2265 180\nvà/hoặc\n90 \u2013 99'))
        self.assertFalse(cr.table_like('Tăng huyết áp là bệnh mạn tính.\n'
                                       '- Cần theo dõi đều.'))
        self.assertTrue(cr.overlay_artifact('Đ ố á t ờ \u2022 Đa số'))
        self.assertTrue(cr.overlay_artifact('B. Phác đồ g g 1. Khi chưa'))
        for text in ('a) Đã có bệnh; b) Đái tháo đường',
                     'vitamin B, C và E', 'ở người lớn ở nam y tế'):
            self.assertFalse(cr.overlay_artifact(text), text)

    def test_headings_come_from_the_first_line(self):
        self.assertEqual(cr.heading_of('4.1. Nguyên tắc chung:'), '4.1. Nguyên tắc chung:')
        self.assertEqual(cr.heading_of('PHỤ LỤC 2 QUY TRÌNH ĐO HUYẾT ÁP ĐÚNG '
                                       '(Ban hành kèm theo Quyết định số 3192)'),
                         'PHỤ LỤC 2 QUY TRÌNH ĐO HUYẾT ÁP ĐÚNG')
        self.assertIsNone(cr.heading_of('Tăng huyết áp là khi huyết áp tâm thu '
                                        '\u2265 140mmHg.'))

    def test_page_ranges_keep_source_order_and_refuse_pages_outside(self):
        self.assertEqual(cr.page_ranges({'include_pages': [[5, 6], [2, 3]]}, 10), [5, 6, 2, 3])
        self.assertEqual(cr.page_ranges({}, 3), [1, 2, 3])
        with self.assertRaises(ValueError):
            cr.page_ranges({'document_id': 'x', 'include_pages': [[9, 12]]}, 10)

    def test_include_pages_are_validated_with_the_sources(self):
        config = {'allowed_hosts': ['kcb.vn']}
        base = {'document_id': 'x', 'raw_path': 'data/raw/x.pdf', 'content_url': 'https://kcb.vn/x.pdf',
                'language': 'vi'}
        cp.validate_sources(ROOT, [{**base, 'include_pages': [[1, 2]]}], config)
        for bad in ([[2, 1]], [[0, 1]], [[1]], []):
            with self.assertRaises(ValueError):
                cp.validate_sources(ROOT, [{**base, 'include_pages': bad}], config)

    def test_glossary_pop_ups_become_recorded_removals(self):
        html = ('<p>Risk factors include family history and <a>genetics</a><span class="usa-modal"><span>genetic'
                '</span><span>(jeh-NEH-tik):</span><span>Having to do with genes.</span></span>, and age.</p>')
        dom = DOM()
        dom.feed(html)
        node = next(n for n in dom.root.walk() if n.tag == 'p')
        value = cp.normalize(node.text())
        removals = cr.glossary_corrections(node, value)
        self.assertEqual(cr.corrected(value, removals), 'Risk factors include family history and genetics, and age.')

    def test_packing_keeps_long_items_alone(self):
        items = [{'words': 200}, {'words': 150}, {'words': 400}, {'words': 10}]
        self.assertEqual([[i['words'] for i in g] for g in cr.packed(items)], [[200], [150], [400], [10]])
        self.assertEqual([[i['words'] for i in g] for g in cr.packed([{'words': 100}] * 4)], [[100] * 3, [100]])


class ReleaseTests(unittest.TestCase):
    """The accepted release on disk, as data/corpus.json names it."""

    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((ROOT / 'data/corpus.json').read_text(encoding='utf-8'))
        if cls.manifest['run_id'] != cr.RELEASE:
            raise unittest.SkipTest('data/corpus.json names another release')
        cls.chunks = rows(ROOT / 'data/chunks' / cr.RELEASE / 'chunks.jsonl')
        cls.base = rows(ROOT / 'data/chunks' / cr.BASE_RELEASE / 'chunks.jsonl')

    def test_reviewed_chunks_are_kept_unchanged_and_excluded_documents_are_gone(self):
        base = {c['chunk_id']: c for c in self.base}
        kept = [c for c in self.chunks if c['chunk_id'] in base]
        self.assertTrue(all(c == base[c['chunk_id']] for c in kept))
        self.assertEqual(len(kept), sum(not c['document_id'].startswith('dia_') for c in self.base))
        self.assertFalse([c for c in self.chunks if c['document_id'].startswith('dia_')])

    def test_new_chunk_ids_match_their_assembly_and_hold_no_private_glyphs(self):
        for c in self.chunks:
            self.assertEqual(c['chunk_id'], cr.chunk_id(c['document_id'], c['text'], c['assembly']))
            self.assertFalse(cr.PRIVATE_USE.search(c['text']), c['chunk_id'])

    def test_every_gold_evidence_chunk_is_in_the_release(self):
        ids = {c['chunk_id'] for c in self.chunks}
        for suite in ('t2dm_30_v1', 't2dm_heldout30_v1', 't2dm_test_v1', 't2dm_multi_v1', 'cm_test_v1'):
            for case in rows(ROOT / 'data/evaluation' / suite / 'gold.jsonl'):
                for evidence in case.get('evidence') or []:
                    self.assertIn(evidence['chunk_id'], ids, (suite, case['id']))

    def test_every_listed_source_has_chunks(self):
        sources = rows(ROOT / 'data/sources/source_candidates.jsonl')
        present = {c['document_id'] for c in self.chunks}
        self.assertEqual({s['document_id'] for s in sources} - present, set())


if __name__ == '__main__':
    unittest.main()
