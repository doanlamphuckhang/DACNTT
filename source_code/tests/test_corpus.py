"""Unit tests for dacntt.corpus (pipeline, PDF ingestion, release builder, inventory, profile, windows)."""

import copy
import json
import io
from email.message import Message
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from dacntt.corpus import pipeline as cp
import re
from dacntt.corpus import release as cr
from dacntt.corpus.pipeline import DOM
from dacntt.corpus import profile as corpus_profile
from dacntt.corpus import inventory as raw_inventory
from dacntt.corpus.pipeline import digest
from dacntt.corpus.windows import units, windows_of


# Ingestion pipeline

ROOT = Path(__file__).resolve().parents[1]


CONFIG = json.loads((ROOT / "configs/ingestion.json").read_text())


SOURCE = cp.read_jsonl(ROOT / "data/sources/source_candidates.jsonl")[1]


class CorpusTests(unittest.TestCase):
    def test_runner_stop_signal(self):
        import os
        with tempfile.TemporaryDirectory() as temp:
            signal = Path(temp) / 'stop.request'
            with patch.dict(os.environ, {'DACNTT_STOP_FILE': str(signal)}, clear=True):
                cp.stop_check()  # A configured but absent stop-file does not stop work.
            signal.touch()
            with patch.dict(os.environ, {'DACNTT_STOP_FILE': str(signal)}, clear=True):
                with self.assertRaises(InterruptedError):
                    cp.stop_check()
                with self.assertRaises(InterruptedError):
                    cp.process_sources(Path(temp), [SOURCE], CONFIG, 'stopped')
                self.assertFalse((Path(temp) / 'data').exists())
            with patch.dict(os.environ, {}, clear=True):
                cp.stop_check()  # No stop file configured.

    def test_sources_and_windows_paths(self):
        cp.validate_sources(ROOT, cp.read_jsonl(ROOT / CONFIG["source_manifest"]), CONFIG)
        for name in ("data/raw/a.html:stream", "data/raw/NUL", "data/raw/.", "../other", "C:/other", "data/raw/a.html."):
            with self.subTest(name=name), self.assertRaises(ValueError):
                cp.safe_path(ROOT, name)
        bad = {**SOURCE, "raw_path": SOURCE["raw_path"].upper()}
        with self.assertRaises(ValueError):
            cp.validate_sources(ROOT, [SOURCE, bad], CONFIG)

    def test_dates_and_redirect(self):
        for date in ("2023-13", "2023-02-31"):
            with self.assertRaises(ValueError):
                cp.validate_sources(ROOT, [{**SOURCE, "updated_at": date}], CONFIG)
        for url in ("http://www.niddk.nih.gov/test", "https://evil.com", "https://user:secret@www.niddk.nih.gov/", "https://www.niddk.nih.gov:444/"):
            with self.assertRaises(ValueError):
                cp.validate_url(url, CONFIG["allowed_hosts"])

    def test_html_scope_navigation_tables(self):
        html = '''<html><nav><p>Wrong navigation text</p></nav><main>
        <h1>Diabetes</h1><h2>Adults</h2><p>Glucose ≥ 7.0 mmol/L; HbA1c ≤ 6.5%, đái tháo đường.</p>
        <table><tr><th>Test</th><th>Unit</th></tr><tr><td>Glucose</td><td>mmol/L</td></tr></table>
        <h2>Gestational diabetes</h2><p>This pregnancy-only recommendation must not enter the adult corpus.</p>
        <h2>Care</h2><p>Regular health checks are part of general diabetes care.</p>
        <h2>References</h2><p>A reference that should be excluded from retrieval.</p>
        <script>ignore this</script></main></html>'''
        blocks = cp.extract_html(html.encode(), SOURCE)
        kept, removed = cp.filter_blocks(blocks, SOURCE, CONFIG)
        text = " ".join(b["text"] for b in kept)
        self.assertIn("≥ 7.0 mmol/L", text)
        self.assertNotIn("pregnancy-only", text)
        self.assertNotIn("reference that", text)
        self.assertNotIn("navigation", text)
        self.assertEqual({b["reason"] for b in removed}, {"out_of_scope_section", "bibliography_or_boilerplate"})
        self.assertTrue(any(b["kind"] == "table" for b in kept))

    def test_missing_article_fails_closed(self):
        with self.assertRaises(ValueError):
            cp.extract_html(b"<html><body>Access denied</body></html>", SOURCE)

    def test_inline_article_toc_excluded_but_real_linked_list_preserved(self):
        html = b'''<article><h1>Example</h1><p>On this page:</p>
        <ul><li><a href="#care">Care</a></li><li><a href="#tests">Tests</a></li></ul>
        <h2 id="care">Care</h2><p>Some sufficiently long content about ordinary care.</p>
        <ul><li><a href="/other-article">A linked item that is part of the article content.</a></li></ul>
        <h2 id="tests">Tests</h2><p>Some sufficiently long content about tests.</p></article>'''
        kept, removed = cp.filter_blocks(cp.extract_html(html, SOURCE), SOURCE, CONFIG)
        self.assertEqual(len(removed), 3)
        self.assertTrue(all(b["reason"] == "article_navigation" for b in removed))
        self.assertEqual(len(kept), 3)
        self.assertTrue(any("linked item" in b["text"] for b in kept))

    def test_nested_lists_preserve_intro_tail_and_short_items(self):
        html = b"<main><h1>Care</h1><ul><li>Check daily:<ul><li>Feet</li><li>Skin</li></ul>Record changes.</li></ul></main>"
        blocks = cp.extract_html(html, SOURCE)
        kept, removed = cp.filter_blocks(blocks, SOURCE, CONFIG)
        self.assertEqual([b["text"] for b in kept], ["Check daily:", "Feet", "Skin", "Record changes."])
        self.assertEqual(removed, [])
        self.assertTrue(all(b["short_context_review_required"] for b in kept))

    def test_hidden_inline_content_does_not_leak(self):
        html = b'<main><p>Keep <span hidden>SECRET</span><script>BAD</script><span style="display: none">HIDDEN</span> visible words.</p></main>'
        blocks = cp.extract_html(html, SOURCE)
        self.assertEqual(blocks[0]["text"], "Keep visible words.")

    def test_dedup_preserves_distinct_context_and_case(self):
        text = "The same wording may have a different meaning in another section."
        blocks = [
            {"text": text, "kind": "paragraph", "section_path": ["A"], "locator": {}},
            {"text": text, "kind": "paragraph", "section_path": ["B"], "locator": {}},
            {"text": text.upper(), "kind": "paragraph", "section_path": ["A"], "locator": {}},
            {"text": text, "kind": "paragraph", "section_path": ["A"], "locator": {}},
        ]
        kept, removed = cp.filter_blocks(blocks, SOURCE, CONFIG)
        self.assertEqual(len(kept), 3)
        self.assertEqual(len(removed), 1)
        self.assertEqual(removed[0]["duplicate_of"], "b00000")

    def test_mixed_scope_heading_retained_for_review(self):
        blocks = [{"text": "A comparison relevant to adults living with either condition.", "kind": "paragraph",
                   "section_path": ["Type 1 and type 2 diabetes"], "locator": {}}]
        kept, removed = cp.filter_blocks(blocks, SOURCE, CONFIG)
        self.assertEqual(removed, [])
        self.assertEqual(len(kept), 1)
        self.assertTrue(kept[0]["scope_review_required"])

    def test_word_windows_cover_every_word_and_bounds(self):
        for length in (1, 320, 321, 650, 2000):
            text = " ".join(f"word{i}." if i % 71 == 0 else f"word{i}" for i in range(length))
            windows = list(cp.word_windows(text, 320, 40))
            covered = set()
            for start, end, count in windows:
                self.assertLessEqual(count, 320)
                covered.update(text[start:end].split())
            self.assertEqual(covered, set(text.split()))
        with self.assertRaises(ValueError):
            list(cp.word_windows("test", 40, 40))

    def test_offsets_deterministic_ids_and_quarantine(self):
        doc = {"document_id": "test", "version_id": "v1", "raw_sha256": "a" * 64,
               "source_url": SOURCE["content_url"], "language": "vi", "jurisdiction": "VN",
               "audience": "patient_public", "rights_status": "pending_review",
               "blocks": [{"text": "đái tháo đường ≥ 7.0 mmol/L. " * 300, "block_id": "b0", "kind": "pdf_block",
                           "section_path": [], "locator": {"page": 1}, "layout_review_required": True}]}
        a = cp.make_chunks(doc, CONFIG)
        b = cp.make_chunks(copy.deepcopy(doc), CONFIG)
        self.assertEqual(a, b)
        for chunk in a:
            self.assertEqual(doc["text"][chunk["start_char"]:chunk["end_char"]], chunk["text"])
            self.assertFalse(chunk["index_eligible"])
            self.assertFalse(chunk["rights_verified"])
            self.assertEqual(chunk["usage_scope"], "local_research")

    def test_download_requires_consent(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                cp.download_sources(Path(temp), [SOURCE], CONFIG, Path(temp), False)

    def test_pack_section_and_preserve_each_source_span(self):
        texts = ["This introductory sentence explains the context for the following list of observations.",
                 "First short item", "Second short item", "Final short item"]
        doc = {"document_id":"packed", "version_id":"v1", "raw_sha256":"a"*64,
               "source_url":SOURCE["content_url"], "language":"en", "jurisdiction":"US",
               "audience":"patient_public", "rights_status":"public_domain_us_gov", "blocks":[]}
        for i,text in enumerate(texts):
            doc["blocks"].append({"text":text,"block_id":f"b{i}","kind":"paragraph","section_path":["A"],
                                  "locator":{"css_selector":f"p{i}"},"short_context_review_required":len(text)<30})
        chunks=cp.make_chunks(doc,CONFIG)
        self.assertEqual(len(chunks),1)
        self.assertEqual(chunks[0]["text"],"\n\n".join(texts))
        self.assertTrue(chunks[0]["index_eligible"])
        self.assertEqual(len(chunks[0]["source_spans"]),4)
        for text,span in zip(texts,chunks[0]["source_spans"]):
            self.assertEqual(doc["text"][span["start_char"]:span["end_char"]],text)
        doc["blocks"][-1]["section_path"]=["B"]
        self.assertEqual(len(cp.make_chunks(doc,CONFIG)),2)

    def test_cmap_arrays_ranges_and_roundtrip(self):
        from dacntt.corpus.pdf_ingestion import parse_cmap, serialize_cmap
        cmap='''2 beginbfchar <0003> <0020> <04E5> <0020> endbfchar
        2 beginbfrange <0041> <0043> <0061> <007D> <007F> [<00F5> <00FA> <00F9>] endbfrange'''
        parsed=parse_cmap(cmap)
        self.assertEqual(parsed[0x41],'a')
        self.assertEqual(parsed[0x43],'c')
        self.assertEqual(parsed[0x7f],'ù')
        parsed[0x4e5]='ỡ'
        self.assertEqual(parse_cmap(serialize_cmap(parsed).decode()),parsed)

    def test_bounded_download_and_cache(self):
        raw = b"<html><main><p>Small synthetic article.</p></main></html>"

        class Response(io.BytesIO):
            url = SOURCE["content_url"]
            headers = Message()
        Response.headers["Content-Type"] = "text/html; charset=utf-8"
        Response.headers["Content-Length"] = str(len(raw))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "data/raw").mkdir(parents=True)
            run = root / "run1"
            run.mkdir()
            with patch.object(cp.urllib.request, "build_opener") as factory:
                factory.return_value.open.return_value = Response(raw)
                result = cp.download_sources(root, [SOURCE], CONFIG, run, True)
                self.assertEqual(result[0]["status"], "downloaded")
                self.assertEqual((root / SOURCE["raw_path"]).read_bytes(), raw)
                second = root / "run2"
                second.mkdir()
                result = cp.download_sources(root, [SOURCE], CONFIG, second, True)
                self.assertEqual(result[0]["status"], "cached")
                self.assertEqual(factory.return_value.open.call_count, 1)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "data/raw").mkdir(parents=True)
            with patch.object(cp.urllib.request, "build_opener") as factory:
                factory.return_value.open.return_value = Response(raw)
                config = {**CONFIG, "max_file_bytes": 10}
                result = cp.download_sources(root, [SOURCE], config, root, True)
                self.assertEqual(result[0]["status"], "failed")
                self.assertFalse((root / SOURCE["raw_path"]).exists())

    def test_access_denied_or_rate_limit_stops_batch(self):
        for status in (403, 429):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                (root / "data/raw").mkdir(parents=True)
                with patch.object(cp.urllib.request, "build_opener") as factory:
                    factory.return_value.open.side_effect = cp.urllib.error.HTTPError(SOURCE["content_url"], status, "Denied", Message(), None)
                    other = {**SOURCE, "document_id": "second", "raw_path": "data/raw/second.html"}
                    result = cp.download_sources(root, [SOURCE, other], CONFIG, root, True)
                    self.assertEqual(factory.return_value.open.call_count, 1)
                    self.assertEqual(result[0]["status"], "failed")
                    self.assertEqual(result[1]["status"], "not_attempted")

    def test_download_size_receipt_tampering_rejected_without_network(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = cp.safe_path(root, SOURCE["raw_path"])
            path.parent.mkdir(parents=True)
            raw = b"<main>synthetic</main>"
            path.write_bytes(raw)
            cp.write_json(path.with_suffix(".html.receipt.json"), {"sha256": cp.digest(raw), "size_bytes": 1, "requested_url": SOURCE["content_url"]})
            with patch.object(cp.urllib.request, "build_opener") as factory:
                result = cp.download_sources(root, [SOURCE], CONFIG, root, True)
                self.assertEqual(result[0]["status"], "failed")
                factory.return_value.open.assert_not_called()

    def test_full_offline_roundtrip_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = ("<main><h1>Diabetes</h1><h2>Adults</h2><p>" + "A balanced daily routine supports health and wellbeing. " * 100 + "</p></main>").encode()
            path = cp.safe_path(root, SOURCE["raw_path"])
            path.parent.mkdir(parents=True)
            path.write_bytes(raw)
            cp.write_json(path.with_suffix(".html.receipt.json"), {"requested_url": SOURCE["content_url"], "final_url": SOURCE["content_url"], "encoding": "utf-8", "retrieved_at": cp.utc_now(), "size_bytes": len(raw), "sha256": cp.digest(raw)})
            summary = cp.process_sources(root, [SOURCE], CONFIG, "test1")
            self.assertEqual(summary["processed_documents"], 1)
            self.assertGreater(summary["index_eligible_chunks"], 0)
            path.write_bytes(raw + b"tampered")
            summary = cp.process_sources(root, [SOURCE], CONFIG, "test2")
            self.assertEqual(summary["failed_documents"], 1)
            self.assertEqual(summary["index_eligible_chunks"], 0)


# Release builder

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

    def test_list_items_join_their_lead_in_and_footnote_marks_go(self):
        html = ('<div><p>Get a thorough foot exam at each health care visit if you have</p><ul><li>changes in the '
                'shape of your feet</li><li>loss of feeling in your feet</li><li>had foot ulcers in the past<sup>1'
                '</sup></li></ul><p>Ask your health care team.</p><ul><li>Check your feet.</li></ul></div>')
        dom = DOM()
        dom.feed(html)
        nodes = [n for n in dom.root.walk() if n.tag in {'p', 'li'}]
        blocks = [{'locator': {'css_selector': cr.selector_of(n)}} for n in nodes]
        texts = [cp.normalize(n.text()) for n in nodes]
        removals = cr.footnote_corrections(nodes[3], texts[3])
        self.assertEqual(removals, {'past1': 'past'})
        texts[3] = cr.corrected(texts[3], removals)
        separators = [cr.block_separator(blocks[k - 1], blocks[k], texts[k - 1], texts[k]) for k in range(1, 6)]
        self.assertEqual(separators, [' ', '; ', '; ', '\n\n', '\n\n'])
        # A unit exponent, a number that is part of a name and a mark after a blank are kept.
        dom = DOM()
        dom.feed('<p>A BMI of 25 kg/m<sup>2</sup>, vitamin B<sup>12</sup>, see note <sup>2</sup>; less specific.'
                 '<sup>1</sup></p>')
        node = next(n for n in dom.root.walk() if n.tag == 'p')
        self.assertEqual(cr.footnote_corrections(node, cp.normalize(node.text())), {'specific.1': 'specific.'})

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
        # A rejoined chunk (list items joined, footnote marks removed) names its base chunk and keeps its section.
        rejoined = [c for c in self.chunks if c['review_method'] == 'html_list_rejoin']
        for chunk in rejoined:
            parent = base[chunk['parent_chunk_ids'][0]]
            self.assertEqual((chunk['document_id'], chunk['section_path']), (parent['document_id'], parent['section_path']))
            # Same words in the same order: only "; " between items and the footnote digits differ.
            words = [w.rstrip(';') for w in chunk['text'].split()]
            before = [re.sub(r'([^\W\d_]{3,}[.,;:)]{0,2})\d{1,2}(?:,\d{1,2})*$', r'\1', w)
                      for w in parent['text'].split()]
            self.assertEqual([w.rstrip(';') for w in before], words, chunk['chunk_id'])
        self.assertEqual(len(kept) + len(rejoined), sum(not c['document_id'].startswith('dia_') for c in self.base))
        self.assertFalse([c for c in self.chunks if c['document_id'].startswith('dia_')])

    def test_new_chunk_ids_match_their_assembly_and_hold_no_private_glyphs(self):
        for c in self.chunks:
            self.assertEqual(c['chunk_id'], cr.chunk_id(c['document_id'], c['text'], c['assembly']))
            self.assertFalse(cr.PRIVATE_USE.search(c['text']), c['chunk_id'])

    def test_every_gold_evidence_chunk_is_in_the_release(self):
        ids = {c['chunk_id'] for c in self.chunks}
        for suite in ('diabetes_dev_30', 'diabetes_heldout_30', 'diabetes_test_72', 'diabetes_multi_evidence_old_20', 'multi_evidence_60', 'hypertension_lipid_test_67'):
            for case in rows(ROOT / 'data/evaluation' / suite / 'gold.jsonl'):
                for evidence in case.get('evidence') or []:
                    self.assertIn(evidence['chunk_id'], ids, (suite, case['id']))

    def test_every_listed_source_has_chunks(self):
        sources = rows(ROOT / 'data/sources/source_candidates.jsonl')
        present = {c['document_id'] for c in self.chunks}
        self.assertEqual({s['document_id'] for s in sources} - present, set())


# Raw inventory, corpus profile and index windows

def make_source(root, name, body, **change):
    raw = root / 'data/raw' / f'{name}.html'
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_bytes(body)
    url = f'https://www.nhlbi.nih.gov/health/{name}'
    receipt = {'requested_url': url, 'final_url': url, 'retrieved_at': '2026-11-15T12:00:00+00:00',
               'sha256': digest(body), 'size_bytes': len(body), 'content_type': 'text/html', 'encoding': 'utf-8'}
    receipt.update(change)
    Path(str(raw) + '.receipt.json').write_text(json.dumps(receipt), encoding='utf-8')
    return {'document_id': f'nhlbi_{name}', 'language': 'en', 'content_url': url, 'raw_path': f'data/raw/{name}.html'}


class InventoryTests(unittest.TestCase):
    def test_a_matching_file_passes_and_a_changed_one_is_named(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            good = make_source(root, 'angina', b'<html>angina</html>')
            bad = make_source(root, 'stroke', b'<html>stroke</html>', sha256='0' * 64)
            self.assertIsNone(raw_inventory.check_source(root, good)['problem'])
            self.assertEqual(raw_inventory.check_source(root, bad)['problem'], 'hash_differs_from_receipt')

    def test_size_url_and_missing_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sized = make_source(root, 'a', b'<html>a</html>', size_bytes=3)
            moved = make_source(root, 'b', b'<html>b</html>', requested_url='https://www.nhlbi.nih.gov/other')
            absent = {**sized, 'document_id': 'nhlbi_c', 'raw_path': 'data/raw/c.html'}
            problems = [raw_inventory.check_source(root, s)['problem'] for s in (sized, moved, absent)]
            self.assertEqual(problems, ['size_differs_from_receipt', 'url_differs_from_manifest', 'raw_file_missing'])

    def test_orphans_are_files_no_source_names(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = make_source(root, 'angina', b'<html>angina</html>')
            (root / 'data/raw/stray.html').write_bytes(b'x')
            self.assertEqual(raw_inventory.orphan_files(root, [source]), ['stray.html'])

    def test_publisher_family(self):
        self.assertEqual(raw_inventory.source_family('vn_moh_guideline_htn_2010'), 'vn_moh')
        self.assertEqual(raw_inventory.source_family('niddk_ckd_causes'), 'niddk')


class WindowTests(unittest.TestCase):
    count = staticmethod(lambda text: len(text.split()))

    def test_a_short_chunk_is_one_window(self):
        windows = windows_of({'chunk_id': 'c', 'text': 'Một câu ngắn.'}, self.count, limit=10)
        self.assertEqual([(w['start'], w['end'], w['end_reason']) for w in windows], [(0, 13, 'parent_end')])

    def test_a_long_chunk_is_cut_at_sentence_ends_and_covered(self):
        text = 'Câu một có bốn từ. Câu hai có bốn từ. Câu ba có bốn từ. Câu bốn có bốn từ.'
        windows = windows_of({'chunk_id': 'c', 'text': text}, self.count, limit=10)
        self.assertGreater(len(windows), 1)
        for window in windows:
            self.assertLessEqual(window['tokens'], 10)
            self.assertEqual(window['text'], text[window['start']:window['end']])
            self.assertTrue(window['text'].endswith('.'))
        self.assertEqual(windows[0]['start'], 0)
        self.assertEqual(windows[-1]['end'], len(text))
        self.assertEqual([w['end_reason'] for w in windows][-1], 'parent_end')

    def test_units_split_lines_and_sentences(self):
        text = 'A b. C d.\nE f'
        self.assertEqual([text[a:b].strip() for a, b in units(text)], ['A b.', 'C d.', 'E f'])


class ReleaseOnDiskTests(unittest.TestCase):
    def test_the_raw_folder_matches_the_manifest(self):
        result = raw_inventory.inventory(ROOT)
        self.assertEqual(result['summary']['problems'], {})
        self.assertEqual(result['orphans'], [])
        self.assertEqual(result['summary']['passed'], result['summary']['sources'])

    def test_the_profile_agrees_with_the_release_and_the_index(self):
        found = corpus_profile.profile(ROOT)
        self.assertEqual(found['chunks'], sum(found['chunks_by_language'].values()))
        self.assertEqual(found['chunks'], sum(found['chunks_by_family'].values()))
        self.assertEqual(found['documents'], sum(found['documents_by_family'].values()))
        self.assertEqual(found['windows']['reused'] + found['windows']['new'], found['chunks'] + 1)


class CorpusHardeningTests(unittest.TestCase):
    """Coverage tests for PDF layout/Unicode repair, release heuristics, corpus hygiene, schemas, and experiment config."""

    def _make_pdf(self, path, pages):
        import pymupdf

        doc = pymupdf.open()
        for items in pages:
            page = doc.new_page(width=600, height=800)
            for item in items:
                if item[0] == 'text':
                    page.insert_text((item[1], item[2]), item[3], fontsize=11)
                elif item[0] == 'table':
                    x0, y0, rows = item[1], item[2], item[3]
                    col_w, row_h = 120, 24
                    nrows, ncols = len(rows), len(rows[0])
                    for r in range(nrows + 1):
                        page.draw_line((x0, y0 + r * row_h), (x0 + ncols * col_w, y0 + r * row_h))
                    for c in range(ncols + 1):
                        page.draw_line((x0 + c * col_w, y0), (x0 + c * col_w, y0 + nrows * row_h))
                    for r, row in enumerate(rows):
                        for c, val in enumerate(row):
                            page.insert_text((x0 + c * col_w + 6, y0 + r * row_h + 16), val, fontsize=10)
        doc.save(path)
        doc.close()

    def test_pdf_ingestion_extract_layout_and_repair_unicode_on_synthetic_pdf(self):
        import pymupdf
        from dacntt.corpus.pdf_ingestion import extract_layout, parse_cmap, repair_unicode

        # Malformed CMap bfrange array length must fail explicitly.
        with self.assertRaises(ValueError):
            parse_cmap('beginbfrange <0001> <0003> [<0041>] endbfrange')

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)

            # 1) Real embedded Type0 Identity-H TrueType font CMap repair on a 3-page slice of the MOH guideline PDF.
            moh_pdf = ROOT / 'data/raw/vn_moh_guideline_t2dm_2020.pdf'
            if moh_pdf.is_file():
                slice_pdf = root / 'moh_slice.pdf'
                with pymupdf.open(moh_pdf) as src_pdf, pymupdf.open() as sub_pdf:
                    sub_pdf.insert_pdf(src_pdf, from_page=0, to_page=2)
                    sub_pdf.save(slice_pdf)
                repaired_moh, moh_report = repair_unicode(slice_pdf, root / 'moh_repair')
                self.assertTrue(repaired_moh.is_file())
                self.assertGreater(len(moh_report['changes']), 0)
                self.assertEqual(moh_report['pixel_identical_pages'], [1, 2, 3])
                self.assertFalse(moh_report['medical_text_invented'])

            # 2) Full extract_layout coverage on synthetic 10-page PDF (headings, table w/ blank header + empty row,
            #    degenerate 1-row ruled box, overlapping text inside table, and a large embedded image >10% area).
            raw_pdf = root / 'sample.pdf'
            pages = [[('text', 50, 80, f'Front matter page {i}')] for i in range(1, 10)]
            pages.append([
                ('text', 50, 60, 'PHẦN 1: CHẨN ĐOÁN'),
                ('text', 50, 90, '1.1. Target values'),
                ('text', 50, 120, 'Adults with type 2 diabetes should aim for HbA1c below 7 percent.'),
                ('table', 50, 180, [['Drug', ''], ['Metformin', '500 mg'], ['', ''], ['Gliclazide', '30 mg']]),
                ('table', 360, 180, [['SingleRowOnly']]),
            ])
            self._make_pdf(raw_pdf, pages)
            # Insert a solid PNG image covering >10% of page 10 area so the image-preservation branch runs.
            img_png = root / 'fig.png'
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 200), False)
            pix.clear_with(200)
            pix.save(img_png)
            with pymupdf.open(raw_pdf) as pdf:
                pdf[9].insert_image(pymupdf.Rect(50, 380, 350, 680), filename=str(img_png))
                pdf.saveIncr()

            out_dir = root / 'layout'
            blocks = extract_layout(raw_pdf, out_dir)
            self.assertTrue((out_dir / 'blocks.jsonl').is_file())
            self.assertTrue((out_dir / 'tables.jsonl').is_file())
            self.assertTrue((out_dir / 'images.jsonl').is_file())
            self.assertTrue((out_dir / 'report.json').is_file())
            front = [b for b in blocks if b['locator']['page'] < 10]
            self.assertTrue(all(b['exclude_reason'] == 'front_matter' for b in front))
            p10_tables = [b for b in blocks if b['kind'] == 'table_row']
            self.assertTrue(any('Column 2: 500 mg' in b['text'] for b in p10_tables))
            p10_images = [b for b in blocks if b['kind'] == 'image_only']
            self.assertEqual(len(p10_images), 1)
            self.assertEqual(p10_images[0]['exclude_reason'], 'image_requires_transcription')

    def test_release_pdf_html_rejoin_and_end_to_end_build_write(self):
        import pymupdf

        # Geometry, artifact, margin, table_like, reading_order, heading_of, page_ranges, project_relative
        self.assertTrue(cr.inside((10, 10, 20, 20), (0, 0, 50, 50)))
        self.assertFalse(cr.inside((100, 100, 120, 120), (0, 0, 50, 50)))
        self.assertTrue(cr.margin_text((0, 0, 8, 80)))
        self.assertFalse(cr.margin_text((0, 0, 100, 20)))
        self.assertTrue(cr.overlay_artifact('g g Đ ố á t ờ'))
        self.assertFalse(cr.overlay_artifact('Huyết áp mục tiêu ở người trưởng thành là dưới 130/80 mmHg.'))
        self.assertTrue(cr.table_like('120\n80\n7,0%\n150 mg/dL\n30'))
        self.assertFalse(cr.table_like('Một câu văn xuôi bình thường đủ dài để không phải bảng.'))
        self.assertEqual(cr.page_ranges({'document_id': 'd', 'include_pages': [[1, 2], [2, 3]]}, 5), [1, 2, 3])
        with self.assertRaises(ValueError):
            cr.page_ranges({'document_id': 'd', 'include_pages': [[1, 6]]}, 5)
        self.assertEqual(cr.project_relative('D:\\DACNTT\\data\\x.jsonl'), 'data/x.jsonl')

        # Two-column reading order between full-width header and footer
        blocks = [
            (20, 10, 580, 30, 'Full header'),
            (320, 50, 560, 80, 'Right 1'),
            (20, 50, 260, 80, 'Left 1'),
            (320, 100, 560, 130, 'Right 2'),
            (20, 100, 260, 130, 'Left 2'),
            (20, 200, 580, 230, 'Full footer'),
        ]
        ordered = [b[4] for b in cr.reading_order(blocks, 600)]
        self.assertEqual(ordered, ['Full header', 'Left 1', 'Left 2', 'Right 1', 'Right 2', 'Full footer'])
        self.assertEqual(cr.heading_of('1.2. Điều trị tăng huyết áp'), '1.2. Điều trị tăng huyết áp')
        self.assertIsNone(cr.heading_of('người bệnh cần uống thuốc đúng giờ mỗi ngày'))

        # End-to-end mini release workspace covering build_release() + write_release() + HTML/PDF/rejoin/tables
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'data/raw').mkdir(parents=True, exist_ok=True)
            (root / 'data/sources').mkdir(parents=True, exist_ok=True)
            base_dir = root / 'data/chunks' / cr.BASE_RELEASE
            base_dir.mkdir(parents=True, exist_ok=True)
            norm_base = root / 'data/normalized/base/documents.jsonl'

            # 1) Base HTML document (to test rejoined_chunk with list items + footnote mark)
            base_html = (
                '<html><body><main><h1>Foot care</h1>'
                '<p>Get a foot exam if you have</p>'
                '<ul><li>changes in the shape of your feet</li>'
                '<li>loss of feeling in the past<sup>1</sup></li></ul>'
                '</main></body></html>'
            ).encode('utf-8')
            base_html_path = root / 'data/raw/base_doc.html'
            base_html_path.write_bytes(base_html)
            base_receipt = {'sha256': cr.sha256(base_html), 'size_bytes': len(base_html), 'encoding': 'utf-8',
                            'final_url': 'https://www.niddk.nih.gov/base', 'retrieved_at': '2026-11-20T00:00:00Z'}
            Path(str(base_html_path) + '.receipt.json').write_text(json.dumps(base_receipt), encoding='utf-8')
            base_source = {'document_id': 'niddk_base', 'title': 'Foot care', 'language': 'en',
                           'jurisdiction': 'US', 'audience': 'patient', 'rights_status': 'public',
                           'content_url': 'https://www.niddk.nih.gov/base', 'raw_path': 'data/raw/base_doc.html'}
            base_doc, _, _ = cr.html_document(root, base_source, CONFIG)
            base_chunk_text = base_doc['text']
            base_chunk = {
                'chunk_id': 'base-chunk-1', 'document_id': 'niddk_base', 'version_id': base_doc['version_id'],
                'language': 'en', 'text': base_chunk_text, 'word_count': len(base_chunk_text.split()),
                'section_path': ['Foot care'], 'review_method': 'source_span_rechunk',
                'assembly': [{'kind': 'document_span', 'document_id': 'niddk_base', 'start_char': 0,
                              'end_char': len(base_chunk_text), 'corrections': {}}],
                'source_spans': [], 'parent_chunk_ids': [],
            }
            dropped_doc = {**base_doc, 'document_id': 'dropped_old', 'raw_path': 'data/raw/old.pdf'}
            cr.jsonl(norm_base, [base_doc, dropped_doc])
            cr.jsonl(base_dir / 'chunks.jsonl', [base_chunk])
            cr.jsonl(base_dir / 'decisions.jsonl', [])
            cr.jsonl(base_dir / 'accepted_recheck.jsonl', [])
            cr.jsonl(base_dir / 'excluded_source_parts.jsonl', [])
            cr.json_file(base_dir / 'review_policy.json', {'limits': ['base limit']})
            cr.json_file(base_dir / 'summary.json', {
                'normalized_path': 'data/normalized/base/documents.jsonl',
                'original_quarantine': 0, 'decisions': {},
            })

            # 2) New HTML document with glossary modal, out-of-scope block, simple table, and colspan table
            new_html = (
                '<html><body><main>'
                '<p>English</p>'
                '<h1>Lipid management</h1>'
                '<p>Adults should lower LDL cholesterol <span class="usa-modal">LDL popup text</span> below 100 mg/dL<sup>2</sup>.</p>'
                '<p>Lifestyle changes and statin therapy work together to reduce cardiovascular risk.</p>'
                '<p>Pregnant women need separate clinical care outside this scope.</p>'
                '<table><tr><th>Drug</th><th>Class</th></tr>'
                '<tr><td>Atorvastatin</td><td>Statin</td></tr>'
                '<tr><td>Rosuvastatin</td><td>Statin</td></tr></table>'
                '<table><tr><th colspan="2">Merged header</th></tr><tr><td>A</td><td>B</td></tr></table>'
                '</main></body></html>'
            ).encode('utf-8')
            new_html_path = root / 'data/raw/new_html.html'
            new_html_path.write_bytes(new_html)
            new_html_receipt = {'sha256': cr.sha256(new_html), 'size_bytes': len(new_html), 'encoding': 'utf-8',
                                'final_url': 'https://www.nhlbi.nih.gov/lipids', 'retrieved_at': '2026-11-20T00:00:00Z'}
            Path(str(new_html_path) + '.receipt.json').write_text(json.dumps(new_html_receipt), encoding='utf-8')
            new_html_source = {'document_id': 'nhlbi_lipids', 'title': 'Lipids', 'language': 'en',
                               'jurisdiction': 'US', 'audience': 'patient', 'rights_status': 'public',
                               'content_url': 'https://www.nhlbi.nih.gov/lipids', 'raw_path': 'data/raw/new_html.html'}

            # 3) New multi-page synthetic PDF covering layout cells, data table, running header, duplicated callout,
            #    table_like, overlay_artifact, visual_review exclusion, out-of-scope, bibliography, and page gap!
            callout = ('A' * 45) + ' duplicated callout text repeated verbatim on the same page twice here.'
            new_pdf_path = root / 'data/raw/synth.pdf'
            self._make_pdf(new_pdf_path, [
                [
                    ('text', 50, 25, 'Running header title'),
                    ('text', 50, 55, '1. Blood pressure target'),
                    ('text', 50, 80, 'Target blood pressure for most adults is below 140/90 mmHg and'),
                    ('text', 50, 105, 'should be monitored regularly at clinic visits.'),
                    ('text', 50, 130, '12345'),
                    ('text', 50, 150, callout),
                    ('text', 50, 175, callout),
                    ('text', 50, 205, 'g g b c d'),
                    ('text', 50, 230, 'This line mentions pregnant patients and is out of scope.'),
                    ('text', 50, 255, 'Visual excluded figure label here.'),
                    ('table', 50, 290, [['Drug', 'Start', 'Max'], ['Enalapril', '5 mg', '40 mg'], ['Amlodipine', '5 mg', '10 mg']]),
                    ('table', 50, 410, [['BoxA', 'BoxB'], ['Note', 'Item']]),
                ],
                [
                    ('text', 50, 25, 'Running header title'),
                    ('text', 50, 60, 'Skipped page 2'),
                ],
                [
                    ('text', 50, 25, 'Running header title'),
                    ('text', 50, 60, 'PHU LUC 1: DANH MUC AP DUNG'),
                    ('text', 50, 95, 'TAI LIEU THAM KHAO'),
                    ('text', 50, 120, '1. Guideline reference entry 2020.'),
                ],
                [
                    ('text', 50, 25, 'Running header title'),
                    ('text', 50, 60, '2. Lifestyle advice'),
                    ('text', 50, 85, 'Adults should walk at least 150 minutes each week.'),
                ],
            ])
            raw_pdf_bytes = new_pdf_path.read_bytes()
            pdf_receipt = {'sha256': cr.sha256(raw_pdf_bytes), 'size_bytes': len(raw_pdf_bytes),
                           'final_url': 'https://example.org/synth.pdf', 'retrieved_at': '2026-11-20T00:00:00Z'}
            Path(str(new_pdf_path) + '.receipt.json').write_text(json.dumps(pdf_receipt), encoding='utf-8')
            new_pdf_source = {'document_id': 'vn_moh_synth', 'title': 'Synth Guide', 'language': 'en',
                              'jurisdiction': 'VN', 'audience': 'clinician', 'rights_status': 'public',
                              'content_url': 'https://example.org/synth.pdf', 'raw_path': 'data/raw/synth.pdf',
                              'include_pages': [[1, 1], [3, 4]]}
            cr.jsonl(root / 'data/sources/visual_review.jsonl', [
                {'document_id': 'vn_moh_synth', 'page': 1, 'bbox': [40, 240, 300, 270], 'reason': 'visual_review_figure_text'},
            ])
            cr.jsonl(root / 'data/sources/source_candidates.jsonl', [base_source, new_html_source, new_pdf_source])

            # Check layout_cells vs data_tables directly on page 1
            with pymupdf.open(new_pdf_path) as doc:
                boxes = cr.data_tables(doc[0])
                self.assertEqual(len(boxes), 1)
                self.assertGreaterEqual(len(cr.layout_cells(doc[0], boxes)), 2)

            # Run full build_release + write_release end-to-end
            release = cr.build_release(root, CONFIG)
            self.assertEqual(release['dropped_documents'], ['dropped_old'])
            self.assertEqual(release['base_chunks_kept'], 1)
            self.assertIn('base-chunk-1', release['base_chunks_rejoined'])
            self.assertGreater(release['added_chunks']['nhlbi_lipids'], 0)
            self.assertGreater(release['added_chunks']['vn_moh_synth'], 0)
            self.assertTrue(any(c['review_method'] == 'html_table_build' for c in release['chunks']))
            self.assertTrue(any('140/90 mmHg and should be monitored' in c['text'] for c in release['chunks']))
            self.assertFalse(any('LDL popup text' in c['text'] for c in release['chunks']))
            excluded_reasons = {e['reason'] for e in release['excluded']}
            self.assertTrue({'table_cells_not_separable', 'page_chrome_outside_article', 'out_of_scope_population_mention',
                             'visual_review_figure_text', 'duplicated_callout', 'running_header_or_table_fragment',
                             'overlaid_text_artifact', 'page_number_or_nontext'} <= excluded_reasons)

            written = cr.write_release(root, release)
            self.assertEqual(len(written['artifacts']), 7)
            self.assertTrue((written['folder'] / 'chunks.jsonl').is_file())
            self.assertTrue(written['normalized'].is_file())
            with self.assertRaises(FileExistsError):
                cr.write_release(root, release)

    def test_corpus_hygiene_detects_boilerplate_cta_and_duplicates(self):
        self.assertTrue(corpus_profile.is_boilerplate_cta('In this section:'))
        self.assertTrue(corpus_profile.is_boilerplate_cta('Calculate your BMI with this online tool.'))
        self.assertTrue(corpus_profile.is_boilerplate_cta('Many factors can affect your weight, including'))
        self.assertTrue(corpus_profile.is_boilerplate_cta(
            'The NIDDK conducts and supports clinical trials in many diseases and conditions, including diabetes.'))
        self.assertFalse(corpus_profile.is_boilerplate_cta(
            'Adults with type 2 diabetes should aim for an A1C below 7 percent unless otherwise advised.'))

        sample_chunks = [
            {'chunk_id': 'c1', 'document_id': 'd1', 'word_count': 3, 'text': 'In this section:'},
            {'chunk_id': 'c2', 'document_id': 'd1', 'word_count': 10, 'text': 'Blood pressure should stay below 130/80 mmHg in adults.'},
            {'chunk_id': 'c3', 'document_id': 'd2', 'word_count': 10, 'text': 'blood pressure  should stay below 130/80 mmHg in adults.'},
        ]
        report = corpus_profile.audit_chunk_hygiene(sample_chunks)
        self.assertEqual(report['exact_duplicate_groups'], 1)
        self.assertEqual(report['boilerplate_cta_count'], 1)
        self.assertEqual(report['unicode_replacement_chars'], 0)
        self.assertEqual(report['pua_glyph_chunks'], 0)

    def test_experiment_config_and_typed_schemas(self):
        from dacntt import schemas

        cfg = json.loads((ROOT / 'configs/experiment.json').read_text(encoding='utf-8'))
        self.assertEqual(cfg['corpus']['release_id'], 'cardiometabolic_v3')
        self.assertEqual(cfg['retrieval']['top_k'], 8)
        self.assertEqual(cfg['retrieval']['english_slots'], 2)
        self.assertIn('EvidenceUnit', dir(schemas))
        self.assertIn('ClaimVerdict', dir(schemas))


if __name__ == '__main__':
    unittest.main()
