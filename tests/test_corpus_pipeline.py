import copy
import json
import io
from email.message import Message
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import corpus_pipeline as cp

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/ingestion.json").read_text())
SOURCE = cp.read_jsonl(ROOT / "data/sources/source_candidates.jsonl")[1]


class CorpusTests(unittest.TestCase):
    def test_runner_and_legacy_stop_signals(self):
        with tempfile.TemporaryDirectory() as temp:
            signal = Path(temp) / 'stop.request'
            for name in ('CODEX_SAFETY_STOP_FILE', 'DACNTT_STOP_FILE'):
                with self.subTest(name=name), patch.dict(cp.os.environ, {name: str(signal)}, clear=True):
                    cp.stop_check()  # A configured but absent stop-file does not stop work.
            signal.touch()
            for name in ('CODEX_SAFETY_STOP_FILE', 'DACNTT_STOP_FILE'):
                with self.subTest(name=name), patch.dict(cp.os.environ, {name: str(signal)}, clear=True):
                    with self.assertRaises(InterruptedError):
                        cp.stop_check()
                    with self.assertRaises(InterruptedError):
                        cp.process_sources(Path(temp), [SOURCE], CONFIG, 'stopped')
                    self.assertFalse((Path(temp) / 'data').exists())
            with patch.dict(cp.os.environ, {'CODEX_SAFETY_STOP_FILE': str(signal),
                                           'DACNTT_STOP_FILE': str(Path(temp) / 'absent')}, clear=True):
                with self.assertRaises(InterruptedError):
                    cp.stop_check()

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
        from pdf_ingestion import parse_cmap, serialize_cmap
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
