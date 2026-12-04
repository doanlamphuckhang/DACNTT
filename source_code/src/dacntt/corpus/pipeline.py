"""Bounded, sequential corpus ingestion. No models, credentials or implicit downloads.

`download` and `validate` work on the whole source manifest. `process` is the builder of the base release
(review356_v4: the Bộ Y tế 2020 guideline and the NIDDK pages): its PDF layout policy is validated for that one PDF
hash, and its section filter names type 2 diabetes. The cardiometabolic releases are built from the base release by
dacntt.corpus.release (colab/build/build_corpus.py).
"""
from __future__ import annotations

import argparse
import collections
from collections.abc import Iterable, Iterator, Mapping, Sequence
import datetime as dt
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
import sys
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import uuid

from dacntt.corpus.io import (
    digest,
    normalize,
    read_jsonl,
    safe_path,
    stop_check,
    utc_now,
    write_json,
    write_jsonl,
)

PIPELINE_VERSION = "1.1.0"


def validate_sources(
    root: Path,
    sources: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
) -> None:
    seen = {key: set() for key in ("document_id", "raw_path", "content_url")}
    for source in sources:
        if not re.fullmatch(r"[a-z0-9_]+", source["document_id"]):
            raise ValueError("Invalid document ID")
        path = safe_path(root, source["raw_path"])
        if path.parent != safe_path(root, "data/raw") or path.suffix not in {".html", ".pdf"}:
            raise ValueError("Raw file must be directly in data/raw and HTML/PDF")
        validate_url(source["content_url"], config["allowed_hosts"])
        for key, values in seen.items():
            value = source[key].casefold() if key == "raw_path" else source[key]
            if value in values:
                raise ValueError(f"Duplicate {key}: {value}")
            values.add(value)
        for key in ("published_at", "updated_at"):
            value = source.get(key)
            if value:
                if not re.fullmatch(r"\d{4}(?:-\d{2}){0,2}", value):
                    raise ValueError(f"Invalid {key}")
                dt.date.fromisoformat(value + {4: "-01-01", 7: "-01", 10: ""}[len(value)])
        if source.get("language") not in {"vi", "en"}:
            raise ValueError("Unsupported language")
        # Pages of a long PDF that belong to the corpus scope, as [first, last] ranges (dacntt.corpus.release).
        pages = source.get("include_pages")
        if pages is not None and (path.suffix != ".pdf" or not pages or any(
                len(r) != 2 or not all(isinstance(p, int) for p in r) or not 1 <= r[0] <= r[1] for r in pages)):
            raise ValueError("include_pages must be [first, last] page ranges of a PDF")
    if not sources:
        raise ValueError("Empty source manifest")


def validate_url(url: str, hosts: Iterable[str]) -> None:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname not in hosts or parsed.username or parsed.password or parsed.port not in (None, 443):
        raise ValueError(f"URL outside approved HTTPS hosts: {url}")


class AllowedRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, hosts: Iterable[str]) -> None:
        self.hosts = hosts

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        validate_url(newurl, self.hosts)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_sources(
    root: Path,
    sources: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    run_dir: Path,
    approved: bool,
) -> list[dict[str, Any]]:
    if not approved:
        raise ValueError("Network requires explicit --approved-download after user consent")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), AllowedRedirect(config["allowed_hosts"]))
    received = 0
    records = []
    halted = None
    for source in sources:
        stop_check()
        if halted:
            records.append({"document_id": source["document_id"], "url": source["content_url"],
                            "status": "not_attempted", "reason": halted})
            continue
        path = safe_path(root, source["raw_path"])
        receipt_path = safe_path(root, source["raw_path"] + ".receipt.json")
        record = {"document_id": source["document_id"], "url": source["content_url"]}
        try:
            if path.exists():
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                if path.stat().st_size > config["max_file_bytes"]:
                    raise ValueError("Existing file exceeds per-file limit")
                if (receipt["sha256"] != digest(path.read_bytes()) or receipt["requested_url"] != source["content_url"]
                        or receipt["size_bytes"] != path.stat().st_size):
                    raise ValueError("Existing raw content or source does not match receipt")
                record.update(status="cached", bytes=path.stat().st_size)
            else:
                if receipt_path.exists():
                    raise ValueError("Receipt exists without raw file; inspect before recovery")
                path.parent.mkdir(parents=True, exist_ok=True)
                if shutil.disk_usage(path.parent).free < config["min_free_disk_bytes"] + config["max_download_bytes"]:
                    raise OSError("Insufficient destination disk space")
                request = urllib.request.Request(source["content_url"], headers={"User-Agent": "DACNTT-Corpus/1.0 (research ingestion)", "Accept-Encoding": "identity"})
                # No cookies, proxy credentials, authentication, retries or recursive crawl.
                with opener.open(request, timeout=config["timeout_seconds"]) as response:
                    validate_url(response.url, config["allowed_hosts"])
                    mime = response.headers.get_content_type()
                    expected = {"application/pdf", "application/octet-stream"} if path.suffix == ".pdf" else {"text/html", "application/xhtml+xml"}
                    if mime not in expected:
                        raise ValueError(f"Unexpected content type {mime}")
                    remaining = min(config["max_file_bytes"], config["max_download_bytes"] - received)
                    length = response.headers.get("Content-Length")
                    if length and int(length) > remaining:
                        raise ValueError("Content-Length exceeds remaining byte budget")
                    partial = run_dir / (source["document_id"] + ".partial")
                    file_bytes = 0
                    hasher = hashlib.sha256()
                    with partial.open("xb") as stream:
                        while file_bytes < remaining:
                            stop_check()
                            block = response.read(min(65536, remaining - file_bytes))
                            if not block:
                                break
                            received += len(block)
                            file_bytes += len(block)
                            hasher.update(block)
                            stream.write(block)
                    if file_bytes >= remaining:
                        raise ValueError("Download byte ceiling reached; partial retained")
                    if length and file_bytes != int(length):
                        raise ValueError("Truncated HTTP response")
                    with partial.open("rb") as stream:
                        prefix = stream.read(1024).lstrip()
                    if path.suffix == ".pdf" and not prefix.startswith(b"%PDF-"):
                        raise ValueError("Response is not a PDF")
                    if path.suffix == ".html" and b"<" not in prefix:
                        raise ValueError("Response is not HTML")
                    receipt = {"requested_url": source["content_url"], "final_url": response.url,
                               "retrieved_at": utc_now(), "sha256": hasher.hexdigest(), "size_bytes": file_bytes,
                               "content_type": mime, "encoding": response.headers.get_content_charset() or "utf-8",
                               "etag": response.headers.get("ETag"), "last_modified": response.headers.get("Last-Modified")}
                    path.parent.mkdir(parents=True, exist_ok=True)
                    # Windows rename refuses existing destinations. Raw data is immutable.
                    if path.exists():
                        raise FileExistsError(path)
                    partial.rename(path)
                    write_json(receipt_path, receipt)
                    record.update(status="downloaded", bytes=file_bytes)
        except (OSError, ValueError, KeyError) as exc:
            if isinstance(exc, InterruptedError):
                raise
            record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            if isinstance(exc, urllib.error.HTTPError) and exc.code in {403, 429}:
                halted = f"http_{exc.code}: batch stopped; no retry"
        records.append(record)
        print(json.dumps(record), flush=True)
        if received >= config["max_download_bytes"]:
            halted = "download byte ceiling reached"
    write_json(run_dir / "download.json", {"received_bytes": received, "records": records})
    return records


HIDDEN_TAGS = {"script", "style", "nav", "footer", "header", "aside", "form", "button", "noscript"}


def hidden_node(node: Node) -> bool:
    style = re.sub(r"\s+", "", node.attrs.get("style", "")).lower()
    return (node.tag in HIDDEN_TAGS or "hidden" in node.attrs or node.attrs.get("aria-hidden", "").lower() == "true"
            or "display:none" in style or "visibility:hidden" in style)


class Node:
    def __init__(
        self,
        tag: str,
        attrs: Sequence[tuple[str, str | None]] = (),
        parent: Node | None = None,
    ) -> None:
        self.tag = tag
        self.attrs: dict[str, Any] = dict(attrs)
        self.parent = parent
        self.children: list[Node | str] = []

    def text(self) -> str:
        if hidden_node(self):
            return ""
        return "".join(c.text() if isinstance(c, Node) else c for c in self.children)

    def walk(self) -> Iterator[Node]:
        yield self
        for child in self.children:
            if isinstance(child, Node):
                yield from child.walk()


class DOM(HTMLParser):
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Node("root")
        self.current = self.root

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        node = Node(tag, attrs, self.current)
        self.current.children.append(node)
        if tag == "br":
            node.children.append("\n")
        if tag not in self.VOID:
            self.current = node

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in self.VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        node = self.current
        while node.parent:
            if node.tag == tag:
                self.current = node.parent
                return
            node = node.parent

    def handle_data(self, data: str) -> None:
        self.current.children.append(data)


def selector(node: Node) -> str:
    parts = []
    while node.parent:
        peers = [c for c in node.parent.children if isinstance(c, Node) and c.tag == node.tag]
        parts.append(f"{node.tag}:nth-of-type({peers.index(node) + 1})")
        node = node.parent
    return " > ".join(reversed(parts))


HTML_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
HTML_STRUCTURAL_TAGS = {"p", "ul", "ol", "dl", "table", "div", "blockquote", *HTML_HEADING_TAGS}
HTML_TOC_LABELS = {"on this page:", "on this page", "contents", "contents:"}


def _select_article_container(dom: DOM, source: Mapping[str, Any]) -> Node:
    nodes = list(dom.root.walk())
    # Site-specific primary content, then semantic fallbacks; never extract the whole body.
    target_cls = "main-content" if "ncbi.nlm.nih.gov" in source["content_url"] else "dk-page-content"
    candidates = [n for n in nodes if target_cls in (n.attrs.get("class") or "").split()]
    if not candidates:
        candidates = [n for n in nodes if n.tag == "article"] or [
            n for n in nodes if n.tag == "main" or n.attrs.get("role") == "main"
        ]
    if not candidates:
        raise ValueError("No known primary article container; quarantine instead of extracting navigation")
    return max(candidates, key=lambda n: len(n.text()))


def _is_heading_link(item: Node, heading_ids: set[str]) -> bool:
    links = [c for c in item.walk() if c.tag == "a"]
    if len(links) != 1 or normalize(item.text()) != normalize(links[0].text()):
        return False
    href = links[0].attrs.get("href", "")
    return href.startswith("#") and href[1:] in heading_ids


def _find_toc_nodes(container: Node) -> set[Node]:
    heading_ids = {n.attrs["id"] for n in container.walk() if n.tag in HTML_HEADING_TAGS and n.attrs.get("id")}
    navigation_nodes = set()
    for node in container.walk():
        if node.tag not in {"ul", "ol"}:
            continue
        items = [c for c in node.children if isinstance(c, Node)]
        if not items or any(c.tag != "li" for c in items) or not all(_is_heading_link(item, heading_ids) for item in items):
            continue
        navigation_nodes.update(items)
        siblings = [c for c in node.parent.children if isinstance(c, Node)]
        position = siblings.index(node)
        if position and normalize(siblings[position - 1].text()).casefold() in HTML_TOC_LABELS:
            navigation_nodes.add(siblings[position - 1])
    return navigation_nodes


def _extract_table_text(node: Node) -> str:
    rows = []
    for row in node.walk():
        if row.tag == "tr":
            cells = [normalize(c.text()) for c in row.children if isinstance(c, Node) and c.tag in {"td", "th"}]
            if cells:
                rows.append(" | ".join(cells))
    return "\n".join(rows)


def _walk_html_blocks(container: Node, navigation_nodes: set[Node]) -> list[dict[str, Any]]:
    headings: list[tuple[int, str]] = []
    blocks: list[dict[str, Any]] = []

    def append_block(node: Node, text: str, kind: str, fragment_index: int | None = None) -> None:
        if not text:
            return
        locator: dict[str, Any] = {"css_selector": selector(node), "html_id": node.attrs.get("id")}
        if fragment_index is not None:
            locator["fragment_index"] = fragment_index
        blocks.append({"text": text, "kind": kind, "section_path": [h[1] for h in headings], "locator": locator})

    def visit_mixed_children(node: Node) -> None:
        pending, fragment_index = [], 0
        for child in node.children:
            if isinstance(child, Node) and child.tag in HTML_STRUCTURAL_TAGS:
                append_block(node, normalize("".join(pending)), "paragraph", fragment_index)
                pending, fragment_index = [], fragment_index + 1
                visit(child)
            else:
                pending.append(child.text() if isinstance(child, Node) else child)
        append_block(node, normalize("".join(pending)), "paragraph", fragment_index)

    def visit(node: Node) -> None:
        if hidden_node(node):
            return
        if node in navigation_nodes:
            append_block(node, normalize(node.text()), "navigation")
            return
        if node.tag in HTML_HEADING_TAGS:
            level = int(node.tag[1])
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, normalize(node.text())))
            return
        if node.tag == "table":
            append_block(node, _extract_table_text(node), "table")
            return
        if node.tag in {"p", "li", "dt", "dd", "figcaption", "blockquote"}:
            if any(isinstance(c, Node) and c.tag in HTML_STRUCTURAL_TAGS for c in node.children):
                visit_mixed_children(node)
            else:
                append_block(node, normalize(node.text()), "paragraph")
            return
        for child in node.children:
            if isinstance(child, Node):
                visit(child)

    visit(container)
    return blocks


def extract_html(data: bytes, source: Mapping[str, Any], encoding: str = "utf-8") -> list[dict[str, Any]]:
    dom = DOM()
    dom.feed(data.decode(encoding, errors="replace"))
    container = _select_article_container(dom, source)
    navigation_nodes = _find_toc_nodes(container)
    return _walk_html_blocks(container, navigation_nodes)


def extract_pdf(path: str | Path) -> list[dict[str, Any]]:
    import pymupdf
    blocks = []
    with pymupdf.open(path) as pdf:
        if pdf.needs_pass:
            raise ValueError("Encrypted PDF")
        for page_index, page in enumerate(pdf):
            stop_check()
            for block in page.get_text("blocks", sort=True):
                if block[6] != 0:
                    continue
                text = normalize(block[4])
                if text:
                    blocks.append({"text": text, "kind": "pdf_block", "section_path": [],
                                   "locator": {"page": page_index + 1, "bbox": list(block[:4]), "pdf_block": block[5]}})
        if len(blocks) < len(pdf) or sum(len(b["text"]) for b in blocks) < 500:
            raise ValueError("PDF text layer insufficient; OCR requires separate resource approval")
    return blocks


EXCLUDED_SECTION = re.compile(r"(?:gestational|pregnan|type\s*1\b|children|adolescen|youth|thai kỳ|thai nghén|trẻ em|típ\s*1\b)", re.I)
IN_SCOPE_SECTION = re.compile(r"(?:type\s*2\b|típ\s*2\b|týp\s*2\b|t2d\b|t2dm\b)", re.I)
NONCONTENT_SECTION = re.compile(r"^(?:references|bibliography|acknowledg\w*|copyright|related (?:topics|information)|clinical trials|tài liệu tham khảo)$", re.I)


def filter_blocks(
    blocks: Sequence[Mapping[str, Any]],
    source: Mapping[str, Any],
    config: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    kept, rejected = [], []
    seen = {}
    for i, original in enumerate(blocks):
        block = {**original, "block_id": f"b{i:05d}"}
        text = block["text"]
        reason = None
        # A mixed type-1/type-2 comparison is retained for review, not discarded.
        excluded_heading = any(EXCLUDED_SECTION.search(s) and not IN_SCOPE_SECTION.search(s) for s in block["section_path"])
        mixed_heading = any(EXCLUDED_SECTION.search(s) and IN_SCOPE_SECTION.search(s) for s in block["section_path"])
        if block.get("exclude_reason"):
            reason = block["exclude_reason"]
        elif block["kind"] == "navigation":
            reason = "article_navigation"
        elif any(NONCONTENT_SECTION.search(s.strip()) for s in block["section_path"]):
            reason = "bibliography_or_boilerplate"
        elif excluded_heading:
            reason = "out_of_scope_section"
        elif not re.search(r"[^\W\d_]", text) and block["kind"] != "table":
            reason = "nontext"
        elif text.count("\ufffd") > max(1, len(text) * .002):
            reason = "encoding_damage"
        key = (text, tuple(block["section_path"]), block["kind"], block["locator"].get("page"))
        if reason is None and key in seen:
            reason = "exact_duplicate_block"
            block["duplicate_of"] = seen[key]
        if reason:
            rejected.append({**block, "reason": reason})
        else:
            seen[key] = block["block_id"]
            block["scope_review_required"] = mixed_heading or bool(EXCLUDED_SECTION.search(text))
            block["short_context_review_required"] = len(text) < config["min_block_chars"] and block["kind"] != "table"
            # PDF layout blocks cannot safely establish section/table semantics automatically.
            block["layout_review_required"] = block.get("layout_review_required", block["kind"] == "pdf_block")
            kept.append(block)
    return kept, rejected


def word_windows(text: str, maximum: int, overlap: int) -> Iterator[tuple[int, int, int]]:
    if maximum <= 0 or overlap < 0 or overlap >= maximum:
        raise ValueError("Require 0 <= overlap < maximum")
    words = list(re.finditer(r"\S+", text))
    start = 0
    while start < len(words):
        end = min(len(words), start + maximum)
        # Prefer a sentence end, but keep at least half the budget and forward progress.
        if end < len(words):
            for candidate in range(end, max(start + maximum // 2, start + overlap + 1), -1):
                if re.search(r"[.!?;][\"')\]]?$", words[candidate - 1].group()):
                    end = candidate
                    break
        yield words[start].start(), words[end - 1].end(), end - start
        if end == len(words):
            break
        start = end - overlap


def make_chunks(document: dict[str, Any], config: Mapping[str, Any]) -> list[dict[str, Any]]:
    chunks = []
    offset = 0
    groups = []
    for block in document["blocks"]:
        block["start_char"] = offset
        block["end_char"] = offset + len(block["text"])
        # Pack contiguous prose in the same section; preserve every contributing locator.
        key = (tuple(block["section_path"]), block["kind"] if block["kind"] in {"table", "table_row", "pdf_block"} else "prose")
        if groups and groups[-1][0] == key and key[1] == "prose":
            groups[-1][1].append(block)
        else:
            groups.append((key, [block]))
        offset += len(block["text"]) + 2
    document["text"] = "\n\n".join(b["text"] for b in document["blocks"])
    for key, group in groups:
        base = group[0]["start_char"]
        group_text = document["text"][base:group[-1]["end_char"]]
        windows = word_windows(group_text, config["chunk_max_words"], config["chunk_overlap_words"])
        for start, end, count in windows:
            text = group_text[start:end]
            contributors = [b for b in group if b["start_char"] < base+end and b["end_char"] > base+start]
            block = contributors[0]
            spans = [{"block_id": b["block_id"], "start_char": max(base+start,b["start_char"]),
                      "end_char": min(base+end,b["end_char"]), "locator": b["locator"]} for b in contributors]
            cid = digest(f'{document["document_id"]}:{document["version_id"]}:{base+start}:{base+end}:{text}'.encode())
            flags = [name for name in ("scope_review_required", "layout_review_required") if any(b.get(name) for b in contributors)]
            if count < 20 and any(b.get("short_context_review_required") for b in contributors):
                flags.append("short_context_review_required")
            if any(b["kind"] in {"table", "table_row"} for b in contributors):
                flags.append("table_review_required")
            chunks.append({"chunk_id": cid, "document_id": document["document_id"], "version_id": document["version_id"],
                           "block_id": block["block_id"], "text": text, "word_count": count,
                           "start_char": base + start, "end_char": base + end, "section_path": block["section_path"],
                           "locator": block["locator"], "source_url": document["source_url"],
                           "source_spans": spans, "rights_status": document["rights_status"],
                           "extraction": document.get("extraction", {"method": "html_dom"}),
                           "usage_scope": "local_research", "rights_verified": False,
                           "raw_sha256": document["raw_sha256"], "language": document["language"],
                           "jurisdiction": document["jurisdiction"], "audience": document["audience"],
                           "currency_status": "unverified", "review_flags": flags,
                           # Technical quality only, not a license or currency certification.
                           "index_eligible": not flags})
    for chunk in chunks:
        if document["text"][chunk["start_char"]:chunk["end_char"]] != chunk["text"]:
            raise AssertionError("Chunk provenance mismatch")
    return chunks


def process_sources(
    root: Path,
    sources: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    run_id: str,
) -> dict[str, Any]:
    normalized_dir = safe_path(root, f"data/normalized/{run_id}")
    chunk_dir = safe_path(root, f"data/chunks/{run_id}")
    documents, chunks, quarantine, rejected, results = [], [], [], [], []
    config_hash = digest(json.dumps(config, sort_keys=True).encode())
    code_hash = digest(Path(__file__).read_bytes() + Path(__file__).with_name("pdf_ingestion.py").read_bytes())
    for source in sources:
        stop_check()
        try:
            path = safe_path(root, source["raw_path"])
            if path.stat().st_size > config["max_file_bytes"]:
                raise ValueError("Raw file exceeds maximum")
            receipt = json.loads(safe_path(root, source["raw_path"] + ".receipt.json").read_text(encoding="utf-8"))
            raw = path.read_bytes()
            raw_hash = digest(raw)
            if raw_hash != receipt["sha256"] or len(raw) != receipt["size_bytes"] or source["content_url"] != receipt["requested_url"]:
                raise ValueError("Raw integrity/receipt mismatch")
            if path.suffix == ".pdf":
                if raw_hash != "305fc9c51d54418f5798e7691d59f94d24545e0dd728945e2225794730694486":
                    raise ValueError("PDF layout policy is only validated for the reviewed source hash")
                from dacntt.corpus.pdf_ingestion import extract_layout
                blocks = extract_layout(path, safe_path(root, f"outputs/ingestion/{run_id}/pdf"))
                repair_path = safe_path(root, f"outputs/ingestion/{run_id}/pdf/unicode_repair.json")
                repair = json.loads(repair_path.read_text(encoding="utf-8"))
                extraction = {"method": "embedded_font_unicode_repair_and_layout", "repair_manifest": str(repair_path),
                              "derived_path": repair["repaired_path"], "derived_sha256": repair["derived_sha256"]}
            else:
                blocks = extract_html(raw, source, receipt["encoding"])
                extraction = {"method": "html_dom"}
            kept, dropped = filter_blocks(blocks, source, config)
            if sum(len(b["text"]) for b in kept) < 300:
                raise ValueError("Insufficient main article text after filtering")
            document = {"document_id": source["document_id"], "title": source["title"], "language": source["language"],
                        "jurisdiction": source["jurisdiction"], "audience": source["audience"],
                        "version_id": digest(f"{raw_hash}:{config_hash}:{code_hash}".encode()),
                        "pipeline_code_sha256": code_hash, "extraction": extraction,
                        "raw_sha256": raw_hash, "raw_path": source["raw_path"], "source_url": receipt["final_url"],
                        "retrieved_at": receipt["retrieved_at"], "source_metadata_as_supplied": source,
                        "rights_status": source["rights_status"], "currency_status": "unverified", "blocks": kept}
            doc_chunks = make_chunks(document, config)
            documents.append(document)
            chunks.extend(c for c in doc_chunks if c["index_eligible"])
            quarantine.extend(c for c in doc_chunks if not c["index_eligible"])
            rejected.extend({"document_id": source["document_id"], **b} for b in dropped)
            result = {"document_id": source["document_id"], "status": "processed", "extracted_blocks": len(blocks),
                      "kept_blocks": len(kept), "rejected_blocks": len(dropped), "chunks": len(doc_chunks),
                      "index_eligible_chunks": sum(c["index_eligible"] for c in doc_chunks)}
        except (OSError, ValueError, KeyError, ImportError) as exc:
            if isinstance(exc, InterruptedError):
                raise
            result = {"document_id": source["document_id"], "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        results.append(result)
        print(json.dumps(result), flush=True)
    # Group duplicate chunks while retaining all original citation locations.
    duplicate_groups = collections.defaultdict(list)
    for chunk in chunks:
        key = (chunk["document_id"], chunk["text"], tuple(chunk["section_path"]), chunk["locator"].get("page"))
        duplicate_groups[key].append(chunk)
    duplicates = []
    unique = []
    for group in duplicate_groups.values():
        unique.append(group[0])
        for duplicate in group[1:]:
            duplicates.append({"duplicate_of": group[0]["chunk_id"], **duplicate})
    write_jsonl(normalized_dir / "documents.jsonl", documents)
    write_jsonl(normalized_dir / "rejected_blocks.jsonl", rejected)
    write_jsonl(chunk_dir / "chunks.jsonl", unique)
    write_jsonl(chunk_dir / "quarantine.jsonl", quarantine)
    write_jsonl(chunk_dir / "duplicates.jsonl", duplicates)
    all_chunks = chunks + quarantine
    return {"documents": results, "processed_documents": len(documents), "failed_documents": sum(r["status"] == "failed" for r in results),
            "index_eligible_chunks": len(unique), "quarantined_chunks": len(quarantine), "duplicate_chunks": len(duplicates),
            "rejected_blocks": len(rejected), "total_chunks_before_dedup": len(all_chunks),
            "normalized_path": str(normalized_dir / "documents.jsonl"), "chunks_path": str(chunk_dir / "chunks.jsonl"),
            "quarantine_path": str(chunk_dir / "quarantine.jsonl"),
            "provenance_checks_passed": len(all_chunks), "word_count_max": max((c["word_count"] for c in all_chunks), default=0),
            "review_flag_counts": dict(collections.Counter(f for c in all_chunks for f in c["review_flags"])),
            "limits": ["Word budgets are whitespace words, not model tokens.", "No OCR or semantic near-duplicate model.",
                       "Currency and supplied dates/rights are not certified by extraction; quality eligibility is for local research.",
                       "Image-only regions are excluded; mixed-population blocks and tables remain in review output."]}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("download", "process", "all", "validate"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--config", default="configs/ingestion.json")
    parser.add_argument("--approved-download", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    config = json.loads(safe_path(root, args.config).read_text(encoding="utf-8-sig"))
    if not 0 <= config["chunk_overlap_words"] < config["chunk_max_words"]:
        raise ValueError("Invalid chunk budgets")
    sources = read_jsonl(safe_path(root, config["source_manifest"]))
    validate_sources(root, sources, config)
    if args.stage == "validate":
        print(json.dumps({"validated_sources": len(sources), "pipeline_version": PIPELINE_VERSION}))
        return 0
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    run_dir = safe_path(root, f"outputs/ingestion/{run_id}")
    run_dir.mkdir(parents=True)
    write_json(run_dir / "config.json", config)
    write_jsonl(run_dir / "sources.jsonl", sources)
    summary = {"run_id": run_id, "pipeline_version": PIPELINE_VERSION, "started_at": utc_now(), "config": config}
    if args.stage in {"download", "all"}:
        summary["download"] = download_sources(root, sources, config, run_dir, args.approved_download)
    if args.stage in {"process", "all"}:
        summary.update(process_sources(root, sources, config, run_id))
    summary["finished_at"] = utc_now()
    write_json(run_dir / "summary.json", summary)
    print(json.dumps({"summary": str(run_dir / "summary.json"), "processed_documents": summary.get("processed_documents"), "index_eligible_chunks": summary.get("index_eligible_chunks")}), flush=True)
    return 1 if summary.get("failed_documents") or any(r["status"] not in {"downloaded", "cached"} for r in summary.get("download", [])) else 0


if __name__ == "__main__":
    sys.exit(main())
