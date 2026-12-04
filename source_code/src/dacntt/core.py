"""Shared helpers of the research workflow: JSON I/O, corpus loading, prompts, citations, parallel runs, checkpoints
and review sheets. The bundle bootstrap helpers live in dacntt.bundle and are re-exported here."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any

# Re-exported: the rest of the project imports these from dacntt.core.
from dacntt.bundle import check_runtime_imports as check_runtime_imports
from dacntt.bundle import digest as digest
from dacntt.bundle import read_json as read_json
from dacntt.bundle import safe_extract as safe_extract
from dacntt.bundle import safe_relative as safe_relative
from dacntt.bundle import verify_bundle as verify_bundle
from dacntt.config import config_dir, load_experiment_config, load_json_config, load_prompts


def read_rows(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode('utf-8')


def parse_object(text: str) -> dict[str, Any]:
    """Parse one JSON object, tolerating a single Markdown code fence."""
    value = text.strip()
    if value.startswith('```'):
        value = re.sub(r'^```(?:json)?\s*|\s*```$', '', value)
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError('Expected a JSON object')
    return parsed


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json_bytes(value)).hexdigest()


def partial_path(path: str | Path) -> Path:
    """A temporary name beside `path` that no other process uses: two Colab runtimes may write to one Drive folder."""
    path = Path(path)
    return path.with_name(f'{path.name}.{os.getpid()}.{os.urandom(4).hex()}.partial')


def atomic_json(path: str | Path, value: Any) -> None:
    atomic_bytes(path, json_bytes(value))


def atomic_text(path: str | Path, text: str) -> None:
    atomic_bytes(path, text.encode('utf-8'))


def atomic_bytes(path: str | Path, data: bytes) -> None:
    """Write `data` to a temporary file beside `path`, then replace `path`, so a reader never sees a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = partial_path(path)
    with temp.open('wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    # Windows scanners/indexers can briefly hold a handle on a recently written target file (WinError 5).
    for attempt in range(5):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == 4:
                temp.unlink(missing_ok=True)
                raise
            time.sleep(0.02 * (attempt + 1))


# Top-level project folders; a path recorded on another machine is kept from the first of these onward.
PROJECT_FOLDERS = ('data', 'configs', 'outputs', 'src', 'colab', 'tests')


def project_relative(recorded: str | Path) -> str:
    """Project-relative form of a recorded path, whichever machine or folder it was written on."""
    parts = [p for p in str(recorded).replace('\\', '/').split('/') if p]
    start = next((i for i, p in enumerate(parts) if p in PROJECT_FOLDERS), None)
    if start is None:
        raise ValueError(f'Path outside the project folders: {recorded!r}')
    name = '/'.join(parts[start:])
    safe_relative(name)
    return name


# E5 passage index of the corpus release named by data/corpus.json (colab/build/build_corpus.py).
INDEX_DIR = str(load_experiment_config()['corpus']['index_dir'])


def load_corpus(root: str | Path) -> list[dict[str, Any]]:
    root = Path(root)
    manifest = read_json(root / 'data/corpus.json')
    release = root / 'data/chunks' / manifest['run_id']
    safe_relative(f"data/chunks/{manifest['run_id']}")
    audit = read_json(release / 'audit.json')
    chunks_path = release / 'chunks.jsonl'
    if manifest.get('status') != 'source_reviewed_local_research' or manifest.get('schema_version') != 2:
        raise ValueError('Source-reviewed corpus required')
    if digest(release / 'audit.json') != manifest['audit_sha256']:
        raise ValueError('Audit checksum mismatch')
    if audit['status'] != 'PASS' or manifest['artifacts']['chunks'] != audit['artifacts']['chunks']:
        raise ValueError('Corpus not consistent with audit')
    if digest(chunks_path) != manifest['artifacts']['chunks']['sha256']:
        raise ValueError('Chunk checksum mismatch')
    chunks = read_rows(chunks_path)
    if len(chunks) != audit['output_chunks'] or len({c['chunk_id'] for c in chunks}) != len(chunks):
        raise ValueError('Unexpected corpus count or duplicate IDs')
    if any(not c.get('index_eligible') or c.get('review_flags') for c in chunks):
        raise ValueError('Unreviewed corpus entry')
    return chunks


# Vietnamese label of every source document (configs/source_labels.json), shown in prompts and in the interface.
SOURCE_LABELS: dict[str, str] = dict(load_json_config('source_labels.json', str(config_dir()))['labels'])


def source_label(document_id: str) -> str:
    """Label of a source document; the document ID when the label file lacks it."""
    return SOURCE_LABELS.get(document_id, document_id)


def source_regions(spans: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Page and bounding box of every PDF span, used to mark the source on page previews."""
    regions = []
    for span in spans:
        locators = list(span.get('locators', [])) + ([span['locator']] if 'locator' in span else [])
        if 'page' in span and 'bbox' in span:
            locators.append({'page': span['page'], 'bbox': span['bbox']})
        for loc in locators:
            if 'page' in loc and 'bbox' in loc:
                region = {'page': int(loc['page']), 'bbox': [round(float(x), 1) for x in loc['bbox']]}
                if region not in regions:
                    regions.append(region)
    return regions


def source_pages(spans: Sequence[Mapping[str, Any]]) -> list[int]:
    pages = {int(s['page']) for s in spans if 'page' in s}
    for span in spans:
        for loc in list(span.get('locators', [])) + ([span['locator']] if 'locator' in span else []):
            if 'page' in loc:
                pages.add(int(loc['page']))
    return sorted(pages)


ABSTAIN = 'KHÔNG ĐỦ BẰNG CHỨNG'  # the same marker as dacntt.guardrails.checks.ABSTAIN

# Answer prompt (configs/prompts.json). It asks for one self-contained claim per sentence, whole source sentences
# rather than paraphrases, and list items completed with words of their lead-in, so the claim gate can check each
# sentence against one source unit.
_CORE_PROMPTS = load_prompts('core')
FULL_SYSTEM = _CORE_PROMPTS['FULL_SYSTEM'].replace('{ABSTAIN}', ABSTAIN)

# Closed-book baseline of the benchmark (MedRAG, Xiong et al., Findings of ACL 2024, arXiv:2402.13178): the generator
# answers from its own knowledge, and the claim gate labels its draft against the retrieved documents.
CLOSED_BOOK_SYSTEM = _CORE_PROMPTS['CLOSED_BOOK_SYSTEM'].replace('{ABSTAIN}', ABSTAIN)

# Disease group of the corpus, as titles of the notebooks and the demo name it.
DOMAIN = 'nhóm bệnh tim mạch chuyển hóa'
# Published RAG architectures of benchmark step B6 (dacntt.rag.baselines): label, paper and retrieval of each.
BASELINES = {
    'naive_rag': {'label': 'Naive RAG', 'paper': 'Lewis et al., NeurIPS 2020; Gao et al., arXiv:2312.10997',
                  'retrieval': 'dense'},
    'hybrid_rerank': {'label': 'Hybrid RAG + reranker', 'paper': 'Gao et al., arXiv:2312.10997 (Advanced RAG); '
                      'Chen et al., arXiv:2402.03216 (BGE M3)', 'retrieval': 'rerank'},
    'crag': {'label': 'CRAG', 'paper': 'Yan et al., arXiv:2401.15884', 'retrieval': 'dense'},
    'lightrag': {'label': 'LightRAG', 'paper': 'Guo et al., arXiv:2410.05779', 'retrieval': 'graph'},
    'hipporag2': {'label': 'HippoRAG 2', 'paper': 'Gutierrez et al., ICML 2025, arXiv:2502.14802',
                  'retrieval': 'graph'},
    'react_rag': {'label': 'ReAct RAG', 'paper': 'Yao et al., ICLR 2023; Li et al., arXiv:2501.05366',
                  'retrieval': 'hybrid'},
    'sema_rag': {'label': 'SEMA-RAG', 'paper': 'Huang et al., Findings of ACL 2026, arXiv:2605.17101',
                 'retrieval': 'dense'},
    'mass_rag': {'label': 'MASS-RAG', 'paper': 'Xiao et al., Findings of ACL 2026, arXiv:2604.18509',
                 'retrieval': 'dense'},
}
CURRENCY = {'unverified': 'chưa xác minh'}


def model_document(doc: Mapping[str, Any]) -> str:
    """The only document fields the generator sees; locators and checksums stay out of the prompt."""
    header = [f"[{doc.get('citation_id', '?')}]"]
    if doc.get('source_label'):
        header.append('Nguồn: ' + doc['source_label'])
    if doc.get('title'):
        header.append('Mục: ' + doc['title'])
    if doc.get('language'):
        header.append('Ngôn ngữ: ' + doc['language'])
    if doc.get('currency_status'):
        header.append('Hiệu lực: ' + CURRENCY.get(doc['currency_status'], doc['currency_status']))
    return ' | '.join(header) + '\n' + doc['text']


def make_messages(
    question: str,
    documents: Sequence[Mapping[str, Any]],
    plan: Sequence[str] = (),
) -> list[dict[str, str]]:
    """Answer prompt: the documents, then the question, then the parts the agent planned when there are two or more."""
    blocks = '\n\n'.join(model_document(d) for d in documents) or '(không có tài liệu)'
    planned = ''.join(f'\n{i}. {part}' for i, part in enumerate(plan, 1)) if len(plan) > 1 else ''
    asked = f'\n\nCÁC VẾ CẦN TRẢ LỜI, THEO THỨ TỰ:{planned}' if planned else ''
    return [{'role': 'system', 'content': FULL_SYSTEM},
            {'role': 'user', 'content': f'TÀI LIỆU:\n\n{blocks}\n\nCÂU HỎI: {question}{asked}'}]


def closed_book_messages(question: str, documents: Sequence[Mapping[str, Any]] = ()) -> list[dict[str, str]]:
    """Closed-book prompt: the question alone. Documents are ignored, so fit_documents keeps all of them for checks."""
    return [{'role': 'system', 'content': CLOSED_BOOK_SYSTEM}, {'role': 'user', 'content': f'CÂU HỎI: {question}'}]


def fit_documents(
    question: str,
    documents: Sequence[dict[str, Any]],
    count_tokens: Callable[[list[dict[str, str]]], int],
    input_limit: int,
    build: Callable[[str, Sequence[Mapping[str, Any]]], list[dict[str, str]]] = make_messages,
) -> tuple[list[dict[str, str]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Preserve whole chunks and explicitly report every omission; never slice a table.

    `build(question, documents)` makes the prompt whose tokens are counted, so a caller with its own prompt is
    budgeted on that prompt.
    """
    kept, omitted = [], []
    if count_tokens(build(question, [])) > input_limit:
        raise ValueError('Question alone exceeds the input budget')
    for doc in documents:
        if count_tokens(build(question, kept + [doc])) <= input_limit:
            kept.append(doc)
        else:
            omitted.append({'chunk_id': doc['chunk_id'], 'reason': 'whole_document_exceeds_token_budget'})
    return build(question, kept), kept, omitted


CITATION_GROUP = re.compile(r'\[(\d{1,3}(?:\s*[,;]\s*\d{1,3})*)\]')


def cited_ids(answer: str) -> list[int]:
    """Citation IDs written as [1], [1, 3] or [1][2]."""
    return sorted({int(n) for group in CITATION_GROUP.findall(answer) for n in re.split(r'\s*[,;]\s*', group)})


def citation_check(answer: str, documents: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    used = set(cited_ids(answer))
    allowed = {d['citation_id'] for d in documents}
    return {'has_citations': bool(used), 'unknown_ids': sorted(used - allowed),
            'semantic_support_evaluated': False}


class TimeLimit(RuntimeError):
    """A step stopped at its deadline; every answer or grade finished before it is stored, so a rerun resumes."""


def past(deadline: float | None, clock: Callable[[], float] = time.monotonic) -> bool:
    return deadline is not None and clock() >= deadline


def run_parallel(
    items: Iterable[Any],
    work: Callable[[Any], Any],
    workers: int = 1,
    deadline: float | None = None,
    done: Callable[[Any], None] | None = None,
) -> list[Any]:
    """work(item) for every item, `workers` at a time, results in the order of `items`.

    No item starts after `deadline` (time.monotonic); items already running finish and are kept, then TimeLimit is
    raised. done(result) is called once per finished item, from one thread at a time. A failing item stops new starts;
    the first failure is raised after the running items end.
    """
    item_list = list(items)
    results: list[Any] = [None] * len(item_list)
    lock = threading.Lock()

    def finish(index: int, result: Any) -> None:
        results[index] = result
        if done is not None:
            with lock:
                done(result)

    if workers <= 1:
        for index, item in enumerate(item_list):
            if past(deadline):
                raise TimeLimit(f'{index} of {len(item_list)} items finished before the deadline')
            finish(index, work(item))
        return results
    failure, started = None, 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        running = {}
        while (started < len(item_list) or running) and (failure is None or running):
            while failure is None and started < len(item_list) and len(running) < workers and not past(deadline):
                running[pool.submit(work, item_list[started])] = started
                started += 1
            if not running:
                break
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                index = running.pop(future)
                try:
                    finish(index, future.result())
                except BaseException as error:  # noqa: BLE001 - re-raised once the running items end
                    failure = failure or error
    if failure is not None:
        raise failure
    if started < len(item_list):
        raise TimeLimit(f'{started} of {len(item_list)} items finished before the deadline')
    return results


class Checkpoints:
    """One durable JSON per completed question; resume only with the identical run identity."""
    def __init__(self, local: str | Path, durable: str | Path, identity: Mapping[str, Any]) -> None:
        self.local, self.durable = Path(local), Path(durable)
        self.identity = identity
        self.run_key = fingerprint(identity)
        self.local.mkdir(parents=True, exist_ok=True)
        self.durable.mkdir(parents=True, exist_ok=True)
        for folder in (self.local, self.durable):
            path = folder / 'run.json'
            if path.exists() and read_json(path) != identity:
                raise ValueError(f'Run ID already belongs to different inputs/configuration: {folder}')
            atomic_json(path, identity)

    def _name(self, key: str) -> str:
        if not re.fullmatch(r'[A-Za-z0-9_-]+', key):
            raise ValueError('Unsafe checkpoint key')
        return key + '.json'

    def read(self, key: str) -> Any:
        name = self._name(key)
        found = []
        for folder in (self.local, self.durable):
            path = folder / name
            if path.exists():
                envelope = read_json(path)
                if envelope['run_key'] != self.run_key or envelope['result_sha256'] != fingerprint(envelope['result']):
                    raise ValueError('Checkpoint mismatch or corruption')
                found.append(envelope)
        if not found:
            return None
        if any(e != found[0] for e in found):
            raise ValueError('Local and Drive checkpoints differ')
        for folder in (self.local, self.durable):
            if not (folder / name).exists():
                atomic_json(folder / name, found[0])
        return found[0]['result']

    def save(self, key: str, result: Any) -> None:
        # Round-trip through JSON so integer keys hash the same before and after a resume.
        result = json.loads(json_bytes(result))
        existing = self.read(key)
        if existing is not None and existing != result:
            raise ValueError('Refuse to replace a completed answer')
        envelope = {'run_key': self.run_key, 'result_sha256': fingerprint(result), 'result': result}
        for folder in (self.local, self.durable):
            atomic_json(folder / self._name(key), envelope)


def sheet_cell(value: Any) -> Any:
    """Spreadsheet-safe value: a leading apostrophe stops formula evaluation; escaped text stays unchanged."""
    if isinstance(value, str) and value.lstrip().startswith(('=', '+', '-', '@')):
        return "'" + value
    return value


def sheet_rows(path: str | Path) -> tuple[list[str], list[dict[str, str]]]:
    """Header and rows of a review sheet; one a spreadsheet saved with semicolons between fields is read too."""
    text = Path(path).read_text(encoding='utf-8-sig')
    header = text.split('\n', 1)[0]
    delimiter = ';' if header.count(';') > header.count(',') else ','
    reader = csv.DictReader(io.StringIO(text, newline=''), delimiter=delimiter)
    return list(reader.fieldnames or ()), list(reader)


def write_review_sheet(
    folders: Iterable[str | Path],
    name: str,
    fields: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
    key_fields: Sequence[str],
    review_fields: Sequence[str],
) -> dict[str, int]:
    """Write a review CSV to every folder, keeping each review value already entered for the same key.

    Local and Drive copies are merged. Conflicting entries or an unknown sheet format stop the write, so a
    rerun never discards a completed review.
    """
    folders = list(dict.fromkeys(Path(f) for f in folders))
    kept = {}
    for folder in folders:
        path = folder / name
        if not path.is_file():
            continue
        header, existing = sheet_rows(path)
        if not set(key_fields) <= set(header):
            raise ValueError(f'Review sheet has an unknown format; move it before rerunning: {path}')
        for row in existing:
            entry = kept.setdefault(tuple(row[k] for k in key_fields), {})
            for field in review_fields:
                value = (row.get(field) or '').strip()
                if value and entry.setdefault(field, value) != value:
                    raise ValueError(f'Review copies disagree for {row[key_fields[0]]}: {field}')
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    produced = set()
    for row in rows:
        key = tuple(str(row[k]) for k in key_fields)
        produced.add(key)
        merged = {**row, **kept.get(key, {})}
        writer.writerow({f: sheet_cell(merged.get(f, '')) for f in fields})
    orphans = sorted(k for k, v in kept.items() if k not in produced and v)
    for key in orphans:
        writer.writerow({f: sheet_cell({**dict(zip(key_fields, key)), **kept[key]}.get(f, '')) for f in fields})
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
        temp = partial_path(folder / name)
        temp.write_text(buffer.getvalue(), encoding='utf-8-sig', newline='')
        os.replace(temp, folder / name)
    return {'rows': len(rows), 'kept_reviews': sum(1 for k, v in kept.items() if k in produced and v),
            'orphan_reviews': len(orphans)}
