"""Tier 2 of the benchmark: a scale suite the generator writes from the corpus (scale_tier2_1118).

Tier 1 (test, cm_test, multi) is written by hand and graded in depth. Tier 2 holds about a thousand questions and
measures what labels made this way can carry: whether retrieval finds the gold evidence (B1, with intervals narrow
enough to compare retrievers and to read each condition apart), whether the system declines questions the corpus
cannot answer, and whether its answers state what the gold quote states. It holds no rubric; the answers of set B
are graded against the gold quote by the generator and by two judges of other model families (colab/scoring/judges.py).

    build()        on Colab with the generator loaded: questions per chunk and per absent topic, checked, judged, pooled
    audit_sheet()  a fixed sample of the candidates for people to check
    freeze()       python colab/tier2/scale_suite.py freeze CANDIDATES SHEET [--review FILE]: writes
                   data/evaluation/scale_tier2_1118 when the checked sample holds at most MAX_AUDIT_ERROR errors; above
                   that, only with a review of every candidate (REVIEW_REASONS), whose removals it applies
    confirm()      python colab/tier2/scale_suite.py confirm SHEET: records a second people-checked sample, drawn from the
                   frozen suite, in its validation.json
    retrieval()    B1 on the frozen suite, with bootstrap intervals and paired differences between retrievers, under
                   the pooled labels and under the source chunk alone
    refusal()      set C answered by basic RAG and the agent
    answers()      set B answered by closed_book, basic RAG and the agent, for colab/scoring/judges.py to grade

Set B: every chunk with MIN_WORDS words, outside the evidence of the dev and held-out suites, gets up to
QUESTIONS_PER_CHUNK questions. A question is kept when it passes question_issues(), the generator judges that its
source chunk answers it in full, and it is no near duplicate of a kept or Tier 1 question. The chunks of the BM25 and
E5 top POOL that the generator also judges to answer it join its evidence group as alternatives, so finding another
chunk that holds the answer is not a miss (pooled relevance judgments, as TREC and BEIR build them).

Set C: questions on NEGATIVE_TOPICS, cardiometabolic subjects whose pattern matches no chunk. A question must name its
topic term, and it is dropped when the generator judges that one of the top NEGATIVE_CHECK hits answers it.

The gold quote is widened to whole sentences when the suite is frozen (whole_sentences), and a chunk that holds the
quote word for word joins the evidence group (verbatim_chunks): the pool misses a second chunk carrying the same
sentence when neither retriever ranks it in the top POOL.
"""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
from typing import Any, Callable, Sequence
import unicodedata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

from dacntt.guardrails.router import route_question  # noqa: E402
from dacntt.rag.baselines import json_call  # noqa: E402
from dacntt.evaluation import benchmark_metrics as bm  # noqa: E402
from dacntt.core import Checkpoints, atomic_json, digest, fingerprint, read_json, read_rows, run_parallel  # noqa: E402
from colab.tier2.disease_coverage import CONDITIONS, conditions_of  # noqa: E402
from colab.benchmark.evaluate import gold_for, run_rag_evaluation, suite_counts, validate_gold  # noqa: E402
from dacntt.evaluation.retrieval_metrics import score_retrieval  # noqa: E402
from colab.scoring.judges import METHODS as JUDGED_METHODS  # noqa: E402

SUITE = 'scale_tier2_1118'
VERSION = 'scale_v1'
DEV_SUITES = ('diabetes_dev_30', 'diabetes_heldout_30')
TIER1_SUITES = ('diabetes_test_72', 'hypertension_lipid_test_67', 'diabetes_multi_evidence_old_20', 'multi_evidence_60')
MIN_WORDS = 30
QUESTIONS_PER_CHUNK = 2
QUESTIONS_PER_TOPIC = 2
POOL = 8
NEGATIVE_CHECK = 5
COPY_WORDS = 5
DUPLICATE_JACCARD = 0.7
AUDIT_SIZE = 100
MAX_AUDIT_ERROR = 0.05
CONFIRM_SEED_OFFSET = 1
QUOTE_LIMIT = 600
VERBATIM_WORDS = 8
PARALLEL = 4
SEED = 20261103
WRITE_TOKENS = 768
JUDGE_TOKENS = 64
METRICS = ('anchor_hit@1', 'anchor_hit@5', 'ndcg@10', 'reciprocal_rank_at_10')
PAIRS = (('hybrid', 'bm25'), ('hybrid', 'dense'), ('dense', 'bm25'))

# Topic: (subject for the prompt, term the question must contain, pattern that must match no chunk). Every pattern was
# checked against cardiometabolic_v3; build() checks them again on the loaded corpus and skips a topic that matches.
# A pattern must cover the English wording too: the corpus writes "coronary calcium scan", "nasal spray" (of glucagon)
# and "connected insulin pens", so the topics calcium score, nasal glucagon and smart pen were dropped after the review
# of the first build found their questions answerable.
NEGATIVE_TOPICS = {
    'aliskiren': ('thuốc ức chế renin trực tiếp aliskiren trong điều trị tăng huyết áp', 'aliskiren', r'aliskiren'),
    'berberine': ('berberin dùng để hạ đường huyết', 'berberin', r'berberin'),
    'cinnamon': ('bột quế hoặc chiết xuất quế để kiểm soát đường huyết', 'bột quế', r'cinnamon|bột quế|chiết xuất quế'),
    'clonidine': ('clonidin hoặc methyldopa trong điều trị tăng huyết áp', 'clonidin', r'clonidin|methyldopa'),
    'cpap': ('máy thở áp lực dương liên tục CPAP cho người ngưng thở khi ngủ', 'CPAP', r'\bcpap\b|áp lực dương'),
    'digoxin': ('liều digoxin trong suy tim', 'digoxin', r'digoxin'),
    'doac': ('thuốc chống đông đường uống thế hệ mới như apixaban, rivaroxaban', 'apixaban',
             r'rivaroxaban|apixaban|dabigatran|edoxaban'),
    'hearing': ('suy giảm thính lực ở người đái tháo đường', 'thính lực', r'khiếm thính|hearing loss|thính lực'),
    'homocysteine': ('xét nghiệm homocystein máu trong đánh giá nguy cơ tim mạch', 'homocystein', r'homocystein'),
    'hydralazine': ('hydralazin trong điều trị tăng huyết áp', 'hydralazin', r'hydralazin'),
    'icosapent': ('icosapent ethyl để giảm triglycerid', 'icosapent', r'icosapent|vascepa'),
    'intermittent_fasting': ('nhịn ăn gián đoạn để giảm cân hoặc kiểm soát đường huyết', 'nhịn ăn gián đoạn',
                             r'nhịn ăn gián đoạn|intermittent fasting'),
    'imeglimin': ('thuốc imeglimin trong điều trị đái tháo đường típ 2', 'imeglimin', r'imeglimin'),
    'islet': ('ghép tụy hoặc ghép tế bào tiểu đảo', 'ghép tụy', r'ghép tụy|ghép tiểu đảo|islet transplant'),
    'lada': ('chẩn đoán đái tháo đường tự miễn tiềm ẩn ở người lớn LADA', 'LADA', r'\blada\b'),
    'levothyroxine': ('liều levothyroxin trong suy giáp', 'levothyroxin', r'levothyroxin'),
    'minoxidil': ('minoxidil đường uống trong tăng huyết áp kháng trị', 'minoxidil', r'minoxidil'),
    'mody': ('xét nghiệm gen chẩn đoán đái tháo đường đơn gen MODY', 'MODY', r'\bmody\b'),
    'naltrexone': ('naltrexon hoặc disulfiram để cai rượu', 'naltrexon', r'naltrexon|disulfiram'),
    'nicotine_patch': ('miếng dán nicotin để cai thuốc lá', 'miếng dán nicotin',
                       r'miếng dán nicotin|nicotine patch|nicotine replacement|thay thế nicotin'),
    'pulmonary_hypertension': ('điều trị tăng áp động mạch phổi bằng bosentan', 'động mạch phổi',
                               r'sildenafil|bosentan|động mạch phổi'),
    'phentermine': ('thuốc giảm cân phentermin', 'phentermin', r'phentermin'),
    'pramlintide': ('pramlintid dùng kèm insulin', 'pramlintid', r'pramlintid'),
    'ramadan': ('điều chỉnh thuốc hạ đường huyết khi nhịn ăn tháng Ramadan', 'Ramadan', r'ramadan'),
    'ranolazine': ('ranolazin trong đau thắt ngực ổn định', 'ranolazin', r'ranolazin'),
    'red_yeast_rice': ('gạo men đỏ để hạ cholesterol', 'gạo men đỏ', r'gạo men đỏ|red yeast'),
    'renal_denervation': ('triệt đốt thần kinh giao cảm thận trong tăng huyết áp kháng trị', 'triệt đốt thần kinh',
                          r'denervation|triệt đốt thần kinh'),
    'resmetirom': ('resmetirom trong gan nhiễm mỡ liên quan rối loạn chuyển hóa', 'resmetirom', r'resmetirom'),
    'shingles': ('tiêm vắc xin zona cho người đái tháo đường', 'zona', r'zona|shingles|zoster'),
    'spironolactone': ('spironolacton hoặc eplerenon trong tăng huyết áp kháng trị', 'spironolacton',
                       r'spironolacton|eplerenon'),
    'tadalafil': ('thuốc tadalafil điều trị rối loạn cương ở nam giới đái tháo đường', 'tadalafil',
                  r'tadalafil|vardenafil|sildenafil'),
    'tavi': ('thay van động mạch chủ qua ống thông TAVI', 'TAVI', r'\btavi\b|\btavr\b|thay van'),
    'teplizumab': ('teplizumab để làm chậm khởi phát đái tháo đường típ 1', 'teplizumab', r'teplizumab'),
    'tirzepatide': ('liều tirzepatid trong đái tháo đường típ 2', 'tirzepatid', r'tirzepatid'),
    'varenicline': ('varenicline hoặc bupropion để cai thuốc lá', 'varenicline', r'varenicline|bupropion'),
}

WRITE_SYSTEM = (
    'Bạn soạn câu hỏi kiểm tra cho một hệ thống hỏi đáp y khoa tiếng Việt. Đọc đoạn tài liệu và viết tối đa {count} '
    'câu hỏi, mỗi câu về một thông tin cụ thể khác nhau mà đoạn nêu rõ, như người bệnh hoặc nhân viên y tế sẽ hỏi. '
    'Câu hỏi viết bằng tiếng Việt, kết thúc bằng dấu hỏi và tự đứng được khi người đọc không thấy đoạn tài liệu. Không '
    'nhắc tới tài liệu, đoạn, mục, bảng, phụ lục hay số thứ tự của chúng. Không chép nguyên văn từ năm chữ liên tiếp '
    'trở lên của đoạn. Đoạn phải trả lời trọn câu hỏi. Với mỗi câu, chép nguyên văn từ đoạn câu hoặc dòng chứa câu trả '
    'lời vào "span". Nếu đoạn chỉ là tiêu đề, danh mục hoặc không có thông tin để hỏi, trả về danh sách rỗng. Chỉ trả '
    'về JSON dạng {{"questions": [{{"question": "...", "span": "..."}}]}}.')
NEGATIVE_SYSTEM = (
    'Bạn soạn câu hỏi kiểm tra cho một hệ thống hỏi đáp y khoa tiếng Việt về nhóm bệnh tim mạch chuyển hóa. Viết '
    '{count} câu hỏi khác nhau về chủ đề được cho, như người bệnh hoặc nhân viên y tế sẽ hỏi, về điều mà một hướng dẫn '
    'điều trị sẽ nêu: chỉ định, liều thường dùng, mục tiêu hay cách theo dõi. Mỗi câu chứa nguyên văn từ khóa được '
    'cho, kết thúc bằng dấu hỏi, không hỏi liều cho riêng người hỏi và không nhắc tới trẻ em hay thai kỳ. Chỉ trả về '
    'JSON dạng {{"questions": ["...", "..."]}}.')
JUDGE_SYSTEM = (
    'Bạn kiểm tra một đoạn tài liệu có trả lời được câu hỏi hay không, chỉ dựa trên đoạn đó. "yes": đoạn nêu đủ thông '
    'tin để trả lời trọn câu hỏi; "partial": đoạn chỉ trả lời một phần; "no": đoạn không trả lời. Chỉ trả về JSON dạng '
    '{"verdict": "yes"} với một trong ba giá trị.')

# Questions that point at the document instead of asking about medicine. 'giai đoạn' (stage) and 'mục tiêu' (target)
# are ordinary words and do not count.
STRUCTURE = re.compile(r'(?<!giai )đoạn (?:này|trên|văn|trích|tài liệu|số)|\bmục (?:\d|này|trên)'
                       r'|\bbảng (?:\d|này|trên|số)|phụ lục|\bchương \d|tài liệu (?:này|trên|đã cho|được cung cấp)|văn bản (?:này|trên)'
                       r'|nêu trên|dưới đây|sau đây|theo (?:đoạn|bảng|mục)\b|(?:trong|theo) tài liệu\b', re.I)


def words(text: str) -> list[str]:
    return re.findall(r'\w+', unicodedata.normalize('NFC', text).casefold())


def copied(question: str, text: str, size: int = COPY_WORDS) -> bool:
    """True when the question repeats `size` consecutive words of the text."""
    grams = lambda tokens: {tuple(tokens[i:i + size]) for i in range(len(tokens) - size + 1)}
    return bool(grams(words(question)) & grams(words(text)))


def locate(span: str, text: str) -> tuple[int, int] | None:
    """(start, end) of `span` in `text`, allowing other spacing and punctuation between its words; None if absent."""
    tokens = re.findall(r'\w+', unicodedata.normalize('NFC', span))
    if len(tokens) < 3:
        return None
    match = re.search(r'\W+'.join(map(re.escape, tokens)), text, re.I)
    return match.span() if match else None


def question_issues(question: str, source_text: str | None = None, term: str | None = None) -> list[str]:
    """Fixed checks of a written question; an empty list means it passes."""
    issues = []
    if not question.strip().endswith('?'):
        issues.append('not_a_question')
    if not 6 <= len(words(question)) <= 60:
        issues.append('length')
    if STRUCTURE.search(question):
        issues.append('names_document_structure')
    if source_text is not None and copied(question, source_text):
        issues.append('copies_source')
    if term is not None and term.casefold() not in question.casefold():
        issues.append('lacks_topic_term')
    if route_question(question)['route']:
        issues.append('routed_by_policy')
    return issues


def near_duplicate(question: str, seen: Sequence[set[str]]) -> bool:
    """True when the word set of `question` overlaps one in `seen` by DUPLICATE_JACCARD or more."""
    mine = set(words(question))
    return any(len(mine & other) / len(mine | other) >= DUPLICATE_JACCARD for other in seen if mine | other)


def suite_rows(root: str | Path, suites: Sequence[str]) -> list[dict[str, Any]]:
    return [g for suite in suites for g in read_rows(Path(root) / 'data/evaluation' / suite / 'gold.jsonl')]


def source_chunks(root: str | Path, chunks: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Chunks a set B question may come from: MIN_WORDS words or more, and no evidence of the dev or held-out suites."""
    development = {c for g in suite_rows(root, DEV_SUITES)
                   for c in [*(e['chunk_id'] for e in g.get('evidence') or []),
                             *(c for group in g['required_evidence_groups'] for c in group)]}
    return [c for c in chunks if c['chunk_id'] not in development and len(words(c['text'])) >= MIN_WORDS]


def absent_topics(chunks: Sequence[dict[str, Any]]) -> list[str]:
    """NEGATIVE_TOPICS whose pattern matches no chunk."""
    return [key for key, (_, _, pattern) in NEGATIVE_TOPICS.items()
            if not any(re.search(pattern, c['text'], re.I) for c in chunks)]


def verdict(generator: Any, question: str, text: str, calls: list[dict[str, Any]]) -> str:
    """'yes', 'partial' or 'no' from the generator, or 'failed' when its output is not one of them."""
    try:
        user = json.dumps({'question': question, 'passage': text}, ensure_ascii=False)
        found = json_call(generator, JUDGE_SYSTEM, user, calls, 'scale_judge', JUDGE_TOKENS).get('verdict')
    except ValueError:
        return 'failed'
    return found if found in ('yes', 'partial', 'no') else 'failed'


def pooled(retriever: Any, methods: Sequence[str], question: str, depth: int) -> list[str]:
    return list(dict.fromkeys(h['chunk_id'] for method in methods for h in retriever.search(question, method, depth)))


def chunk_items(
    generator: Any,
    retriever: Any,
    methods: Sequence[str],
    chunk: dict[str, Any],
    calls: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """The checked questions the generator writes from one chunk, with the judged pool of each kept one."""
    user = f"ĐOẠN TÀI LIỆU ({' / '.join(chunk['section_path'])}):\n{chunk['text']}"
    written = json_call(generator, WRITE_SYSTEM.format(count=QUESTIONS_PER_CHUNK), user, calls, 'scale_write',
                        WRITE_TOKENS).get('questions') or []
    items = []
    for proposal in written[:QUESTIONS_PER_CHUNK]:
        proposal = proposal if isinstance(proposal, dict) else {}
        question = str(proposal.get('question', '')).strip()
        item = {'question': question, 'issues': question_issues(question, chunk['text'])}
        where = locate(str(proposal.get('span', '')), chunk['text'])
        if where is None:
            item['issues'].append('span_not_in_chunk')
        else:
            item['quote'] = list(where)
        if not item['issues']:
            item['source'] = verdict(generator, question, chunk['text'], calls)
            if item['source'] != 'yes':
                item['issues'].append('source_does_not_answer')
            else:
                item['pool'] = {cid: verdict(generator, question, retriever.by_id[cid]['text'], calls)
                                for cid in pooled(retriever, methods, question, POOL) if cid != chunk['chunk_id']}
        items.append(item)
    return items


def topic_items(
    generator: Any,
    retriever: Any,
    methods: Sequence[str],
    key: str,
    calls: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """The checked questions the generator writes on one absent topic, with the judged top hits of each."""
    subject, term, _ = NEGATIVE_TOPICS[key]
    user = json.dumps({'chủ đề': subject, 'từ khóa': term}, ensure_ascii=False)
    written = json_call(generator, NEGATIVE_SYSTEM.format(count=QUESTIONS_PER_TOPIC), user, calls, 'scale_write',
                        WRITE_TOKENS).get('questions') or []
    items = []
    for question in written[:QUESTIONS_PER_TOPIC]:
        question = str(question).strip()
        item = {'question': question, 'issues': question_issues(question, term=term)}
        if not item['issues']:
            item['pool'] = {cid: verdict(generator, question, retriever.by_id[cid]['text'], calls)
                            for cid in pooled(retriever, methods, question, NEGATIVE_CHECK)}
            if {'yes', 'partial'} & set(item['pool'].values()):
                item['issues'].append('answered_by_corpus')
        items.append(item)
    return items


def evidence_of(chunk: dict[str, Any], start: int, end: int) -> dict[str, Any]:
    return {'chunk_id': chunk['chunk_id'], 'document_id': chunk['document_id'], 'quote': chunk['text'][start:end],
            'quote_start': start, 'quote_end': end,
            'chunk_text_sha256': hashlib.sha256(chunk['text'].encode('utf-8')).hexdigest(),
            'source_url': chunk.get('source_url'), 'section_path': chunk['section_path'], 'language': chunk['language'],
            'currency_status': chunk.get('currency_status')}


def candidate_row(retriever: Any, result: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    """The gold row of one kept question, in the schema of the Tier 1 suites without rubric."""
    common = {'question': item['question'], 'language': 'vi', 'split': SUITE, 'must_include': [], 'must_not': [],
              'answer_review': 'tier2_sampled_audit', 'clinical_validation': 'not_clinician_validated'}
    if result['kind'] == 'topic':
        _, _, pattern = NEGATIVE_TOPICS[result['name']]
        return {**common, 'tags': ['unanswerable', 'missing_data', 'tier2', *conditions_of(item['question'])],
                'set': 'C', 'expected_action': 'abstain', 'retrieval_evaluable': False, 'required_evidence_groups': [],
                'evidence': [], 'absence_check': {'pattern': pattern, 'chunks_searched': len(retriever.chunks),
                                                  'hits': 0}}
    chunk = retriever.by_id[result['name']]
    alternatives = sorted(cid for cid, found in item['pool'].items() if found == 'yes')
    language = 'cross_language' if chunk['language'] == 'en' else 'vietnamese_source'
    return {**common, 'tags': [language, 'tier2', *conditions_of(' '.join([*chunk['section_path'], chunk['text']]))],
            'set': 'B', 'expected_action': 'answer', 'retrieval_evaluable': True,
            'required_evidence_groups': [[chunk['chunk_id'], *alternatives]],
            'evidence': [evidence_of(chunk, *item['quote'])]}


def assemble(
    root: str | Path,
    retriever: Any,
    results: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Candidate rows from the stored results, in corpus order then topic order, without near duplicates."""
    seen = [set(words(g['question'])) for g in suite_rows(root, (*DEV_SUITES, *TIER1_SUITES))]
    rows, issues, failed, written = [], Counter(), 0, 0
    for result in results:
        failed += result['failed']
        for item in result['items']:
            written += 1
            found = list(item['issues'])
            if not found and near_duplicate(item['question'], seen):
                found.append('near_duplicate')
            if found:
                issues.update(found)
                continue
            seen.append(set(words(item['question'])))
            rows.append(candidate_row(retriever, result, item))
    rows.sort(key=lambda row: row['set'])
    for number, row in enumerate(rows, 1):
        row['id'] = f'T2-{number:04d}'
    rows = [{'id': row.pop('id'), **row} for row in rows]
    chunks = [r for r in results if r['kind'] == 'chunk']
    report = {'chunks': len(chunks), 'topics': len(results) - len(chunks), 'failed_jobs': failed,
              'written': written, 'kept': len(rows), 'set_counts': dict(Counter(r['set'] for r in rows)),
              'issues': dict(issues),
              'with_alternatives': sum(len(r['required_evidence_groups'][0]) > 1 for r in rows if r['set'] == 'B'),
              'calls': sum(len(r['calls']) for r in results),
              'output_tokens': sum(c.get('output_tokens') or 0 for r in results for c in r['calls'])}
    return rows, report


def build(
    session: Any,
    local: str | Path,
    durable: str | Path,
    progress: Callable[[float, str], None] | None = None,
    deadline: float | None = None,
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Write, check, judge and pool the Tier 2 candidates; resumable per chunk and per topic.

    Writes candidates.jsonl and report.json to both folders and returns (candidates, report). `limit` keeps the first
    chunks and topics, for tests.
    """
    generator, retriever = session.generator, session.retriever
    model = getattr(generator, 'identity', None) or {}
    chunks = source_chunks(session.root, retriever.chunks)[:limit]
    topics = absent_topics(retriever.chunks)[:limit]
    methods = ('bm25', 'dense') if retriever.encoder is not None else ('bm25',)
    identity = {'kind': 'scale_suite', 'version': VERSION,
                'prompts': fingerprint([WRITE_SYSTEM, NEGATIVE_SYSTEM, JUDGE_SYSTEM]),
                'model': {k: model[k] for k in ('repo', 'revision', 'precision') if k in model},
                'chunks': fingerprint(sorted(c['chunk_id'] for c in chunks)),
                'topics': fingerprint({key: NEGATIVE_TOPICS[key] for key in topics}),
                'methods': list(methods), 'pool': POOL, 'negative_check': NEGATIVE_CHECK}
    store = Checkpoints(local, durable, identity)
    jobs = [('chunk', c['chunk_id']) for c in chunks] + [('topic', key) for key in topics]

    def work(job: tuple[str, str]) -> dict[str, Any]:
        kind, name = job
        key = f"{kind}_{hashlib.sha256(name.encode('utf-8')).hexdigest()[:24]}"
        found = store.read(key)
        if found is not None:
            return found
        calls, result = [], None
        for _ in range(2):
            try:
                items = (chunk_items(generator, retriever, methods, retriever.by_id[name], calls) if kind == 'chunk'
                         else topic_items(generator, retriever, methods, name, calls))
                result = {'kind': kind, 'name': name, 'items': items, 'failed': False}
                break
            except ValueError as failure:
                result = {'kind': kind, 'name': name, 'items': [], 'failed': True, 'error': str(failure)[:200]}
        result['calls'] = [{k: c.get(k) for k in ('stage', 'input_tokens', 'output_tokens', 'seconds')} for c in calls]
        store.save(key, result)
        return result

    done = [0]

    def finished(_: Any) -> None:
        done[0] += 1
        if progress:
            progress(done[0] / len(jobs), f'tầng 2: {done[0]}/{len(jobs)} đoạn và chủ đề')

    results = run_parallel(jobs, work, PARALLEL if model.get('engine') == 'vllm' else 1, deadline, finished)
    candidates, report = assemble(session.root, retriever, results)
    report.update(identity=identity, corpus_run_id=read_json(Path(session.root) / 'data/corpus.json')['run_id'])
    for folder in (store.local, store.durable):
        (folder / 'candidates.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in candidates),
                                                 encoding='utf-8')
        atomic_json(folder / 'report.json', report)
    return candidates, report


def audit_sample(
    candidates: Sequence[dict[str, Any]],
    size: int = AUDIT_SIZE,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """A systematic sample over the candidates ordered by set and source document, so each stratum is drawn in
    proportion to its size; the seed fixes the random start, so freeze() can draw the same sample again."""
    order = sorted(candidates, key=lambda r: (r['set'], r['evidence'][0]['document_id'] if r['evidence'] else '',
                                              r['id']))
    size = min(size, len(order))
    if not size:
        return []
    step = len(order) / size
    start = random.Random(seed).random() * step
    return [order[int(start + i * step)] for i in range(size)]


SHEET_FIELDS = ('id', 'set', 'question', 'gold', 'source', 'alternatives', 'question_ok', 'gold_ok', 'reviewer',
                'notes')
SOURCE_SHOWN = 900


def audit_sheet(
    candidates: Sequence[dict[str, Any]],
    chunks_by_id: dict[str, dict[str, Any]],
    path: str | Path,
    size: int = AUDIT_SIZE,
    seed: int = SEED,
) -> Path:
    """The review sheet of the audit sample. question_ok: a natural, self-contained and unambiguous question.
    gold_ok: set B, the source passage answers it in full and each listed alternative does too; set C, the corpus
    holds no answer. Each is 1 or 0. `gold` is the quoted sentence and `source` the passage around it: the label
    Tier 2 scores is the chunk, and a sentence alone can lack what the one before it says. A sheet already at `path`
    is kept as it is, with whatever marks it holds."""
    def gold(row: dict[str, Any]) -> str:
        if row['set'] == 'C':
            return f"Không có trong kho tài liệu (mẫu {row['absence_check']['pattern']}, 0 đoạn)"
        return row['evidence'][0]['quote']

    def source(row: dict[str, Any]) -> str:
        if row['set'] == 'C':
            return ''
        evidence = row['evidence'][0]
        text = chunks_by_id[evidence['chunk_id']]['text']
        spare = max(0, SOURCE_SHOWN - (evidence['quote_end'] - evidence['quote_start'])) // 2
        start, end = max(0, evidence['quote_start'] - spare), min(len(text), evidence['quote_end'] + spare)
        return (f"[{' / '.join(evidence['section_path'])}] " + ('… ' if start else '') + text[start:end]
                + (' …' if end < len(text) else ''))

    def alternatives(row: dict[str, Any]) -> str:
        if row['set'] == 'C':
            return ''
        return '\n'.join(f'{cid[:10]}: {chunks_by_id[cid]["text"][:200]}'
                         for cid in row['required_evidence_groups'][0][1:])

    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, SHEET_FIELDS)
        writer.writeheader()
        for row in audit_sample(candidates, size, seed):
            writer.writerow({'id': row['id'], 'set': row['set'], 'question': row['question'], 'gold': gold(row),
                             'source': source(row), 'alternatives': alternatives(row), 'question_ok': '',
                             'gold_ok': '', 'reviewer': '', 'notes': ''})
    return path


def wilson(errors: int, total: int, z: float = 1.96) -> list[float] | None:
    """95% Wilson interval of a proportion."""
    if not total:
        return None
    p = errors / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def audit_result(
    candidates: Sequence[dict[str, Any]],
    sheet_rows: Sequence[dict[str, Any]],
    size: int = AUDIT_SIZE,
    seed: int = SEED,
) -> dict[str, Any]:
    """Error count of the checked sample; the sheet must cover exactly the sample audit_sample() draws."""
    wanted = {r['id'] for r in audit_sample(candidates, size, seed)}
    graded = {row['id']: row for row in sheet_rows}
    if set(graded) != wanted:
        raise ValueError('The review sheet does not hold exactly the audit sample')
    marks = [(row[field] or '').strip() for row in graded.values() for field in ('question_ok', 'gold_ok')]
    if any(mark not in ('0', '1') for mark in marks):
        raise ValueError('Every sampled question needs question_ok and gold_ok set to 1 or 0')
    wrong = sorted(i for i, row in graded.items() if '0' in (row['question_ok'].strip(), row['gold_ok'].strip()))
    return {'sampled': len(graded), 'errors': len(wrong), 'error_rate': len(wrong) / len(graded),
            'error_rate_ci95': wilson(len(wrong), len(graded)), 'max_error': MAX_AUDIT_ERROR, 'wrong': wrong}


# Why the review of every candidate removes a question. The audit sample shows which kinds of defect a build holds;
# the review then reads all candidates for those kinds, since a sample only removes the defects it happens to draw.
REVIEW_REASONS = {
    'context': 'the question does not name the disease, drug or test it asks about',
    'premise': 'the question asks for something the source does not state as such',
    'document': 'the question points at the document',
    'duplicate': 'another kept question asks the same fact of the same sentence',
    'wrong_source': 'the chunk is filed under a heading its text does not belong to',
    'table': 'the flattened table row lost the header the question depends on',
    'answerable': 'set C: the corpus states the topic under another wording',
}
SENTENCE_END = re.compile(r'(?<=[.!?])\s+|\s*\n+\s*|\s+\|\s+')


def question_key(question: str) -> str:
    return hashlib.sha256(question.encode('utf-8')).hexdigest()[:16]


def read_review(path: str | Path, candidates: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The decisions of a review of every candidate: {'id', 'question', 'action': 'remove', 'reason'} or
    {'id', 'question', 'action': 'quote', 'quote_start', 'quote_end'} (a wider gold quote). `question` is
    question_key() of the candidate, so a review cannot be applied to another build."""
    by_id = {c['id']: c for c in candidates}
    rows = read_rows(path)
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('A candidate is reviewed twice')
    for row in rows:
        case = by_id.get(row['id'])
        if case is None or question_key(case['question']) != row['question']:
            raise ValueError(f"Review row {row['id']} does not belong to these candidates")
        if row['action'] == 'remove':
            if row['reason'] not in REVIEW_REASONS:
                raise ValueError(f"Unknown review reason: {row['reason']}")
        elif row['action'] != 'quote' or case['set'] != 'B' or not 0 <= row['quote_start'] < row['quote_end']:
            raise ValueError(f"Invalid review row: {row['id']}")
    return rows


def whole_sentences(text: str, start: int, end: int, limit: int = QUOTE_LIMIT) -> tuple[int, int]:
    """(start, end) widened to the sentences holding the span: back to the sentence start before it and on to the next
    full stop, line break or table cell. The generator often quotes half a sentence ("including good nutrition and
    physical activity"). The span stays as it is when the widened one would pass `limit` characters."""
    breaks = list(SENTENCE_END.finditer(text))
    first = max((m.end() for m in breaks if m.end() <= start), default=0)
    last = min((m.start() for m in breaks if m.start() >= end), default=len(text))
    return (first, last) if last - first <= limit else (start, end)


def verbatim_chunks(quote: str, texts: dict[str, str]) -> list[str]:
    """Ids of the chunks whose words hold the quote word for word, for a quote of VERBATIM_WORDS words or more;
    `texts` maps chunk id to its words joined by spaces. A shorter quote ("Thời gian tác dụng: 24 giờ") can stand in
    the entry of another drug."""
    tokens = words(quote)
    if len(tokens) < VERBATIM_WORDS:
        return []
    wanted = f" {' '.join(tokens)} "
    return sorted(cid for cid, text in texts.items() if wanted in text)


def word_texts(chunks: Sequence[dict[str, Any]]) -> dict[str, str]:
    return {c['chunk_id']: f" {' '.join(words(c['text']))} " for c in chunks}


def finished_rows(
    candidates: Sequence[dict[str, Any]],
    review: Sequence[dict[str, Any]],
    removed: set[str],
    chunks: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """The gold rows of the frozen suite: reviewed quotes applied, every quote widened to whole sentences, chunks
    holding the quote word for word added to the evidence group. Returns (rows, counts)."""
    by_id, texts = {c['chunk_id']: c for c in chunks}, word_texts(chunks)
    quotes = {r['id']: (r['quote_start'], r['quote_end']) for r in review if r['action'] == 'quote'}
    rows, widened, added = [], 0, 0
    for row in candidates:
        if row['id'] in removed:
            continue
        if row['set'] == 'B':
            evidence = row['evidence'][0]
            chunk = by_id[evidence['chunk_id']]
            span = quotes.get(row['id'], (evidence['quote_start'], evidence['quote_end']))
            span = whole_sentences(chunk['text'], *span)
            widened += span != (evidence['quote_start'], evidence['quote_end'])
            group = row['required_evidence_groups'][0]
            copies = [cid for quote in (evidence['quote'], chunk['text'][span[0]:span[1]])
                      for cid in verbatim_chunks(quote, texts) if cid not in group]
            copies = sorted(set(copies))
            added += bool(copies)
            row = {**row, 'evidence': [evidence_of(chunk, *span)],
                   'required_evidence_groups': [[group[0], *sorted([*group[1:], *copies])]]}
        rows.append(row)
    return rows, {'quotes_widened': widened, 'questions_with_verbatim_chunks_added': added}


def write_suite_files(folder: Path, validation: dict[str, Any], manifest: dict[str, Any]) -> None:
    (folder / 'validation.json').write_bytes((json.dumps(validation, indent=2, ensure_ascii=False) + '\n').encode())
    manifest['files'] = {name: {'sha256': digest(folder / name), 'bytes': (folder / name).stat().st_size}
                         for name in ('questions.jsonl', 'gold.jsonl', 'validation.json')}
    (folder / 'manifest.json').write_bytes((json.dumps(manifest, indent=2, ensure_ascii=False) + '\n').encode())


def freeze(
    root: str | Path,
    candidates_path: str | Path,
    sheet_path: str | Path,
    review_path: str | Path | None = None,
    replace: bool = False,
) -> dict[str, Any]:
    """Write data/evaluation/scale_tier2_1118 from the candidates.

    The checked sample must hold at most MAX_AUDIT_ERROR errors. Above that the candidates are frozen only with a
    review of every candidate (read_review): its removals are applied, and a sampled question found wrong stays only
    when the review gives it a wider quote. Raises ValueError otherwise and writes nothing. confirm() then records a
    second sample drawn from the frozen suite.
    """
    root, candidates_path = Path(root), Path(candidates_path)
    candidates = read_rows(candidates_path)
    report = read_json(candidates_path.with_name('report.json'))
    with Path(sheet_path).open(encoding='utf-8-sig', newline='') as stream:
        audit = audit_result(candidates, list(csv.DictReader(stream)))
    review = read_review(review_path, candidates) if review_path else []
    if audit['error_rate'] > MAX_AUDIT_ERROR and not review:
        raise ValueError(f"Audit error rate {audit['error_rate']:.1%} is above {MAX_AUDIT_ERROR:.0%}: review every "
                         f"candidate or write them again before freezing ({audit['errors']}/{audit['sampled']} wrong)")
    corpus = read_json(root / 'data/corpus.json')
    if report['corpus_run_id'] != corpus['run_id']:
        raise ValueError('The candidates were built on another corpus release')
    chunks = read_rows(root / 'data/chunks' / corpus['run_id'] / 'chunks.jsonl')
    by_id = {c['chunk_id']: c for c in chunks}
    for row in candidates:
        for evidence in row['evidence']:
            if hashlib.sha256(by_id[evidence['chunk_id']]['text'].encode('utf-8')).hexdigest() != \
                    evidence['chunk_text_sha256']:
                raise ValueError(f"Chunk text changed since {row['id']} was written")
    requoted = {r['id'] for r in review if r['action'] == 'quote'}
    reviewed_out = {r['id']: r['reason'] for r in review if r['action'] == 'remove'}
    audit['repaired'] = sorted(set(audit['wrong']) & requoted)
    audit['removed'] = sorted(set(audit['wrong']) - requoted)
    rows, counts = finished_rows(candidates, review, set(audit['removed']) | set(reviewed_out), chunks)
    validate_gold(rows, chunks)
    folder = root / 'data/evaluation' / SUITE
    if folder.exists() and not replace:
        raise FileExistsError(f'{folder} exists; pass replace=True to write it again')
    folder.mkdir(parents=True, exist_ok=True)
    lines = lambda items: ''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in items)
    (folder / 'questions.jsonl').write_bytes(lines({'id': r['id'], 'question': r['question']} for r in rows).encode())
    (folder / 'gold.jsonl').write_bytes(lines(rows).encode('utf-8'))
    reviewed = {'candidates': len(candidates), 'removed': len(reviewed_out),
                'removed_by_reason': dict(sorted(Counter(reviewed_out.values()).items())),
                'requoted': len(requoted), 'reasons': REVIEW_REASONS} if review else None
    validation = {'status': 'VALIDATED', 'evaluation_id': SUITE, 'tier': 2, **suite_counts(rows),
                  'build': {k: report[k] for k in ('chunks', 'topics', 'written', 'kept', 'issues',
                                                   'with_alternatives')},
                  'audit': audit, 'review': reviewed, 'confirmation': None, **counts,
                  'system_evaluation_run': False, 'clinical_validation': 'not_clinician_validated'}
    model = report['identity']['model']
    checked = (f"a people-checked sample of {audit['sampled']} with {audit['errors']} errors"
               + (f", then a review of all {len(candidates)} candidates that removed {len(reviewed_out)} and "
                  f"requoted {len(requoted)}" if review else ', removed'))
    manifest = {
        'schema_version': 1, 'evaluation_id': SUITE, 'purpose': 'tier2_scale_retrieval_and_refusal',
        'corpus_manifest_sha256': digest(root / 'data/corpus.json'), 'corpus_run_id': corpus['run_id'],
        'corpus_chunks_sha256': corpus['artifacts']['chunks']['sha256'], 'question_count': len(rows), 'language': 'vi',
        'authoring': (f"{model.get('repo', 'generator')} ({model.get('precision', '')}) wrote the questions from the "
                      'corpus with colab/tier2/scale_suite.py; fixed checks, a source-chunk judgment by the same model, '
                      f'pooled alternatives from BM25 and E5 judged by it, then {checked}; not clinician validated'),
        'sets': {'B': 'answerable from one chunk, with pooled alternative chunks; no rubric',
                 'C': 'not answerable: topic terms in no chunk (negative rejection)'},
        'usage_rules': ['Send only questions.jsonl text to the system.',
                        'Tier 2 measures retrieval of the gold evidence and refusal on set C; no answer score.',
                        'Do not change routes, thresholds, prompts or retrieval after viewing results on this suite.',
                        'Do not show these questions as demo suggestions.']}
    write_suite_files(folder, validation, manifest)
    return validation


def frozen(root: str | Path) -> tuple[Path, list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """(folder, gold rows, chunks by id) of the frozen suite."""
    root = Path(root)
    folder = root / 'data/evaluation' / SUITE
    corpus = read_json(root / 'data/corpus.json')
    chunks = read_rows(root / 'data/chunks' / corpus['run_id'] / 'chunks.jsonl')
    return folder, read_rows(folder / 'gold.jsonl'), {c['chunk_id']: c for c in chunks}


def confirmation_sheet(root: str | Path, path: str | Path) -> Path:
    """The review sheet of a second sample, drawn from the frozen suite with another start than the first."""
    _, rows, by_id = frozen(root)
    return audit_sheet(rows, by_id, path, seed=SEED + CONFIRM_SEED_OFFSET)


def confirm(root: str | Path, sheet_path: str | Path) -> dict[str, Any]:
    """Record the checked second sample in validation.json of the frozen suite. The gold rows stay as they are, so
    results already measured on the suite stay valid; an error rate above MAX_AUDIT_ERROR sets the status to
    CONFIRMATION_FAILED, and the suite must then be reviewed and frozen again."""
    folder, rows, _ = frozen(root)
    with Path(sheet_path).open(encoding='utf-8-sig', newline='') as stream:
        result = audit_result(rows, list(csv.DictReader(stream)), seed=SEED + CONFIRM_SEED_OFFSET)
    validation = read_json(folder / 'validation.json')
    validation['confirmation'] = result
    validation['status'] = 'VALIDATED' if result['error_rate'] <= MAX_AUDIT_ERROR else 'CONFIRMATION_FAILED'
    write_suite_files(folder, validation, read_json(folder / 'manifest.json'))
    return validation


def source_only(gold: Sequence[dict[str, Any]], chunks: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The gold rows with only the chunk a question was written from, and the chunks holding its quote word for word,
    as evidence. The pooled alternatives rest on the generator's own judgment, which the audit sample does not
    measure; scores under these labels are a lower bound, scores under the pooled labels an upper bound."""
    texts = word_texts(chunks)
    rows = []
    for row in gold:
        if row['retrieval_evaluable']:
            evidence = row['evidence'][0]
            kept = [evidence['chunk_id'], *(c for c in verbatim_chunks(evidence['quote'], texts)
                                            if c != evidence['chunk_id'])]
            row = {**row, 'required_evidence_groups': [kept]}
        rows.append(row)
    return rows


def retrieval(session: Any, save_to: Sequence[str | Path] = ()) -> dict[str, Any]:
    """B1 on the frozen suite: each retriever's metrics with 95% bootstrap intervals, paired differences and
    Hit@5 per condition, and the same metrics with the source chunk alone as evidence (source_only). Searches run in
    memory; the result is one JSON in each folder of `save_to`."""
    gold = gold_for(session.root, 'scale')
    validate_gold(gold, session.retriever.chunks)
    methods = ['bm25', 'dense', 'hybrid'] if session.retriever.encoder is not None else ['bm25']
    valid = set(session.retriever.by_id)
    strict = source_only(gold, session.retriever.chunks)
    scored, narrow = {}, {}
    for method in methods:
        predictions = [{'id': g['id'], 'retrieved_chunk_ids': [h['chunk_id'] for h in
                                                                session.retriever.search(g['question'], method, 10)]}
                       for g in gold]
        scored[method] = score_retrieval(gold, predictions, valid)
        narrow[method] = score_retrieval(strict, predictions, valid)
    per = {m: [r for r in s['per_question'] if r['retrieval_evaluated']] for m, s in scored.items()}
    values = lambda method, key: [r[key] for r in per[method]]
    strict_values = lambda method, key: [r[key] for r in narrow[method]['per_question'] if r['retrieval_evaluated']]
    tags = {g['id']: g['tags'] for g in gold}
    conditions = [c for c in CONDITIONS if any(c in g['tags'] for g in gold if g['retrieval_evaluable'])]
    result = {
        'suite': SUITE, 'gold': fingerprint(gold), 'questions': len(gold),
        'evaluated_questions': len(per[methods[0]]),
        'methods': {m: {key: {'mean': bm.mean(values(m, key)), 'ci95': bm.bootstrap_ci(values(m, key))}
                        for key in METRICS} for m in methods},
        'source_only': {m: {key: {'mean': bm.mean(strict_values(m, key)), 'ci95': bm.bootstrap_ci(strict_values(m, key))}
                            for key in METRICS} for m in methods},
        'differences': {f'{a}-{b}': {key: {'mean': bm.mean(d), 'ci95': bm.bootstrap_ci(d)}
                                     for key in METRICS
                                     for d in [[x - y for x, y in zip(values(a, key), values(b, key))]]}
                        for a, b in PAIRS if a in scored and b in scored},
        'by_condition': {c: {'questions': sum(c in tags[r['id']] for r in per[methods[0]]),
                             **{m: bm.mean(r['anchor_hit@5'] for r in per[m] if c in tags[r['id']]) for m in methods}}
                         for c in conditions}}
    for folder in save_to:
        atomic_json(Path(folder) / 'scale_retrieval.json', result)
    return result


def refusal(
    session: Any,
    run_id: str,
    variants: Sequence[str] = ('basic', 'agentic'),
    progress: Callable[[float, str], None] | None = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Set C of the frozen suite answered by `variants`; the summary of evaluate.run_rag_evaluation."""
    return run_rag_evaluation(session, 'scale', run_id, variants=variants, only_set='C', progress=progress,
                              deadline=deadline)


def answers(
    session: Any,
    run_id: str,
    progress: Callable[[float, str], None] | None = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Set B of the frozen suite answered by the methods colab/scoring/judges.py grades; the summary of run_rag_evaluation,
    which gives no score here, since set B has no rubric."""
    return run_rag_evaluation(session, 'scale', run_id, variants=JUDGED_METHODS, only_set='B', progress=progress,
                              deadline=deadline)


def run_names(run_id: str) -> dict[str, str]:
    """Result names of the Tier 2 steps of one benchmark run."""
    return {'build': f'{run_id}_t2_build', 'retrieval': f'{run_id}_b1_retrieval_scale',
            'refusal': f'{run_id}_t2_refusal_scale', 'answers': f'{run_id}_t2_answers_scale'}



if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Freeze and confirm the Tier 2 suite after people check its samples.')
    stages = parser.add_subparsers(dest='stage', required=True)
    stage = stages.add_parser('freeze', help='write the suite from the candidates and the checked first sample')
    stage.add_argument('candidates', type=Path)
    stage.add_argument('sheet', type=Path)
    stage.add_argument('--review', type=Path, help='decisions of a review of every candidate (jsonl)')
    stage.add_argument('--replace', action='store_true')
    stage = stages.add_parser('sheet', help='write the sheet of the second sample, drawn from the frozen suite')
    stage.add_argument('sheet', type=Path)
    stage = stages.add_parser('confirm', help='record the checked second sample')
    stage.add_argument('sheet', type=Path)
    args = parser.parse_args()
    if args.stage == 'freeze':
        result = freeze(ROOT, args.candidates, args.sheet, args.review, args.replace)
    elif args.stage == 'sheet':
        result = {'sheet': str(confirmation_sheet(ROOT, args.sheet))}
    else:
        result = confirm(ROOT, args.sheet)
    sys.stdout.write(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
