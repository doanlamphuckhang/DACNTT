"""Independent judges: models of other families than the generator grade answers a benchmark run stored.

Tier 2 set B has no rubric, only the gold quote each question was written from, so its answers carry no score of their
own (scale_suite). Here each question gets one criterion built from that quote (graded_case), and the stored answers of
closed_book, basic and agentic are graded with the rubric prompt of benchmark.Judge by:
- the generator itself (Qwen), in the Tier 2 notebook right after it answers, the judge Tier 1 uses;
- Gemma 4 31B and gpt-oss-120b, in a notebook of their own, one after the other on one GPU, each served by vLLM.

Before its grades count, an independent judge must give the gold quote of a question full credit and the quote of an
unrelated question none (controls, benchmark.judge_validity). The panel score of a question is the mean of the judges
that passed; Qwen's grades are reported beside it, so a preference of the generator for its own answers can be read.
Each independent judge also grades the Tier 1 answers of the main run, for its agreement with the Qwen judge there.
Grades are stored per request: a session that stops resumes, and a judge whose grades are all stored is not loaded.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.request

from colab.benchmark import benchmark
from dacntt.evaluation import benchmark_metrics as bm
from dacntt.core import Checkpoints, atomic_json, fingerprint, read_json, run_parallel
from colab.runtime import serving

JUDGES = {
    'gemma4': {'label': 'Gemma 4 31B', 'kind': 'judge_gemma4', 'repo': 'google/gemma-4-31B-it',
               'revision': '842da3794eaa0b77d5f08bae87a17459d91ff475', 'precision': 'bf16',
               # Thinking stays off. Gemma 4 still writes an empty thought block, which final_text removes, so the
               # special tokens around it are kept in the reply.
               'request': {'chat_template_kwargs': {'enable_thinking': False}, 'skip_special_tokens': False},
               'server': {'dtype': 'bfloat16', 'limits': {'image': 0}}, 'max_tokens': 768},
    'gpt_oss': {'label': 'gpt-oss-120b', 'kind': 'judge_gpt_oss', 'repo': 'openai/gpt-oss-120b',
                'revision': 'b5c939de8f754692c1647ca79fbf85e8c1e70f8a', 'precision': 'mxfp4',
                # A reasoning model: its analysis channel counts against max_tokens, so the budget is larger. On an
                # A100 vLLM runs its MXFP4 experts with Marlin kernels.
                'request': {'reasoning_effort': 'low'}, 'server': {'dtype': 'auto', 'limits': None}, 'max_tokens': 4096},
}
METHODS = ('closed_book', 'basic', 'agentic')
# Comparisons of the panel score; the first two are the main ones, each at the ALPHA of the benchmark.
PAIRS = (('closed_book', 'basic'), ('basic', 'agentic'), ('closed_book', 'agentic'))
ALPHA = 0.025
# Server settings of a judge: prompts stay under 4,000 tokens, gpt-oss adds its reasoning.
JUDGE_MODEL_LEN = 12288
JUDGE_MEMORY = 0.90
JUDGE_SEQUENCES = 16
JUDGE_WORKERS = 12
# Controls: a fixed sample of set B questions; a judge counts when its own-quote credit and its control credit stay
# within these bounds and few of its replies are unusable. Set before any answer was graded.
CONTROL_QUESTIONS = 150
MIN_CEILING = 0.90
MAX_CONTROL_CREDIT = 0.10
MAX_FAILURE_SHARE = 0.02
CRITERION_VERSION = 'quote_v1'
CRITERION = ('Trả lời đúng điều câu hỏi hỏi, đúng như đoạn nguồn sau nêu. Chỉ xét phần đoạn nguồn trả lời câu hỏi. '
             'Câu trả lời viết bằng ngôn ngữ nào cũng được. Thông tin khác trong câu trả lời không làm giảm điểm, '
             'trừ khi trái với đoạn nguồn. Đoạn nguồn: "{quote}"')
TIER1_STEPS = ('main', 'cm', 'multi', 'reason')
THOUGHT = re.compile(r'<\|channel>thought.*?<channel\|>', re.S)
CONTROL_TOKEN = re.compile(r'<\|[a-z_]+>|<[a-z_]+\|>')


def graded_case(case: dict[str, Any]) -> dict[str, Any]:
    """`case` with one criterion built from its gold quote, for a set B question of Tier 2 (no rubric of its own).

    benchmark.criterion_parts grades the parts of a criterion split at ';' apart, so a semicolon in the quote becomes a
    comma and the criterion stays one part.
    """
    if not bm.expects_answer(case) or not case.get('evidence') or case.get('must_include'):
        return case
    quote = ' '.join(e['quote'] for e in case['evidence']).replace(';', ',')
    return {**case, 'must_include': [{'id': 'NGUON', 'criterion': CRITERION.format(quote=quote)}]}


def control_sample(cases: Sequence[dict[str, Any]], size: int = CONTROL_QUESTIONS) -> list[dict[str, Any]]:
    """A fixed sample of set B questions for the controls, in suite order; the order is a hash of the ID."""
    chosen = sorted((c for c in cases if bm.expects_answer(c)),
                    key=lambda c: hashlib.sha256(c['id'].encode('utf-8')).hexdigest())[:size]
    keep = {c['id'] for c in chosen}
    return [c for c in cases if c['id'] in keep]


def final_text(text: str | None) -> str:
    """The reply of a judge without a thought block or chat control tokens, cut to its JSON object."""
    text = CONTROL_TOKEN.sub('', THOUGHT.sub('', text or '')).strip()
    if text.startswith('thought\n'):
        # A server that drops special tokens leaves the word of Gemma's empty thought block.
        text = text[len('thought'):].strip()
    start, end = text.find('{'), text.rfind('}')
    if not text.startswith(('{', '```')) and 0 <= start < end:
        text = text[start:end + 1]
    return text.strip()


def spec_identity(name: str) -> dict[str, Any]:
    """What decides a judge's grades, known before its model is loaded."""
    spec = JUDGES[name]
    return {'repo': spec['repo'], 'revision': spec['revision'], 'precision': spec['precision'],
            'request': spec['request'], 'max_tokens': spec['max_tokens'], 'temperature': 0.0}


class ChatModel:
    """Client of a judge's vLLM server through the chat endpoint, with the generate() benchmark.Judge calls.

    The server applies the model's own chat template; decoding is greedy, so a grade does not depend on a seed.
    """

    def __init__(
        self,
        base_url: str,
        name: str,
        identity: dict[str, Any],
        load_report: dict[str, Any] | None = None,
        server: Any = None,
        post: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        timeout: int = 600,
    ) -> None:
        self.base_url, self.spec, self.server = base_url.rstrip('/'), JUDGES[name], server
        self.identity, self.load_report, self.timeout = identity, load_report or {}, timeout
        self.post = post or self._post

    def generate(
        self,
        messages: list[dict[str, Any]],
        reasoning: str = 'off',
        max_new_tokens: int | None = None,
    ) -> dict[str, Any]:
        payload = {'model': serving.SERVED_NAME, 'messages': messages, 'temperature': 0.0, 'seed': 0,
                   'max_tokens': max(max_new_tokens or 0, self.spec['max_tokens']), **self.spec['request']}
        start = time.perf_counter()
        body = self.post(payload)
        choice, usage = body['choices'][0], body.get('usage') or {}
        finished = choice.get('finish_reason') == 'stop'
        return {'raw_answer': final_text((choice.get('message') or {}).get('content')), 'reasoning_text': '',
                'reasoning': reasoning, 'input_tokens': usage.get('prompt_tokens'),
                'output_tokens': usage.get('completion_tokens'),
                'stop_reason': 'eos' if finished else 'output_token_limit', 'complete': finished,
                'seconds': time.perf_counter() - start}

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(self.base_url + '/v1/chat/completions', json.dumps(payload).encode('utf-8'),
                                         {'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as reply:
                return json.loads(reply.read())
        except urllib.error.HTTPError as error:
            raise RuntimeError(f'Judge server returned {error.code}: {error.read()[:300].decode("utf-8", "replace")}')

    def close(self) -> None:
        if self.server is not None:
            self.server.stop()


def launch(name: str, path: str | Path, log_folder: str | Path) -> ChatModel:
    """Start the vLLM server of judge `name` on its downloaded weights; the vLLM environment is installed first."""
    from colab.runtime.runtime import GIB, require_colab
    require_colab()
    import torch
    free, total = torch.cuda.mem_get_info(0)
    if total < 75 * GIB or free < 70 * GIB:
        raise RuntimeError(f'A judge needs an 80 GB GPU with 70 GiB free; {free / GIB:.0f} of {total / GIB:.0f} GiB is free')
    serving.install_environment()
    cuda = serving.check_driver()
    spec = JUDGES[name]
    options = {'speculative': None, 'memory_fraction': JUDGE_MEMORY, 'max_model_len': JUDGE_MODEL_LEN,
               'max_sequences': JUDGE_SEQUENCES, **spec['server']}
    started = time.perf_counter()
    server = serving.VllmServer(path, Path(log_folder) / f'judge_{name}_server.log')
    attempt = server.start((('text_only', {**options, 'text_only': True}), ('plain', {**options, 'text_only': False})))
    identity = {**spec_identity(name), 'engine': 'vllm', 'engine_version': serving.installed_version()}
    report = {'load_seconds': round(time.perf_counter() - started, 1), 'server_attempt': attempt, **cuda}
    return ChatModel(server.base_url, name, identity, report, server)


class NoNLI:
    """Stands in for the NLI rubric of benchmark.score_record: an independent grading reads its judge only."""

    def rubric(self, sentences: Sequence[str], criteria: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        return []


def stored_answer(folder: str | Path, key: str) -> dict[str, Any] | None:
    """One answer a benchmark run stored, checked against its own checksum."""
    path = Path(folder) / f'{key}.json'
    if not path.is_file():
        return None
    envelope = read_json(path)
    if envelope['result_sha256'] != fingerprint(envelope['result']):
        raise ValueError(f'Checkpoint corrupted: {path}')
    return envelope['result']


def grading_identity(
    judge: dict[str, Any],
    answers: Sequence[str | Path],
    cases: Sequence[dict[str, Any]],
    kind: str,
) -> dict[str, Any]:
    """Identity of a grading store: the judge, the prompt and criteria, and the answers and questions it grades."""
    return {'kind': kind, 'judge': judge, 'prompt': benchmark.JUDGE_VERSION, 'criteria': CRITERION_VERSION,
            'answers': {Path(folder).name: fingerprint(read_json(Path(folder) / 'run.json')) for folder in answers},
            'gold': fingerprint(cases)}


def grade(
    groups: dict[str, tuple[Sequence[dict[str, Any]], str | Path]],
    model: Any,
    folders: tuple[str | Path, str | Path],
    identity: dict[str, Any],
    variants: Sequence[str] = METHODS,
    workers: int = 1,
    deadline: float | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Rows of every stored answer graded by one judge, by group and variant.

    `groups` maps a name to (cases, answers folder). With `model` None no model is asked: grades already stored are
    read and the rest are counted in 'missing', so a caller loads the judge only when something is left to grade.
    """
    store = Checkpoints(folders[0], folders[1], identity)
    judge = benchmark.Judge(model, store, read_only=model is None)
    work = []
    for group, (cases, folder) in groups.items():
        for case in cases:
            for variant in variants:
                answer = stored_answer(folder, f"{variant}_{case['id']}")
                if answer is None:
                    raise ValueError(f"{variant}_{case['id']} is missing from {Path(folder).name}")
                work.append((group, variant, case, answer))
    finished = [0]

    def done(_: Any) -> None:
        finished[0] += 1
        if progress:
            progress(finished[0] / len(work), 'chấm')

    rows = run_parallel(work, lambda item: benchmark.score_result(item[2], item[3], NoNLI(), judge), workers,
                        deadline, done)
    found = {}
    for (group, variant, _, _), row in zip(work, rows):
        found.setdefault(group, {}).setdefault(variant, []).append(row)
    return {'rows': found, 'missing': judge.missing, 'calls': len(judge.calls)}


def controls(
    cases: Sequence[dict[str, Any]],
    model: Any,
    store: Any,
    workers: int = 1,
) -> dict[str, Any]:
    """benchmark.judge_validity on a fixed sample of set B questions, kept in the judge's Tier 2 store."""
    judge = benchmark.Judge(model, store, read_only=model is None)
    validity = benchmark.judge_validity(control_sample(cases), judge, workers=workers)
    return {**validity, 'missing': judge.missing, 'admitted': admitted(validity) if not judge.missing else None}


def admitted(validity: dict[str, Any]) -> bool:
    """Whether a judge's grades count in the panel: its controls stay within the bounds set before grading."""
    asked = validity['questions'] + validity['failures']
    return (validity['ceiling'] is not None and validity['ceiling'] >= MIN_CEILING
            and validity['control_credit'] is not None and validity['control_credit'] <= MAX_CONTROL_CREDIT
            and (validity['failures'] / asked if asked else 1.0) <= MAX_FAILURE_SHARE)


def summarize(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Scores of one judge's rows by variant, with the paired comparisons of PAIRS."""
    found = {v: rows[v] for v in METHODS if v in rows}
    return {'variants': {v: {'questions': len(r), 'scored': sum(x['score'] is not None for x in r),
                             'score': bm.mean(x['score'] for x in r),
                             'score_ci': bm.bootstrap_ci([x['score'] for x in r if x['score'] is not None]),
                             'answer_rate': bm.mean(float(x['outcome'] == 'correct_answer') for x in r),
                             'contradicted': bm.mean(x['rubric_contradiction'] for x in r),
                             'judge_failures': sum(x.get('scorer') == 'nli_fallback' for x in r)}
                         for v, r in found.items()},
            'comparisons': comparisons(found)}


def comparisons(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Paired comparisons of PAIRS, with the comparison inside each kind of question."""
    return {f'{a}_vs_{b}': {**{k: v for k, v in bm.paired_comparison(rows[a], rows[b]).items() if not k.endswith('_ids')},
                            'by_ability': bm.group_comparisons(rows[a], rows[b])}
            for a, b in PAIRS if a in rows and b in rows}


def panel(rows_by_judge: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, list[dict[str, Any]]]:
    """Rows whose score is the mean of the judges' scores on each question; a judge that failed on it is left out."""
    found = {}
    for variant in METHODS:
        tables = [{r['id']: r for r in rows.get(variant, [])} for rows in rows_by_judge.values()]
        if not tables or not all(tables):
            continue
        rows = []
        for key in tables[0]:
            scores = [t[key]['score'] for t in tables if key in t and t[key]['score'] is not None]
            first = tables[0][key]
            rows.append({'id': key, 'score': bm.mean(scores), 'judges': len(scores), 'set': first.get('set'),
                         'expects_answer': first['expects_answer'], 'tags': first.get('tags', []),
                         'outcome': first['outcome'], 'rubric_contradiction': first.get('rubric_contradiction'),
                         'scorer': 'panel'})
        found[variant] = rows
    return found


def agreement(
    first: dict[str, list[dict[str, Any]]],
    second: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """How two judges grade the same answers: mean scores, mean absolute difference, and agreement on full credit.

    Only answers with a criterion that both graded count, so refusals, which the judge never sees, do not inflate it.
    """
    pairs = []
    for variant in METHODS:
        other = {r['id']: r for r in second.get(variant, [])}
        for row in first.get(variant, []):
            match = other.get(row['id'])
            if (match is not None and row['criteria'] and row['expects_answer'] and row['score'] is not None
                    and match['score'] is not None):
                pairs.append((row['score'], match['score']))
    full = lambda value: value >= 1 - 1e-9
    return {'answers': len(pairs), 'first_mean': bm.mean(a for a, _ in pairs), 'second_mean': bm.mean(b for _, b in pairs),
            'mean_abs_difference': bm.mean(abs(a - b) for a, b in pairs),
            **{k: v for k, v in bm.agreement([(full(a), full(b)) for a, b in pairs]).items() if k != 'pairs'}}


def tier2_groups(
    cases: Sequence[dict[str, Any]],
    answers_folder: str | Path,
) -> dict[str, tuple[list[dict[str, Any]], str | Path]]:
    return {'tier2': ([graded_case(c) for c in cases if bm.expects_answer(c)], answers_folder)}


def run_names(run_id: str, name: str) -> dict[str, str]:
    """Result folders of one judge under a run: Tier 2 grades with the controls, and Tier 1 grades."""
    return {'tier2': f'{run_id}_t2_grades_{name}', 'tier1': f'{run_id}_t1_grades_{name}'}


def report_name(run_id: str) -> str:
    return f'{run_id}_t2_judges'


def save_rows(
    folders: Sequence[str | Path],
    rows: Any,
    summary: dict[str, Any],
) -> None:
    for folder in folders:
        atomic_json(Path(folder) / 'grade_rows.json', rows)
        atomic_json(Path(folder) / 'grades.json', summary)


def grade_with_generator(
    session: Any,
    cases: Sequence[dict[str, Any]],
    answers_folder: str | Path,
    run_id: str,
    local: str | Path,
    durable: str | Path,
    deadline: float | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Tier 2 graded by the generator of `session` (Qwen), in the session that answered; returns its summary."""
    groups = tier2_groups(cases, answers_folder)
    judge = {k: session.generator.identity.get(k) for k in ('repo', 'revision', 'precision', 'engine')}
    name = run_names(run_id, 'qwen')['tier2']
    folders = (Path(local) / name, Path(durable) / name)
    identity = grading_identity(judge, [answers_folder], groups['tier2'][0], 'tier2_grades')
    graded = grade(groups, session.generator, folders, identity, workers=session.workers, deadline=deadline,
                   progress=progress)
    summary = {'judge': judge, **summarize(graded['rows']['tier2'])}
    save_rows(folders, graded['rows']['tier2'], summary)
    return summary


def run_judge(
    name: str,
    tier2: tuple[Sequence[dict[str, Any]], str | Path],
    tier1: dict[str, tuple[Sequence[dict[str, Any]], str | Path]],
    local: str | Path,
    durable: str | Path,
    run_id: str,
    load: Callable[[], Any],
    workers: int = JUDGE_WORKERS,
    deadline: float | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Controls, Tier 2 and Tier 1 grades of independent judge `name`.

    `tier2` is (cases, answers folder) of Tier 2; `tier1` maps a step to (cases, answers folder) of the main run.
    `load()` downloads and starts the judge; it is called only when a grade is missing. Returns the judge's result.
    """
    names = run_names(run_id, name)
    folders = {part: (Path(local) / names[part], Path(durable) / names[part]) for part in names}
    groups2 = tier2_groups(*tier2)
    identities = {'tier2': grading_identity(spec_identity(name), [tier2[1]], groups2['tier2'][0], 'tier2_grades'),
                  'tier1': grading_identity(spec_identity(name), [f for _, f in tier1.values()],
                                            [c for cases, _ in tier1.values() for c in cases], 'tier1_grades')}

    def passes(model: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        store = Checkpoints(*folders['tier2'], identities['tier2'])
        checked = controls(groups2['tier2'][0], model, store, workers)
        graded2 = grade(groups2, model, folders['tier2'], identities['tier2'], workers=workers, deadline=deadline,
                        progress=progress)
        graded1 = grade(tier1, model, folders['tier1'], identities['tier1'], workers=workers, deadline=deadline,
                        progress=progress)
        return checked, graded2, graded1

    checked, graded2, graded1 = passes(None)
    load_report = None
    if checked['missing'] or graded2['missing'] or graded1['missing']:
        model = load()
        try:
            checked, graded2, graded1 = passes(model)
        finally:
            model.close()
        load_report = model.load_report
    summary = {'judge': spec_identity(name), 'label': JUDGES[name]['label'], 'controls': checked,
               **summarize(graded2['rows']['tier2']), 'load': load_report}
    save_rows(folders['tier2'], graded2['rows']['tier2'], summary)
    save_rows(folders['tier1'], graded1['rows'], {'judge': spec_identity(name)})
    return {'summary': summary, 'tier2': graded2['rows']['tier2'], 'tier1': graded1['rows']}


def build_report(
    results: str | Path,
    run_id: str,
    tier1_rows: dict[str, dict[str, list[dict[str, Any]]]],
) -> dict[str, Any]:
    """The report of every judge of a run from their stored grades: controls, scores, panel and agreement.

    `tier1_rows` maps a Tier 1 step to the Qwen judge's rows of the main run (benchmark_rows.json).
    """
    results = Path(results)
    judged, tier2, tier1 = {}, {}, {}
    for name in JUDGES:
        names = run_names(run_id, name)
        if (results / names['tier2'] / 'grades.json').is_file():
            judged[name] = read_json(results / names['tier2'] / 'grades.json')
            tier2[name] = read_json(results / names['tier2'] / 'grade_rows.json')
            tier1[name] = read_json(results / names['tier1'] / 'grade_rows.json')
    qwen_folder = results / run_names(run_id, 'qwen')['tier2']
    qwen = read_json(qwen_folder / 'grades.json') if (qwen_folder / 'grades.json').is_file() else None
    members = [name for name, summary in judged.items() if summary['controls'].get('admitted')]
    joined = panel({name: tier2[name] for name in members}) if members else {}
    agreements = []
    entry = lambda place, first, second, measured: {'place': place, 'first': first, 'second': second, **measured}
    if len(judged) == 2:
        first, second = list(judged)
        agreements.append(entry('tier2', first, second, agreement(tier2[first], tier2[second])))
    if qwen is not None and joined:
        agreements.append(entry('tier2', 'qwen', 'panel', agreement(read_json(qwen_folder / 'grade_rows.json'), joined)))
    for name in judged:
        for step, rows in tier1_rows.items():
            if step in tier1[name]:
                agreements.append(entry(step, 'qwen', name, agreement(rows, tier1[name][step])))
    return {'run_id': run_id, 'judges': judged, 'qwen': qwen, 'panel_members': members,
            'panel': summarize(joined) if joined else None, 'agreement': agreements, 'alpha': ALPHA,
            'bounds': {'min_ceiling': MIN_CEILING, 'max_control_credit': MAX_CONTROL_CREDIT,
                       'max_failure_share': MAX_FAILURE_SHARE, 'control_questions': CONTROL_QUESTIONS}}
