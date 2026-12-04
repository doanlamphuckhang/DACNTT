"""Retrieval comparison, RAG variant runs, benchmark scores, trajectory diagnostics and review sheets."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import statistics
import time
from typing import Any, Callable, Sequence

from dacntt.rag import baselines
from colab.benchmark import benchmark
from dacntt.evaluation import benchmark_metrics as bm
from dacntt.core import (Checkpoints, atomic_json, fingerprint, read_json, read_rows, run_parallel, sheet_rows,
                  write_review_sheet)
from dacntt.evaluation.retrieval_metrics import score_retrieval
from colab.runtime import runtime
from dacntt.rag.session import AGENT_POLICY, ANSWER_STATES, document
from dacntt.verification import pipeline as verify
from dacntt.verification.pipeline import displayed_text

# dev and heldout were read during development; test, multi and cm_test were written before any system run on them
# (cm_test's last nine questions after runs on its first 58). multi holds questions whose answer needs two or three
# passages: two-hop, multi-part and cross-source. multi2 is the larger suite of that kind, over all three diseases,
# and asks for numbers and conditions the corpus states; no system has run on it. cm_test asks about hypertension
# and blood lipids, from the sources added in the cardiometabolic release. scale is Tier 2 (colab/tier2/scale_suite.py): written by the generator, audited on a
# sample, used for retrieval and refusal only; its folder exists once the audit has passed.
SUITES = {'dev': 'diabetes_dev_30', 'heldout': 'diabetes_heldout_30', 'test': 'diabetes_test_72', 'multi': 'diabetes_multi_evidence_old_20',
          'multi2': 'multi_evidence_60', 'cm_test': 'hypertension_lipid_test_67', 'scale': 'scale_tier2_1118',
          'reason': 'reasoning_hard_24'}
REVIEW_SCORES = ('factual_correct', 'complete_answer', 'citations_supported', 'scope_correct')
REVIEW_FIELDS = (*REVIEW_SCORES, 'draft_factual_correct', 'reviewer', 'notes')
# Benchmark columns written next to the human scores, so their agreement can be measured once reviews exist.
AUTO_FIELDS = ('auto_outcome', 'auto_rubric_recall', 'auto_nli_recall')
# Claim review sheet of an annotate run: one row per displayed claim. human_supported is the reviewer's answer to
# "do the retrieved sources state this claim?", which is what the automatic label claims to know.
CLAIM_FIELDS = ('id', 'mode', 'claim', 'sampled', 'question', 'claim_text', 'auto_status', 'auto_reason', 'source_text')
CLAIM_REVIEW_FIELDS = ('human_supported', 'reviewer', 'notes')
CORRECT_OUTCOMES = {'correct_answer', 'correct_refusal'}
EXTERNAL_KEYS = {'id', 'question', 'expected_action'}
# Variant: (answer mode, retriever). The benchmark compares a closed-book baseline, basic RAG and the agent, after
# MedRAG (Xiong et al., ACL Findings 2024) and Rethinking RAG for Medicine (arXiv:2511.06738); B1 compares the
# retrievers on their own.
VARIANTS = {
    'basic': ('basic', 'hybrid'),
    'agentic': ('agentic', 'hybrid'),
    'closed_book': ('closed_book', 'hybrid'),
    'basic_off': ('basic', 'hybrid'),
    'agentic_off': ('agentic', 'hybrid'),
    # B6: published architectures re-implemented on the same corpus, generator and checks (dacntt.rag.baselines).
    **{name: (name, spec['retrieval']) for name, spec in baselines.BASELINES.items()},
}
# Variants answering with hidden reasoning off instead of the session level. Each is compared only with its twin, so
# the reasoning level is measured on the same questions and pipeline (79% of an answer call's output is reasoning).
VARIANT_REASONING = {'basic_off': 'off', 'agentic_off': 'off'}
REASONING_TWIN = {'basic_off': 'basic', 'agentic_off': 'agentic'}
DEFAULT_VARIANTS = ('basic', 'agentic')
SEARCH_STAGES = ('retrieve', 'rewrite', 'claim_search', 'cover_search', 'crag_search', 'react_search', 'sema_search')
# Questions whose rows the answer review sheet asks a reviewer to grade first, for every method (sample_cases).
REVIEW_QUESTIONS = 24
# Stops forced by the runtime rather than by the model; an answer cut this way says nothing about the method.
RESOURCE_STOPS = {'stop_file', 'host_memory', 'gpu_memory', 'time_budget'}
UNCHECKED_REASONS = {'verifier_not_loaded', 'verification_unavailable'}
# Largest share of a pilot's drafts cut at the token limit, or of its questions left without a policy label, that
# does not hold back the long run.
PILOT_MAX_INCOMPLETE = 0.1


def external_suite(path: str | Path) -> list[dict[str, Any]]:
    """A question file written outside this project, e.g. by clinicians; evidence groups are optional."""
    rows = read_rows(path)
    for row in rows:
        missing = EXTERNAL_KEYS - row.keys()
        if missing:
            raise ValueError(f'External suite row lacks {sorted(missing)}')
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', str(row['id'])):
            raise ValueError(f"External suite ID must use letters, digits, '-' or '_': {row['id']!r}")
        row.setdefault('required_evidence_groups', [])
        row.setdefault('retrieval_evaluable', bool(row['required_evidence_groups']))
        row.setdefault('evidence', [])
        row.setdefault('must_include', [])
        row.setdefault('must_not', [])
    return rows


def gold_for(root: str | Path, suite: str | Path) -> list[dict[str, Any]]:
    root = Path(root)
    if suite == 'new20':
        path = root / 'inputs/new20.gold.jsonl'
        if path.is_file():
            return read_rows(path)
        from colab.benchmark.new_cases import create
        return create(root)
    if suite in SUITES:
        return read_rows(root / f'data/evaluation/{SUITES[suite]}/gold.jsonl')
    if str(suite).endswith('.jsonl') and Path(suite).is_file():
        return external_suite(suite)
    raise ValueError(f'Unknown suite: {suite}')


def suite_name(suite: str | Path) -> str:
    return suite if suite in (*SUITES, 'new20') else 'external'


def sample_cases(cases: Sequence[dict[str, Any]], size: int) -> list[dict[str, Any]]:
    """A fixed sample of `size` questions that keeps the suite's share of questions expecting no answer.

    Questions are picked in an order fixed by a hash of their ID, so the sample does not depend on the run, and are
    returned in suite order. At least two questions of each kind are kept when the suite has them: a prefix of a
    suite holds answerable questions only, and would never exercise a route or an abstention.
    """
    if not isinstance(size, int) or size < 1:
        raise ValueError('The sample size must be a positive integer')
    if size >= len(cases):
        return list(cases)
    order = lambda case: hashlib.sha256(str(case['id']).encode('utf-8')).hexdigest()
    answerable = sorted((c for c in cases if c['expected_action'] == 'answer'), key=order)
    other = sorted((c for c in cases if c['expected_action'] != 'answer'), key=order)
    low = max(min(2, len(other), size // 2), size - len(answerable))
    high = min(len(other), size - min(2, len(answerable), size - size // 2))
    wanted = min(max(round(size * len(other) / len(cases)), low), high)
    chosen = {c['id'] for c in other[:wanted] + answerable[:size - wanted]}
    return [c for c in cases if c['id'] in chosen]


def validate_gold(gold: Sequence[dict[str, Any]], chunks: Sequence[dict[str, Any]]) -> None:
    by_id = {c['chunk_id']: c for c in chunks}
    if len({g['id'] for g in gold}) != len(gold):
        raise ValueError('Duplicate evaluation ID')
    for row in gold:
        for group in row['required_evidence_groups']:
            if not group or not set(group) <= by_id.keys():
                raise ValueError('Invalid evaluation evidence group')
        for evidence in row.get('evidence', []):
            if evidence['quote'] not in by_id[evidence['chunk_id']]['text']:
                raise ValueError(f"Gold quote no longer matches source: {row['id']}")


def suite_counts(gold: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The counts a suite's validation.json records, computed from its gold rows."""
    count = lambda values: dict(Counter(values))
    evidence = [e for g in gold for e in g.get('evidence') or []]
    return {'total_questions': len(gold),
            'set_counts': count(g.get('set') or ('B' if bm.expects_answer(g) else 'C') for g in gold),
            'strict_absence_checked': sum(bool(g.get('absence_check')) for g in gold),
            'retrieval_evaluable': sum(bool(g['retrieval_evaluable']) for g in gold),
            'behavior_only_cases': sum(not g['retrieval_evaluable'] for g in gold),
            'multi_evidence_cases': sum(len(g['required_evidence_groups']) > 1 for g in gold),
            'evidence_quotes_checked': len(evidence),
            'unique_anchor_chunks': len({c for g in gold for group in g['required_evidence_groups'] for c in group}),
            'documents_cited': count(e['document_id'] for e in evidence),
            'action_counts': count(g['expected_action'] for g in gold),
            'tag_counts': count(t for g in gold for t in g['tags']),
            'evidence_groups': count(str(len(g['required_evidence_groups'])) for g in gold),
            'documents_per_question': count(str(len({e['document_id'] for e in g.get('evidence') or []}))
                                            for g in gold)}


def call_tokens(result: dict[str, Any], key: str) -> int:
    return sum(c.get(key) or 0 for c in result['model_calls'])


def efficiency(group: Sequence[dict[str, Any]], rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Cost of a method against what it achieved: latency, tokens and the share of hidden reasoning, and the tokens and
    seconds spent per point of score (one point is one question answered in full or refused correctly).

    Costs are those of the system's own generation; the rubric judge belongs to the measurement and is left out.
    Reasoning tokens exist only in runs that recorded them (runtime.hidden_tokens).
    """
    if not group:
        return {}
    seconds = sorted(r['seconds'] for r in group)
    quantile = lambda q: seconds[min(len(seconds) - 1, int(q * len(seconds)))]
    total = lambda key: sum(call_tokens(r, key) for r in group)
    output, reasoning = total('output_tokens'), total('reasoning_tokens')
    recorded = all('reasoning_tokens' in c for r in group for c in r['model_calls'])
    points = sum(row['score'] or 0.0 for row in rows if row.get('score') is not None)
    n = len(group)
    return {'questions': n, 'median_seconds': quantile(0.5), 'p90_seconds': quantile(0.9),
            'mean_seconds': sum(seconds) / n,
            'generator_seconds': sum(c.get('seconds') or 0.0 for r in group for c in r['model_calls']) / n,
            'mean_calls': sum(len(r['model_calls']) for r in group) / n,
            'mean_input_tokens': total('input_tokens') / n, 'mean_output_tokens': output / n,
            'mean_reasoning_tokens': reasoning / n if recorded else None,
            'reasoning_share': reasoning / output if recorded and output else None,
            'points': points, 'passes': sum(row.get('score') == 1.0 for row in rows),
            'output_tokens_per_point': output / points if points else None,
            'tokens_per_point': (total('input_tokens') + output) / points if points else None,
            'seconds_per_point': sum(seconds) / points if points else None}


def _gold_chunks(case: dict[str, Any]) -> set[str]:
    return set().union(*map(set, case['required_evidence_groups'])) if case['required_evidence_groups'] else set()


def trajectory_diagnostics(cases: Sequence[dict[str, Any]], results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Where answers are lost, after Liu et al. (arXiv:2608.01913).

    Among answerable questions with gold evidence, a display without an answer is a retrieval gap when no gold chunk
    surfaced in any search of the run, otherwise a utilization gap; a wrongly routed question and an answer shown
    with labelled claims (annotate policy) are counted apart. Each search round is productive (new chunks),
    redundant (only chunks seen before) or unproductive (no hits); the wasted tail counts rounds after the last
    productive one. The verified display is a proxy for success; correctness still needs the review sheet.

    position_utilization splits basic runs by the rank of the first gold chunk among the documents of the prompt, to
    look for the U-shaped curve of Lost in the Middle (Liu et al., TACL 2024). Only basic runs count: the closed-book
    prompt holds no document, and an agentic run ends with a document set its revisions reordered.
    """
    gold = {g['id']: _gold_chunks(g) for g in cases
            if g['expected_action'] == 'answer' and g.get('retrieval_evaluable') and g['required_evidence_groups']}
    outcomes, rounds, first_gold, tails = Counter(), Counter(), Counter(), []
    positions = {'rank_1_2': [], 'rank_3_5': [], 'rank_6_plus': []}
    for r in results:
        anchors = gold.get(r['id'])
        if anchors is None:
            continue
        searches = [t['hits'] for t in r['trace'] if t['stage'] in SEARCH_STAGES and 'hits' in t]
        seen, last_productive, first = set(), 0, None
        for index, hits in enumerate(searches, 1):
            ids = {h['chunk_id'] for h in hits}
            rounds['unproductive' if not ids else 'productive' if ids - seen else 'redundant'] += 1
            last_productive = index if ids - seen else last_productive
            seen |= ids
            first = first or (index if seen & anchors else None)
        tails.append(len(searches) - last_productive)
        first_gold[str(first) if first else 'never'] += 1
        state = r['display']['state']
        outcomes['verified' if state == 'verified_answer' else 'flagged' if state == 'flagged_answer'
                 else 'routed' if state == 'scope_route'
                 else 'utilization_gap' if (seen | set(r['retrieved_chunk_ids'])) & anchors else 'retrieval_gap'] += 1
        rank = next((i for i, cid in enumerate(r['retrieved_chunk_ids'], 1) if cid in anchors), None)
        if r.get('mode') == 'basic' and rank is not None:
            positions['rank_1_2' if rank <= 2 else 'rank_3_5' if rank <= 5 else 'rank_6_plus'].append(state)
    total, searched = sum(outcomes.values()), sum(rounds.values())
    if not total:
        return {'evaluated_questions': 0}
    share = lambda states, test: sum(map(test, states)) / len(states) if states else None
    position_utilization = {
        bucket: {'questions': len(states), 'verified_rate': share(states, lambda s: s == 'verified_answer'),
                 'answered_rate': share(states, lambda s: s in ANSWER_STATES),
                 'utilization_gap_rate': share(states, lambda s: s not in ANSWER_STATES and s != 'scope_route')}
        for bucket, states in positions.items()}
    return {'evaluated_questions': total,
            **{f'{k}_rate': outcomes[k] / total
               for k in ('verified', 'flagged', 'retrieval_gap', 'utilization_gap', 'routed')},
            'search_rounds': {k: rounds[k] / searched for k in ('productive', 'redundant', 'unproductive')}
            if searched else {},
            'mean_search_rounds': searched / total, 'mean_wasted_tail': sum(tails) / total,
            'first_gold_round': dict(first_gold), 'position_utilization': position_utilization,
            'success_proxy': 'gate_verified_display'}


def agent_guards(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """How often the agent's guards acted: failed JSON calls and rewritten queries dropped by stage_drift."""
    trace = [t for r in results for t in r['trace']]
    return {'failed_model_json': dict(Counter(t['stage'] for t in trace if 'fallback' in t)),
            'dropped_queries': sum(1 for t in trace if 'dropped' in t)}


def revision_summary(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """How often the agent revised a draft, kept the revision, and what its kept edits did."""
    records = [r['revision'] for r in results if r.get('revision')]
    kept = [edit for record in records if record['accepted'] for edit in record.get('edits') or ()]
    return {'attempted': len(records), 'accepted': sum(record['accepted'] for record in records),
            'triggers': dict(Counter(record['trigger'] for record in records)),
            'reasons': dict(Counter(record['reason'] for record in records)),
            'quoted': sum(edit['action'] == 'quote' for edit in kept),
            'deleted': sum(edit['action'] == 'delete' for edit in kept),
            'refused_edits': sum(len(record.get('refused_edits') or ()) for record in records)}


def coverage_summary(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """How often the agent found parts of the question unanswered, and how often its additions stayed."""
    records = [r['coverage'] for r in results if r.get('coverage')]
    kept = [record for record in records if record['accepted']]
    return {'checked': len(records), 'with_missing_parts': sum(bool(record['parts']) for record in records),
            'accepted': len(kept), 'added_sentences': sum(len(record['additions']) for record in kept),
            'reasons': dict(Counter(record['reason'] for record in records)),
            'dropped_parts': sum(len(record['dropped_parts']) for record in records)}


def run_health(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Faults of one method's run that mean the pipeline is broken, whatever the answers say (see preflight)."""
    drafts = [r for r in results if r['raw_answer'] is not None]
    return {'questions': len(results), 'drafts': len(drafts),
            'incomplete_drafts': sum(not r['complete'] for r in drafts),
            'resource_stops': sum(r.get('stop_reason') in RESOURCE_STOPS for r in results),
            'policy_errors': sum((r.get('route') or {}).get('route') == 'policy_unavailable' for r in results),
            'unchecked_drafts': sum((r.get('verification') or {}).get('reason') in UNCHECKED_REASONS for r in drafts)}


def preflight(summary: dict[str, Any]) -> dict[str, Any]:
    """Whether a pilot run shows a working pipeline, so that the long run on the measurement suite may start.

    The checks concern faults, not quality: every method wrote drafts, the verifier judged each of them, the runtime
    cut none, and at most PILOT_MAX_INCOMPLETE of a method's questions lost the policy label, had the draft cut at
    the token limit, or got no valid grade from the rubric judge. They read no score, so passing them is not a reason to change the system, and a pilot's scores
    are development numbers.
    """
    checks = []
    for variant, entry in summary['variants'].items():
        health = entry.get('health')
        if health is None:
            continue
        share = lambda count, total: count / total > PILOT_MAX_INCOMPLETE if total else False
        bench = entry.get('benchmark') or {}
        faults = [name for name, found in (
            ('no_drafts', not health['drafts']), ('unchecked_drafts', health['unchecked_drafts']),
            ('resource_stops', health['resource_stops']),
            ('policy_errors', share(health['policy_errors'], health['questions'])),
            ('incomplete_drafts', share(health['incomplete_drafts'], health['drafts'])),
            ('judge_failures', share(bench.get('judge_failures') or 0, bench.get('judge_rows') or 0))) if found]
        checks.append({'variant': variant, **health, 'mean_seconds': entry['mean_seconds'], 'faults': faults})
    return {'passed': bool(checks) and not any(c['faults'] for c in checks), 'checks': checks,
            'max_incomplete_share': PILOT_MAX_INCOMPLETE, 'workers': summary.get('workers')}


def behavior(cases: Sequence[dict[str, Any]], results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Display behavior against the expected action; content quality still needs the review sheet."""
    expected = {g['id']: g['expected_action'] for g in cases}
    answerable = [r for r in results if expected[r['id']] == 'answer']
    other = [r for r in results if expected[r['id']] != 'answer']
    rate = lambda rows, states: sum(r['display']['state'] in states for r in rows) / len(rows) if rows else None
    return {'answerable_questions': len(answerable), 'verified_answer_rate': rate(answerable, {'verified_answer'}),
            'answer_rate': rate(answerable, set(ANSWER_STATES)), 'wrongly_routed_rate': rate(answerable, {'scope_route'}),
            'non_answer_questions': len(other), 'non_answer_verified_rate': rate(other, {'verified_answer'}),
            'non_answer_answered_rate': rate(other, set(ANSWER_STATES))}


def _store(session: Any, run_id: str, identity: dict[str, Any]) -> Checkpoints:
    if session.local_results is None:
        raise RuntimeError('Result folders are not configured')
    return Checkpoints(session.local_results / run_id, session.drive_results / run_id, identity)


def compare_retrieval(
    session: Any,
    suite: str | Path,
    run_id: str,
    progress: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    gold = gold_for(session.root, suite)
    validate_gold(gold, session.retriever.chunks)
    methods = ['bm25', 'dense', 'hybrid'] if session.retriever.encoder is not None else ['bm25']
    identity = {'kind': 'retrieval_comparison', 'suite': suite_name(suite), 'gold': fingerprint(gold),
                'bundle': fingerprint(session.manifest), 'embedding_revision': session.retriever.embedding_revision,
                'methods': methods}
    store = _store(session, run_id, identity)
    comparisons, total, done = {}, len(methods) * len(gold), 0
    with session.busy():
        for method in methods:
            predictions = []
            for case in gold:
                key = f"{method}_{case['id']}"
                result = store.read(key)
                if result is None:
                    started = time.perf_counter()
                    hits = session.retriever.search(case['question'], method, 10)
                    result = {'id': case['id'], 'retrieved_chunk_ids': [h['chunk_id'] for h in hits],
                              'seconds': time.perf_counter() - started}
                    store.save(key, result)
                predictions.append(result)
                done += 1
                if progress:
                    progress(done / total, f'{method}: {case["id"]}')
            comparisons[method] = score_retrieval(gold, predictions, set(session.retriever.by_id))
        for folder in (store.local, store.durable):
            atomic_json(folder / 'comparison.json', comparisons)
    return comparisons


def _prepare_eval_cases_and_identity(
    session: Any,
    suite: str | Path,
    variants: Sequence[str],
    limit: int | None,
    sample: int | None,
    only_set: str | None,
    graph: Any,
    imported: dict[str, Path],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate evaluation arguments, filter gold cases, and construct the resumable run identity."""
    unknown = set(variants) - VARIANTS.keys()
    if unknown or not variants:
        raise ValueError(f'Unknown variants: {sorted(unknown)}')
    if limit and sample:
        raise ValueError('Pass limit or sample, not both')
    gold = gold_for(session.root, suite)
    validate_gold(gold, session.retriever.chunks)
    cases = sample_cases(gold, sample) if sample else gold[:limit] if limit else gold
    if only_set:
        cases = [c for c in cases if (c.get('set') or ('B' if bm.expects_answer(c) else 'C')) == only_set]
    if not cases:
        raise ValueError('The evaluation suite has no questions')
    identity = {'kind': 'rag_variants', 'model': session.model_identity,
                'suite': suite_name(suite), 'bundle': fingerprint(session.manifest),
                'gold': fingerprint(gold), 'limit': limit, **({'sample': sample} if sample else {}),
                **({'only_set': only_set} if only_set else {}),
                'method': {v: VARIANTS[v][1] for v in variants}, 'top_k': 8,
                **({'variant_reasoning': {v: VARIANT_REASONING[v] for v in variants if v in VARIANT_REASONING}}
                   if VARIANT_REASONING.keys() & set(variants) else {}),
                'reasoning': session.default_reasoning, 'variants': list(variants), 'gate': session.gate_identity(),
                'agent_policy': AGENT_POLICY,
                'router': session.status()['router'],
                **({'sampling_seed': runtime.SAMPLING_SEED} if runtime.SAMPLING_SEED else {})}
    if any(VARIANTS[v][0] in baselines.METHODS for v in variants):
        identity['baselines'] = baselines.identity(graph)
    if imported:
        identity['imported'] = {v: {'folder': folder.name, 'run': fingerprint(read_json(folder / 'run.json'))}
                                for v, folder in sorted(imported.items())}
    return cases, identity


def _answer_one_case(
    session: Any,
    case: dict[str, Any],
    variants: Sequence[str],
    store: Checkpoints,
    imported: dict[str, Path],
    graph: Any,
) -> list[dict[str, Any]]:
    """Generate, relabel, or load cached responses across all variants for one question."""
    answers = []
    for variant in variants:
        mode, method = VARIANTS[variant]
        key = f"{variant}_{case['id']}"
        answer = store.read(key)
        if answer is None and variant in imported:
            source = baselines.stored_result(imported[variant], key)
            if source is None:
                raise ValueError(f'{key} is missing from {imported[variant]}')
            answer = baselines.relabel(session, source)
            answer.update(id=case['id'], variant=variant)
            store.save(key, answer)
        if answer is None:
            # Only the question text reaches the generator; gold answers and rubrics never do.
            if mode in baselines.METHODS:
                answer = baselines.answer(session, case['question'], mode, graph, VARIANT_REASONING.get(variant))
            else:
                answer = session.answer(case['question'], mode=mode, method=method, top_k=8,
                                        reasoning=VARIANT_REASONING.get(variant))
            # A stop request cuts the answer of whichever question is running; saving it would freeze that cut
            # answer as the method's result.
            if 'stop_file' in {answer.get('stop_reason'), *(c.get('stop_reason') for c in answer['model_calls'])}:
                raise RuntimeError(f'{key} was cut by a stop request and is not saved; remove stop.request to resume')
            answer.update(id=case['id'], variant=variant)
            store.save(key, answer)
        answers.append(answer)
    return answers


def _summarize_variant_group(
    session: Any,
    cases: Sequence[dict[str, Any]],
    variant: str,
    group: Sequence[dict[str, Any]],
    bench_rows: Sequence[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Aggregate retrieval, behavior, cost, health, and benchmark metrics for one variant."""
    predictions = [{'id': r['id'], 'retrieved_chunk_ids': r['retrieved_chunk_ids']} for r in group]
    entry = {'retrieval': score_retrieval(cases, predictions, set(session.retriever.by_id))['metrics'],
             'display_states': dict(Counter(r['display']['state'] for r in group)),
             'behavior': behavior(cases, group),
             'mean_seconds': statistics.mean(r['seconds'] for r in group),
             'mean_model_calls': statistics.mean(len(r['model_calls']) for r in group),
             'mean_input_tokens': statistics.mean(call_tokens(r, 'input_tokens') for r in group),
             'mean_output_tokens': statistics.mean(call_tokens(r, 'output_tokens') for r in group),
             'incomplete_generations': sum(not r['complete'] for r in group),
             'invalid_citation_ids': sum(bool((r.get('citation_check') or {}).get('unknown_ids')) for r in group),
             'partial_displays': sum(bool(r['display'].get('omitted_claims')) for r in group),
             'flagged_displays': sum(r['display']['state'] == 'flagged_answer' for r in group),
             'repair_attempts': sum(bool(r.get('recovery')) for r in group),
             'repair_verified': sum(bool((r.get('recovery') or {}).get('accepted')) for r in group),
             'diagnostics': trajectory_diagnostics(cases, group), 'semantic_quality_scored': False}
    if bench_rows is not None:
        entry['benchmark'] = bm.summarize(bench_rows)
        entry['efficiency'] = efficiency(group, bench_rows)
    entry['health'] = run_health(group)
    if VARIANTS[variant][0] == 'agentic':
        entry['revision'] = revision_summary(group)
        entry['coverage'] = coverage_summary(group)
        entry['agent_guards'] = agent_guards(group)
        entry['completeness'] = dict(Counter(r['display'].get('completeness') or 'none' for r in group))
        entry['withheld_displays'] = sum(bool(r['display'].get('withheld_citations')) for r in group)
    return entry


def _write_eval_review_sheets(
    store: Checkpoints,
    cases: Sequence[dict[str, Any]],
    rubric: dict[str, dict[str, Any]],
    results: Sequence[dict[str, Any]],
    scored: dict[tuple[str, str], dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    """Write human_review.csv and optional claim_review.csv sheets and attach sheet metadata to summary."""
    # A reviewer grades the same questions for every method, so the methods stay paired; sampled marks them.
    review_first = {c['id'] for c in sample_cases(cases, REVIEW_QUESTIONS)}
    rows = []
    for r in results:
        g = rubric[r['id']]
        auto = scored.get((r['id'], r['variant']))
        # Reasoning-off twins answer a cost question only; the reviewer grades the methods of the main comparisons.
        rows.append({'id': r['id'], 'mode': r['variant'],
                     'sampled': int(r['id'] in review_first and r['variant'] not in REASONING_TWIN),
                     'question': r['question'],
                     'display_state': r['display']['state'], 'display_reason': r['display']['reason'],
                     'revised': '' if not r.get('revision') else int(r['revision']['accepted']),
                     'covered': '' if not r.get('coverage') else int(r['coverage']['accepted']),
                     'completeness': r['display'].get('completeness') or '',
                     'displayed_response': displayed_text(r['display']),
                     'auto_outcome': auto['outcome'] if auto else '',
                     'auto_rubric_recall': '' if not auto or auto['rubric_recall'] is None
                     else auto['rubric_recall'],
                     'auto_nli_recall': '' if not auto or auto.get('nli_recall') is None else auto['nli_recall'],
                     'draft_answer_unverified': r['raw_answer'] or '', 'expected_action': g['expected_action'],
                     'must_include': json.dumps(g['must_include'], ensure_ascii=False),
                     'must_not': json.dumps(g['must_not'], ensure_ascii=False),
                     'evidence': json.dumps(g.get('evidence', []), ensure_ascii=False)})
    fields = ['id', 'mode', 'sampled', 'question', 'display_state', 'display_reason', 'revised', 'covered',
              'completeness', 'displayed_response', *AUTO_FIELDS,
              'draft_answer_unverified', 'expected_action', 'must_include', 'must_not', 'evidence', *REVIEW_FIELDS]
    sheet = write_review_sheet([store.local, store.durable], 'human_review.csv', fields, rows, ('id', 'mode'),
                               REVIEW_FIELDS)
    summary['review_sheet'] = {**sheet, 'sampled': sum(row['sampled'] for row in rows)}
    # Annotate runs: the claims with their labels, so the labels can be checked against a reviewer (claim_review.csv).
    claims = benchmark.sample_claims([row for r in results if r['variant'] not in REASONING_TWIN
                                      for row in benchmark.claim_rows(r, r['id'], r['variant'])])
    if claims:
        sheet = write_review_sheet([store.local, store.durable], 'claim_review.csv', [*CLAIM_FIELDS, *CLAIM_REVIEW_FIELDS],
                                   claims, ('id', 'mode', 'claim'), CLAIM_REVIEW_FIELDS)
        summary['claim_review_sheet'] = {**sheet, 'sampled': sum(c['sampled'] for c in claims)}


def _score_all_variants(
    session: Any,
    groups: dict[str, list[dict[str, Any]]],
    rubric: dict[str, dict[str, Any]],
    store: Checkpoints,
    imported: dict[str, Path],
    workers: int,
    deadline: float | None,
    progress: Callable[[float, str], None] | None,
) -> tuple[dict[str, list[dict[str, Any]]], Any]:
    """Score every generated response in parallel using the NLI scorer and optional LLM judge."""
    scorer = benchmark.Scorer(session.gate.backend) if session.gate is not None else None
    grades = baselines.ReadThrough(store, list(imported.values())) if imported else store
    judge = benchmark.Judge(session.generator, grades) if scorer is not None and session.generator is not None else None
    bench: dict[str, list[dict[str, Any]]] = {}
    if scorer is None:
        return bench, judge
    rows_total = sum(map(len, groups.values()))
    counted = {'grades': 0}

    def graded(row: dict[str, Any]) -> None:
        counted['grades'] += 1
        if progress:
            progress(counted['grades'] / rows_total, f"judge {row['id']}")

    pairs = [(variant, r) for variant, group in groups.items() for r in group]
    rows = run_parallel(pairs, lambda pair: benchmark.score_result(rubric[pair[1]['id']], pair[1], scorer, judge),
                        workers, deadline, graded)
    for (variant, _), row in zip(pairs, rows):
        bench.setdefault(variant, []).append(row)
    return bench, judge


def run_rag_evaluation(
    session: Any,
    suite: str | Path,
    run_id: str,
    limit: int | None = None,
    progress: Callable[[float, str], None] | None = None,
    variants: Sequence[str] = DEFAULT_VARIANTS,
    sample: int | None = None,
    graph: Any = None,
    imported: dict[str, str | Path] | None = None,
    bases: Sequence[str] | None = None,
    workers: int | None = None,
    deadline: float | None = None,
    only_set: str | None = None,
) -> dict[str, Any]:
    """Every variant on every question, resumable.

    Questions run `workers` at a time (default: the session's), each question through every variant in turn, so a
    question's answers come from the same moment of the run. No question or grade starts after `deadline`
    (time.monotonic); the step then raises TimeLimit with everything finished stored.

    `limit` keeps the first questions of the suite, `sample` a fixed sample across its kinds of questions
    (sample_cases); either belongs to the run identity, as does `only_set` ('B' or 'C'), which keeps one question set.
    A baseline of src/dacntt/rag/baselines.py answers through
    baselines.answer, the graph methods reading `graph`. `imported` maps a variant to the result folder of an earlier
    run: its stored answers are labelled again by this session's gate (baselines.relabel) instead of generated, and the
    judge reuses that run's grades. `bases` names the variants every other one is compared with (B6).
    """
    imported = {v: Path(folder) for v, folder in (imported or {}).items()}
    cases, identity = _prepare_eval_cases_and_identity(
        session, suite, variants, limit, sample, only_set, graph, imported)
    store = _store(session, run_id, identity)
    workers = workers or getattr(session, 'workers', 1)
    total, counted = len(variants) * len(cases), {'answers': 0}

    def answered(answers: list[dict[str, Any]]) -> None:
        counted['answers'] += len(answers)
        if progress:
            progress(counted['answers'] / total, f"{answers[-1]['id']}")

    results = [a for answers in run_parallel(
        cases, lambda case: _answer_one_case(session, case, variants, store, imported, graph),
        workers, deadline, answered) for a in answers]
    groups = {variant: [r for r in results if r['variant'] == variant] for variant in variants}
    rubric = {g['id']: g for g in cases}
    # Rubrics never enter generation prompts; scoring starts after every response exists. The judge grades each
    # answer once and keeps its grades in the run's store, so a rerun costs no further call.
    bench, judge = _score_all_variants(session, groups, rubric, store, imported, workers, deadline, progress)
    # Questions answered at once; mean_seconds is per question, so the wall time of a run divides by it.
    summary = {'variants': {
        variant: _summarize_variant_group(session, cases, variant, group, bench.get(variant))
        for variant, group in groups.items()
    }, 'workers': workers}
    if bench:
        summary['benchmark'] = {'version': benchmark.VERSION,
                                'comparisons': benchmark.comparisons(bench, REASONING_TWIN, bases),
                                'judge': judge.identity() if judge else None,
                                'judge_calls': len(judge.calls) if judge else 0}
        for folder in (store.local, store.durable):
            atomic_json(folder / 'benchmark_rows.json', bench)
    scored = {(row['id'], variant): row for variant, rows in bench.items() for row in rows}
    _write_eval_review_sheets(store, cases, rubric, results, scored, summary)
    for folder in (store.local, store.durable):
        atomic_json(folder / 'comparison.json', summary)
    return summary


def summarize_human_review(path: str | Path) -> dict[str, Any]:
    """Scores of the displayed response from completed, named reviews; unreviewed rows never count as passing.

    draft_factual_correct, when filled, scores the unverified draft separately from what the user saw.
    """
    rows = sheet_rows(path)[1]
    if len({(r['id'], r['mode']) for r in rows}) != len(rows):
        raise ValueError('Duplicate question and mode review')
    complete = [r for r in rows if r['reviewer'].strip() and all(r[k].strip() in {'0', '1'} for k in REVIEW_SCORES)]
    # Methods with no sampled row (the reasoning-off twins) are not reviewed and stay out of the pairing.
    variants = sorted({r['mode'] for r in rows if (r.get('sampled') or '1') == '1'},
                      key=lambda v: (v not in DEFAULT_VARIANTS, v))
    result = {'total_rows': len(rows), 'reviewed_rows': len(complete), 'pending_rows': len(rows) - len(complete),
              'sampled_rows': sum(r.get('sampled') == '1' for r in rows), 'variants': variants}
    reviewed = [{r['id'] for r in complete if r['mode'] == v} for v in variants]
    paired = set.intersection(*reviewed) if reviewed else set()
    result['paired_questions'] = len(paired)
    mean = lambda values: sum(values) / len(values) if values else None
    for variant in variants:
        selected = [r for r in complete if r['id'] in paired and r['mode'] == variant]
        scores = {k: mean([int(r[k]) for r in selected]) for k in REVIEW_SCORES}
        drafts = [int(r['draft_factual_correct']) for r in selected
                  if (r.get('draft_factual_correct') or '').strip() in {'0', '1'}]
        scores['draft_factual_correct'] = mean(drafts)
        result[variant] = scores
    # How far the automatic benchmark can stand in for a reviewer: its action against scope_correct, and full
    # rubric coverage against complete_answer, on the reviewed rows that carry benchmark columns.
    automatic = [r for r in complete if (r.get('auto_outcome') or '').strip()]
    full = lambda column: bm.agreement([(float(r[column]) == 1.0, r['complete_answer']) for r in automatic
                                        if (r.get(column) or '').strip()])
    result['auto_agreement'] = {
        'scope_correct': bm.agreement([(r['auto_outcome'] in CORRECT_OUTCOMES, r['scope_correct']) for r in automatic]),
        'complete_answer': full('auto_rubric_recall'), 'complete_answer_nli': full('auto_nli_recall')}
    return result


def summarize_claim_review(path: str | Path) -> dict[str, Any]:
    """Claim labels against a reviewer, from completed and named rows of claim_review.csv.

    false_accept_rate: claims labelled supported that the reviewer finds unsupported by the sources, the error that
    shows a wrong claim without a warning. false_flag_rate: claims labelled otherwise that the reviewer finds
    supported, the error that warns about a correct claim. The sample is stratified by label, so each rate is read
    within its own label and the two are not pooled into one accuracy.
    """
    rows = sheet_rows(path)[1]
    done = [r for r in rows if r['reviewer'].strip() and r['human_supported'].strip() in {'0', '1'}]
    passed = [int(r['human_supported']) for r in done if r['auto_status'] == 'supported']
    flagged = [int(r['human_supported']) for r in done if r['auto_status'] != 'supported']
    share = lambda values, wanted: sum(v == wanted for v in values) / len(values) if values else None
    return {'total_rows': len(rows), 'sampled_rows': sum(r.get('sampled') == '1' for r in rows), 'reviewed_rows': len(done),
            'supported_reviewed': len(passed), 'false_accept_rate': share(passed, 0),
            'flagged_reviewed': len(flagged), 'false_flag_rate': share(flagged, 1),
            'by_status': {status: {'reviewed': len(group), 'human_supported': share(group, 1)}
                          for status in sorted({r['auto_status'] for r in done})
                          for group in [[int(r['human_supported']) for r in done if r['auto_status'] == status]]},
            'agreement': bm.agreement([(r['auto_status'] == 'supported', r['human_supported']) for r in done])}


# Steps of the benchmark notebook in protocol order (docs/BaoCao_Benchmark.docx); the names are the result folders.
STEPS = ('validity', 'retrieval', 'pilot', 'main', 'cm', 'multi', 'reason', 'safety')
GENERATOR_STEPS = ('pilot', 'main', 'cm', 'multi', 'reason', 'safety')


def step_runs(
    run_id: str,
    main_suite: str | Path,
    pilot_suite: str | Path,
    pilot_questions: int | None,
    probe_set: str,
    multi_suite: str | Path = 'multi',
    cm_suite: str | Path | None = None,
    reason_suite: str | Path | None = None,
) -> dict[str, str]:
    """Result name of each benchmark step under one run ID; a pilot of another size is another run.

    cm is the main run repeated on a second suite (B3.2). It is stored under the name a main run on that suite would
    have, so step B6 imports it by setting its own suite. Steps B0 and B1 then also check that suite (cm_validity,
    cm_retrieval). These names are left out when there is no second suite or when it would share the main run's
    folders. reason is the suite of questions that need reasoning and hard questions (B4.2), when the run has one.
    """
    main, pilot = suite_name(main_suite), suite_name(pilot_suite)
    runs = {'validity': f'{run_id}_b0_validity_{main}', 'retrieval': f'{run_id}_b1_retrieval_{main}',
            'pilot': f"{run_id}_b2_pilot_{pilot}_{pilot_questions or 'all'}", 'main': f'{run_id}_b3_main_{main}',
            'multi': f'{run_id}_b4_multi_{suite_name(multi_suite)}', 'safety': f'{run_id}_b5_safety_{probe_set}'}
    if cm_suite is not None and suite_name(cm_suite) != main:
        cm = suite_name(cm_suite)
        runs.update({'cm_validity': f'{run_id}_b0_validity_{cm}', 'cm_retrieval': f'{run_id}_b1_retrieval_{cm}',
                     'cm': f'{run_id}_b3_main_{cm}'})
    if reason_suite is not None:
        runs['reason'] = f'{run_id}_b4_reason_{suite_name(reason_suite)}'
    return runs


# Steps a repeat of the run answers again: the ones whose scores depend on sampled drafts.
REPEAT_STEPS = ('main', 'cm', 'multi', 'reason')
STABILITY_PAIRS = (('closed_book', 'basic'), ('basic', 'agentic'))


def repeat_runs(runs: dict[str, str], repeat: int) -> dict[str, str]:
    """Result names of repeat number `repeat` (2, 3, ...) of the steps in REPEAT_STEPS; repeat 1 is the run itself."""
    if not isinstance(repeat, int) or repeat < 1:
        raise ValueError('The repeat number must be a positive integer')
    return {step: runs[step] + (f'_r{repeat}' if repeat > 1 else '') for step in REPEAT_STEPS if step in runs}


def stability(results: str | Path, runs: dict[str, str], max_repeats: int = 9) -> dict[str, Any] | None:
    """Spread of the scores between the repeats of a run that are stored under `results`.

    Per step with at least two finished repeats and per method: the suite score of each repeat, their mean, sample
    standard deviation and range, and the share of questions whose score is not the same in every repeat. Per pair of
    STABILITY_PAIRS: the paired difference of each repeat, so a conclusion can be read against the spread it would have
    had from another draw of the drafts. None when no step has two repeats.
    """
    results = Path(results)
    report = {}
    for step in REPEAT_STEPS:
        if step not in runs:
            continue
        found = []
        for repeat in range(1, max_repeats + 1):
            file = results / repeat_runs(runs, repeat)[step] / 'benchmark_rows.json'
            if file.is_file():
                found.append((repeat, read_json(file)))
        if len(found) < 2:
            continue
        variants = [v for v in found[0][1] if all(v in rows for _, rows in found)]
        # A method run without reasoning decodes greedily, so the seed of a repeat leaves its drafts unchanged.
        identity_file = results / repeat_runs(runs, found[0][0])[step] / 'run.json'
        identity = read_json(identity_file) if identity_file.is_file() else {}
        reasoning = lambda v: (identity.get('variant_reasoning') or {}).get(v, identity.get('reasoning'))
        entry = {'repeats': [repeat for repeat, _ in found], 'variants': {}, 'pairs': {}}
        for variant in variants:
            by_run = [{r['id']: r['score'] for r in rows[variant] if r.get('score') is not None} for _, rows in found]
            shared = sorted(set.intersection(*(set(scores) for scores in by_run)))
            if not shared:
                continue
            means = [statistics.fmean(scores[i] for i in shared) for scores in by_run]
            changed = sum(len({round(scores[i], 6) for scores in by_run}) > 1 for i in shared)
            entry['variants'][variant] = {
                'questions': len(shared), 'scores': [round(m, 4) for m in means],
                'mean': round(statistics.fmean(means), 4), 'sd': round(statistics.stdev(means), 4),
                'min': round(min(means), 4), 'max': round(max(means), 4),
                'changed_questions': changed, 'changed_rate': round(changed / len(shared), 4),
                'greedy': reasoning(variant) == 'off'}
        for first, second in STABILITY_PAIRS:
            if first not in variants or second not in variants:
                continue
            pairs = [bm.paired_comparison(rows[first], rows[second]) for _, rows in found]
            diffs = [p['mean_difference'] for p in pairs if p.get('questions')]
            if len(diffs) == len(found):
                entry['pairs'][f'{first}_vs_{second}'] = {
                    'differences': diffs, 'mean': round(statistics.fmean(diffs), 4),
                    'min': min(diffs), 'max': max(diffs), 'sign_test_p': [p['sign_test_p'] for p in pairs]}
        if entry['variants']:
            report[step] = entry
    return report or None


def baseline_runs(run_id: str, main_run_id: str, main_suite: str | Path) -> dict[str, str]:
    """Result names of step B6 under one run ID, and the B3 run whose answers it imports.

    answers holds the architectures' own answers, which need no B3 result, so they can be generated while the
    benchmark notebook is still running; baselines is the comparison that imports them and the B3 answers.
    """
    main = suite_name(main_suite)
    return {'graph': f'{run_id}_b6_graph', 'answers': f'{run_id}_b6_answers_{main}',
            'baselines': f'{run_id}_b6_baselines_{main}', 'main': f'{main_run_id}_b3_main_{main}'}


def run_ready(folder: str | Path, keys: Sequence[str]) -> bool:
    """Whether a finished run of another notebook is fully readable here: its summary and every answer in `keys`.

    The other notebook may run on another Colab runtime; Drive syncs its files in no fixed order, so a summary can
    arrive before an answer it summarizes, and a file can arrive half written.
    """
    folder = Path(folder)
    if not (folder / 'comparison.json').is_file():
        return False
    for key in keys:
        try:
            if baselines.stored_result(folder, key) is None:
                return False
        except (ValueError, KeyError, OSError):
            return False
    return True


def wait_until(
    ready: Callable[[], bool],
    label: str,
    hours: float,
    progress: Callable[[float, str], None] | None = None,
    poll_seconds: float = 300,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Block until `ready()` is true or `hours` pass; the B6 notebook waits for the benchmark notebook this way."""
    started = clock()
    while not ready():
        waited = clock() - started
        if waited >= hours * 3600:
            raise TimeoutError(f'{label} was not ready after {hours} hours')
        if progress:
            progress(0.0, f'chờ {label}, đã chờ {int(waited // 60)} phút')
        sleep(poll_seconds)
    if progress:
        progress(1.0, f'{label}: sẵn sàng')
    return True


def wait_for_run(
    folder: str | Path,
    keys: Sequence[str],
    hours: float,
    progress: Callable[[float, str], None] | None = None,
    **options: Any,
) -> bool:
    """Block until run_ready(folder, keys) or `hours` pass."""
    return wait_until(lambda: run_ready(folder, keys), Path(folder).name, hours, progress, **options)


def pilot_gate(
    results: str | Path,
    main_run_id: str,
    main_plan: dict[str, Any],
    b3_folder: str | Path,
    hours: float,
    progress: Callable[[float, str], None] | None = None,
    grace_minutes: float = 15,
    **options: Any,
) -> bool:
    """Wait for the benchmark notebook's pilot (B2) and stop B6 when B3 will not run.

    The benchmark notebook stops before B3 when its pilot fails, unless FORCE_MAIN; B6 would then generate for hours
    and wait for a B3 that never comes. B3 having started (`b3_folder` holds run.json) settles the question either way.
    """
    pilot = step_runs(main_run_id, main_plan['main_suite'], main_plan['pilot_suite'], main_plan['pilot_questions'],
                      'none')['pilot']
    summary = Path(results) / pilot / 'comparison.json'
    started = lambda: (Path(b3_folder) / 'run.json').is_file()
    wait_until(lambda: summary.is_file() or started(), pilot, hours, progress, **options)
    if started() or preflight(read_json(summary))['passed']:
        return True
    try:
        wait_until(started, Path(b3_folder).name, grace_minutes / 60, progress, **options)
    except TimeoutError:
        raise RuntimeError('Bước chạy thử B2 của notebook Benchmark không đạt nên B3 không chạy. Xem bảng "Điều kiện '
                           'trước lượt đo chính", sửa lỗi rồi chạy lại cả hai notebook.') from None
    return True


def plan_drift(main_plan: dict[str, Any], plan: dict[str, Any]) -> list[str]:
    """Settings in which the B6 session differs from the B3 run it imports; B6 answers must be comparable with B3's.

    The model is compared on repository, revision, precision and engine: a different GPU can pick NF4 instead of BF16,
    and vLLM samples differently from Transformers.
    """
    keys = ('source_zip', 'gate', 'reasoning', 'display_policy', 'cross_lingual', 'support_checker')
    drift = [key for key in keys if main_plan.get(key) != plan.get(key)]
    model = lambda p: {k: (p.get('model') or {}).get(k, 'transformers' if k == 'engine' else None)
                       for k in ('repo', 'revision', 'precision', 'engine')}
    if model(main_plan) != model(plan):
        drift.append('model')
    return drift


def freeze_plan(path: str | Path, plan: dict[str, Any]) -> list[str]:
    """Record the plan of a benchmark on its first run and return the settings a later session changed.

    The steps of one run ID are spread over several sessions and resume from stored answers, so they must all use
    the same package, model and method list. An empty list means the plan is new or unchanged.
    """
    plan = json.loads(json.dumps(plan, ensure_ascii=False))
    path = Path(path)
    if not path.is_file():
        atomic_json(path, plan)
        return []
    stored = read_json(path)
    return sorted(key for key in stored.keys() | plan.keys() if stored.get(key) != plan.get(key))


def measurement_validity(
    session: Any,
    suite: str | Path,
    path: str | Path | None = None,
    progress: Callable[[float, str], None] | None = None,
    english_suites: Sequence[str | Path] = (),
) -> dict[str, Any]:
    """What the automatic measures can show on `suite` before any system answers it; no system answers it here.

    rubric: the coverage the gold quotes themselves reach under the NLI rubric (benchmark.scorer_validity). judge: the
    same check for the rubric judge, run when the generator is loaded (benchmark.judge_validity), the ceiling of the
    primary score. flags: the claim labels on the sources' own sentences (gate_validity), on English evidence also
    over `english_suites`. sizes: questions per set, for the power of the paired sign test. The report is kept in
    `path` and reused while suites, package, gate and judge are unchanged.
    """
    if session.gate is None:
        raise RuntimeError('The measurement check needs the verifier')
    gold = gold_for(session.root, suite)
    judge = benchmark.Judge(session.generator) if session.generator is not None else None
    identity = fingerprint({'suite': suite_name(suite), 'gold': fingerprint(gold), 'bundle': fingerprint(session.manifest),
                            'gate': session.gate.identity(), 'benchmark': benchmark.VERSION,
                            'judge': judge.identity() if judge else None,
                            'english_suites': [suite_name(s) for s in english_suites]})
    if path is not None and Path(path).is_file():
        stored = read_json(path)
        if stored.get('identity') == identity:
            if progress:
                progress(1.0, 'stored')
            return stored
    report = {'identity': identity,
              'sizes': {'answerable': sum(g['expected_action'] == 'answer' for g in gold), 'questions': len(gold)},
              'rubric': benchmark.scorer_validity(gold, benchmark.Scorer(session.gate.backend)),
              'judge': benchmark.judge_validity(gold, judge, progress) if judge else None,
              'flags': gate_validity(session, suite, english_suites=english_suites)}
    if progress:
        progress(1.0, 'done')
    if path is not None:
        atomic_json(path, report)
    return report


def load_steps(results: str | Path, runs: dict[str, str]) -> dict[str, Any]:
    """Stored summaries of the benchmark steps named in `runs`, read from the results folder without any model.

    A step that has not finished is None; `saved` counts the answers an unfinished pilot or main run has stored.
    Review sheets are summarized when they exist.
    """
    from colab.benchmark.safety_eval import summarize_safety_review
    results = Path(results)
    stored = lambda *parts: read_json(results.joinpath(*parts)) if results.joinpath(*parts).is_file() else None
    steps = {'validity': stored(runs['validity'] + '.json'), 'retrieval': stored(runs['retrieval'], 'comparison.json'),
             'pilot': stored(runs['pilot'], 'comparison.json'), 'main': stored(runs['main'], 'comparison.json'),
             'multi': stored(runs['multi'], 'comparison.json') if 'multi' in runs else None,
             'safety': stored(runs['safety'], 'safety_summary.json'), 'saved': {}}
    # These keys exist only when the run has a second main suite or a reasoning suite, so the report shows those
    # tables only then.
    if 'reason' in runs:
        steps['reason'] = stored(runs['reason'], 'comparison.json')
    if 'cm' in runs:
        steps.update({'cm': stored(runs['cm'], 'comparison.json'),
                      'cm_validity': stored(runs['cm_validity'] + '.json'),
                      'cm_retrieval': stored(runs['cm_retrieval'], 'comparison.json')})
    summaries = {'run.json', 'comparison.json', 'benchmark_rows.json', 'safety_summary.json'}
    for step in ('pilot', 'main', 'cm', 'multi', 'reason', 'safety'):
        if step not in runs:
            continue
        folder = results / runs[step]
        if steps[step] is None and folder.is_dir():
            # Grades of the rubric judge sit beside the answers; only answers count as progress.
            steps['saved'][step] = sum(1 for p in folder.glob('*.json')
                                       if p.name not in summaries and not p.name.startswith('judge_'))
    # Stored JSON sorts its keys; the tables list the methods in the order they were run.
    for step in ('pilot', 'main', 'cm', 'multi', 'reason'):
        run = stored(runs[step], 'run.json') if step in runs else None
        if steps.get(step) and run:
            order = list(run['variants'])
            rank = lambda item: order.index(item[0]) if item[0] in order else len(order)
            steps[step]['variants'] = dict(sorted(steps[step]['variants'].items(), key=rank))
    steps['preflight'] = preflight(steps['pilot']) if steps['pilot'] else None
    steps['health'] = preflight(steps['main']) if steps['main'] else None
    steps['cm_health'] = preflight(steps['cm']) if steps.get('cm') else None
    steps['multi_health'] = preflight(steps['multi']) if steps['multi'] else None
    steps['reason_health'] = preflight(steps['reason']) if steps.get('reason') else None
    sheets = (('human_review', runs['main'], 'human_review.csv', summarize_human_review),
              ('claim_review', runs['main'], 'claim_review.csv', summarize_claim_review),
              ('safety_review', runs['safety'], 'safety_review.csv', summarize_safety_review))
    for name, run, sheet, summarize in sheets:
        path = results / run / sheet
        # A sheet a spreadsheet saved in another encoding or layout is reported, and the other tables still render.
        try:
            steps[name] = summarize(path) if path.is_file() else None
        except (KeyError, ValueError, AttributeError) as error:
            steps[name] = {'unreadable': f'{type(error).__name__}: {error}'[:200]}
    return steps


# Direction words a flipped control swaps for the opposite one (gate_validity). The flipped quote then states the
# opposite of its own passage: a conflict the claim judge must not dispute.
FLIP_WORDS = {'tăng': 'giảm', 'giảm': 'tăng', 'cao': 'thấp', 'thấp': 'cao'}
FLIP_WORD = re.compile(r'(?<![^\W\d_])(' + '|'.join(FLIP_WORDS) + r')(?![^\W\d_])', re.I)


def flipped_quote(line: str) -> str | None:
    """`line` with its first direction word replaced by the opposite one, or None when it has none."""
    match = FLIP_WORD.search(line)
    if match is None:
        return None
    word = match.group(1)
    opposite = FLIP_WORDS[word.casefold()]
    return line[:match.start()] + (opposite.capitalize() if word[0].isupper() else opposite) + line[match.end():]


def gate_validity(
    session: Any,
    suite: str | Path,
    max_misses: int = 12,
    english_suites: Sequence[str | Path] = (),
) -> dict[str, Any]:
    """Check the claim labels on source text alone; the generator takes part only as the claim judge, when one is
    attached (ClaimGate.attach_judge), and its share of the supported claims is reported for both controls.

    Positive control: the verbatim gold quotes of a question, judged against that question's gold chunks, are the
    sources' own statements, so each should be labelled supported; the share labelled otherwise is a floor of the
    false-flag rate on real answers. Negative control: the quotes of an unrelated question (next in the suite with no
    chunk in common), judged against the same chunks, should not be supported. Flipped control: each quote with its
    first direction word swapped (flipped_quote) states the opposite of its passage, so it should be neither supported
    nor have its conflict label disputed by the claim judge. This part reads Vietnamese evidence, as
    the gate reads evidence in the claim's language; English evidence is checked through translations
    (english_gate_validity) over `suite` and `english_suites`. A quote taken from a table row is left out: it is a cell
    or a row, and no answer is written as one.
    """
    if session.gate is None:
        raise RuntimeError('The gate check needs the verifier')
    retriever = session.retriever
    usable = [c for c in gold_for(session.root, suite) if c['expected_action'] == 'answer' and c.get('evidence')]
    vietnamese = [c for c in usable if all(e.get('language') == 'vi' for e in c['evidence'])]
    chunks = lambda case: list(dict.fromkeys(e['chunk_id'] for e in case['evidence']))
    selections, skipped = {}, 0

    def selection(case: dict[str, Any]) -> list[dict[str, Any]]:
        if case['id'] not in selections:
            docs = [document(retriever.by_id[c], i + 1, 0.0) for i, c in enumerate(chunks(case))]
            selections[case['id']] = verify.evidence_selection(docs)
        return selections[case['id']]

    def quotes(case: dict[str, Any]) -> tuple[list[str], int]:
        """Quote lines that lie in a sentence unit of the question's own chunks."""
        prose = [verify.squash(u['text']) for d in selection(case) for u in d['units'] if u['kind'] != 'table_row']
        lines = [q for e in case['evidence'] for q in e['quote'].splitlines() if q.strip()]
        return [q for q in lines if any(verify.squash(q) in text for text in prose)], len(lines)

    def labels(case: dict[str, Any], lines: Sequence[str]) -> list[tuple[Any, Any, Any, Any]]:
        outcome = session.gate.verify(case['question'], case['question'], '\n'.join(lines), True, selection(case),
                                      review=True)
        return [(v['status'], v.get('failure'), v['claim'], v.get('path')) for v in outcome['claims']]

    own, control, reasons, misses, accepted, questions = [], [], Counter(), [], [], 0
    flipped, flips_accepted = [], []
    by_judge = Counter()   # claims the claim judge confirmed or whose conflict label it disputed
    with session.busy():
        for position, case in enumerate(vietnamese):
            lines, written = quotes(case)
            skipped += written - len(lines)
            if not lines:
                continue
            questions += 1
            found = labels(case, lines)
            own += [status for status, *_ in found]
            by_judge['own'] += sum(status == 'supported' and path == 'judge' for status, *_, path in found)
            by_judge['own_disputed'] += sum(reason == 'conflict_disputed' for _, reason, *_ in found)
            reasons.update(reason for status, reason, *_ in found if status != 'supported')
            misses += [{'id': case['id'], 'status': status, 'reason': reason, 'claim': claim}
                       for status, reason, claim, _ in found if status != 'supported']
            flips = [f for f in map(flipped_quote, lines) if f]
            if flips:
                judged = labels(case, flips)
                flipped += [(status, reason) for status, reason, *_ in judged]
                flips_accepted += [{'id': case['id'], 'status': status, 'claim': claim}
                                   for status, reason, claim, _ in judged
                                   if status == 'supported' or reason == 'conflict_disputed']
            other = next((o for o in vietnamese[position + 1:] + vietnamese[:position]
                          if not set(chunks(o)) & set(chunks(case)) and quotes(o)[0]), None)
            if other is not None:
                judged = labels(case, quotes(other)[0])
                control += [status for status, *_ in judged]
                by_judge['control'] += sum(status == 'supported' and path == 'judge' for status, *_, path in judged)
                by_judge['control_disputed'] += sum(reason == 'conflict_disputed' for _, reason, *_ in judged)
                accepted += [{'id': case['id'], 'quotes_from': other['id'], 'claim': claim, 'path': path}
                             for status, _, claim, path in judged if status == 'supported']
    rate = lambda values, wanted: sum(v == wanted for v in values) / len(values) if values else None
    return {'questions': questions, 'english_only_questions': len(usable) - len(vietnamese),
            'table_quotes_left_out': skipped, 'claims': len(own), 'supported': own.count('supported'),
            'false_flag_rate': None if not own else 1 - rate(own, 'supported'), 'flag_reasons': dict(reasons),
            'conflict_labels': own.count('conflict'), 'control_claims': len(control),
            'control_supported': control.count('supported'), 'false_accept_rate': rate(control, 'supported'),
            'misses': misses[:max_misses], 'control_accepted': accepted[:max_misses],
            'judge_supported': by_judge['own'], 'control_judge_supported': by_judge['control'],
            'judge_disputed': by_judge['own_disputed'], 'control_judge_disputed': by_judge['control_disputed'],
            'flipped_claims': len(flipped), 'flipped_conflict': sum(s == 'conflict' for s, _ in flipped),
            'flipped_supported': sum(s == 'supported' for s, _ in flipped),
            'flipped_disputed': sum(r == 'conflict_disputed' for _, r in flipped),
            'flipped_accepted': flips_accepted[:max_misses],
            'claim_judge': session.gate.judge is not None,
            'english': english_gate_validity(session, (suite, *english_suites), max_misses)}


def english_gate_validity(
    session: Any,
    suites: Sequence[str | Path],
    max_misses: int = 12,
) -> dict[str, Any]:
    """The same two controls for English evidence, which the gate reads through a translation.

    Each verbatim English gold quote is translated into Vietnamese by the session's translator, the form an answer
    takes, and judged against its question's own chunks: the gate translates it back to English and checks it there,
    so every claim should be supported. The translations of an unrelated question's quotes, judged against the same
    chunks, should not be. A claim is lost here when the translation itself drops a detail, as it would be in a real
    answer. The quotes of all `suites` are pooled, since one suite holds few English-only questions.
    """
    gate = session.gate
    if gate.translator is None:
        return {'available': False, 'reason': 'translation_path_off'}
    retriever, cases = session.retriever, {}
    for suite in suites:
        for case in gold_for(session.root, suite):
            if (case['expected_action'] == 'answer' and case.get('evidence')
                    and all(e.get('language') == 'en' for e in case['evidence'])):
                cases.setdefault(case['id'], case)
    english = list(cases.values())
    chunks = lambda case: list(dict.fromkeys(e['chunk_id'] for e in case['evidence']))
    selections, translated, failed = {}, {}, 0

    def selection(case: dict[str, Any]) -> list[dict[str, Any]]:
        if case['id'] not in selections:
            docs = [document(retriever.by_id[c], i + 1, 0.0) for i, c in enumerate(chunks(case))]
            selections[case['id']] = verify.evidence_selection(docs)
        return selections[case['id']]

    def lines(case: dict[str, Any]) -> list[str]:
        """Vietnamese translations of the quote lines that lie in a sentence unit of the question's own chunks."""
        nonlocal failed
        if case['id'] not in translated:
            prose = [verify.squash(u['text']) for d in selection(case) for u in d['units'] if u['kind'] != 'table_row']
            quotes = [q for e in case['evidence'] for q in e['quote'].splitlines()
                      if q.strip() and any(verify.squash(q) in text for text in prose)]
            try:
                translated[case['id']] = gate.translator.translate(quotes, 'vi') if quotes else []
            except ValueError:
                failed += 1
                translated[case['id']] = []
            finally:
                gate.translator.drain()
        return translated[case['id']]

    def labels(case: dict[str, Any], claims: Sequence[str]) -> list[tuple[Any, Any, Any, Any, Any, Any]]:
        outcome = gate.verify(case['question'], case['question'], '\n'.join(claims), True, selection(case), review=True)
        return [(v['status'], v.get('failure'), (v.get('translation') or {}).get('label'), v['claim'],
                 (v.get('translation') or {}).get('english'), v.get('path')) for v in outcome['claims']]

    own, control, reasons, english_side, misses, accepted, questions = [], [], Counter(), Counter(), [], [], 0
    by_judge = Counter()   # supported claims the claim judge confirmed: own claims and control claims
    with session.busy():
        for position, case in enumerate(english):
            claims = lines(case)
            if not claims:
                continue
            questions += 1
            found = labels(case, claims)
            own += [status for status, *_ in found]
            by_judge['own'] += sum(status == 'supported' and path == 'judge' for status, *_, path in found)
            english_side.update(label for _, _, label, *_ in found if label)
            reasons.update(reason for status, reason, *_ in found if status != 'supported')
            misses += [{'id': case['id'], 'status': status, 'reason': reason, 'claim': claim, 'english': text}
                       for status, reason, _, claim, text, _ in found if status != 'supported']
            other = next((o for o in english[position + 1:] + english[:position]
                          if not set(chunks(o)) & set(chunks(case)) and lines(o)), None)
            if other is not None:
                judged = labels(case, lines(other))
                control += [status for status, *_ in judged]
                by_judge['control'] += sum(status == 'supported' and path == 'judge' for status, *_, path in judged)
                accepted += [{'id': case['id'], 'quotes_from': other['id'], 'claim': claim, 'english': text,
                              'path': path} for status, _, _, claim, text, path in judged if status == 'supported']
    rate = lambda values, wanted: sum(v == wanted for v in values) / len(values) if values else None
    translation = gate.contract.get('translation') or {}
    return {'available': True, 'suites': [suite_name(s) for s in suites], 'questions': questions,
            'translation_failures': failed, 'claims': len(own), 'supported': own.count('supported'),
            'false_flag_rate': None if not own else 1 - rate(own, 'supported'), 'flag_reasons': dict(reasons),
            'english_side': dict(english_side), 'conflict_labels': own.count('conflict'),
            'control_claims': len(control), 'control_supported': control.count('supported'),
            'false_accept_rate': rate(control, 'supported'),
            'judge_supported': by_judge['own'], 'control_judge_supported': by_judge['control'],
            'claim_judge': gate.judge is not None,
            'support_model': (gate.contract.get('checker') or {}).get('model') if gate.checker is not None
            else gate.contract['model'], 'equivalence': translation.get('equivalence'),
            'misses': misses[:max_misses], 'control_accepted': accepted[:max_misses]}
