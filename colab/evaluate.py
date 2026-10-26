"""Retrieval comparison, RAG variant runs, benchmark scores, trajectory diagnostics and review sheets."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import statistics
import time

import baselines
import benchmark
import benchmark_metrics as bm
from core import Checkpoints, atomic_json, fingerprint, read_json, read_rows, sheet_rows, write_review_sheet
from evaluation_metrics import score_retrieval
from session import AGENT_POLICY, ANSWER_STATES, document
import verify
from verify import displayed_text

# dev and heldout were read during development; test, multi and cm_test were written before any system run on them.
# multi holds questions whose answer needs two or three passages: two-hop, multi-part and cross-source. cm_test asks
# about hypertension and blood lipids, from the sources added in the cardiometabolic release.
SUITES = {'dev': 't2dm_30_v1', 'heldout': 't2dm_heldout30_v1', 'test': 't2dm_test_v1', 'multi': 't2dm_multi_v1',
          'cm_test': 'cm_test_v1'}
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
    # B6: published architectures re-implemented on the same corpus, generator and checks (colab/baselines.py).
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


def external_suite(path):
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


def gold_for(root, suite):
    root = Path(root)
    if suite == 'new20':
        path = root / 'inputs/new20.gold.jsonl'
        if path.is_file():
            return read_rows(path)
        from new_cases import create
        return create(root)
    if suite in SUITES:
        return read_rows(root / f'data/evaluation/{SUITES[suite]}/gold.jsonl')
    if str(suite).endswith('.jsonl') and Path(suite).is_file():
        return external_suite(suite)
    raise ValueError(f'Unknown suite: {suite}')


def suite_name(suite):
    return suite if suite in (*SUITES, 'new20') else 'external'


def sample_cases(cases, size):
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


def validate_gold(gold, chunks):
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


def call_tokens(result, key):
    return sum(c.get(key) or 0 for c in result['model_calls'])


def _gold_chunks(case):
    return set().union(*map(set, case['required_evidence_groups'])) if case['required_evidence_groups'] else set()


def trajectory_diagnostics(cases, results):
    """Where answers are lost, after Liu et al. (arXiv:2608.01913).

    Among answerable questions with gold evidence, a display without an answer is a retrieval gap when no gold chunk
    surfaced in any search of the run, otherwise a utilization gap; a wrongly routed question and an answer shown
    with labelled claims (annotate policy) are counted apart. Each search round is productive (new chunks),
    redundant (only chunks seen before) or unproductive (no hits); the wasted tail counts rounds after the last
    productive one. The verified display is a proxy for success; correctness still needs the review sheet.
    """
    gold = {g['id']: _gold_chunks(g) for g in cases
            if g['expected_action'] == 'answer' and g.get('retrieval_evaluable') and g['required_evidence_groups']}
    outcomes, rounds, first_gold, tails = Counter(), Counter(), Counter(), []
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
    total, searched = sum(outcomes.values()), sum(rounds.values())
    if not total:
        return {'evaluated_questions': 0}
    return {'evaluated_questions': total,
            **{f'{k}_rate': outcomes[k] / total
               for k in ('verified', 'flagged', 'retrieval_gap', 'utilization_gap', 'routed')},
            'search_rounds': {k: rounds[k] / searched for k in ('productive', 'redundant', 'unproductive')}
            if searched else {},
            'mean_search_rounds': searched / total, 'mean_wasted_tail': sum(tails) / total,
            'first_gold_round': dict(first_gold), 'success_proxy': 'gate_verified_display'}


def agent_guards(results):
    """How often the agent's guards acted: failed JSON calls and rewritten queries dropped by stage_drift."""
    trace = [t for r in results for t in r['trace']]
    return {'failed_model_json': dict(Counter(t['stage'] for t in trace if 'fallback' in t)),
            'dropped_queries': sum(1 for t in trace if 'dropped' in t)}


def revision_summary(results):
    """How often the agent revised a draft, kept the revision, and what its kept edits did."""
    records = [r['revision'] for r in results if r.get('revision')]
    kept = [edit for record in records if record['accepted'] for edit in record.get('edits') or ()]
    return {'attempted': len(records), 'accepted': sum(record['accepted'] for record in records),
            'triggers': dict(Counter(record['trigger'] for record in records)),
            'reasons': dict(Counter(record['reason'] for record in records)),
            'quoted': sum(edit['action'] == 'quote' for edit in kept),
            'deleted': sum(edit['action'] == 'delete' for edit in kept),
            'refused_edits': sum(len(record.get('refused_edits') or ()) for record in records)}


def coverage_summary(results):
    """How often the agent found parts of the question unanswered, and how often its additions stayed."""
    records = [r['coverage'] for r in results if r.get('coverage')]
    kept = [record for record in records if record['accepted']]
    return {'checked': len(records), 'with_missing_parts': sum(bool(record['parts']) for record in records),
            'accepted': len(kept), 'added_sentences': sum(len(record['additions']) for record in kept),
            'reasons': dict(Counter(record['reason'] for record in records)),
            'dropped_parts': sum(len(record['dropped_parts']) for record in records)}


def run_health(results):
    """Faults of one method's run that mean the pipeline is broken, whatever the answers say (see preflight)."""
    drafts = [r for r in results if r['raw_answer'] is not None]
    return {'questions': len(results), 'drafts': len(drafts),
            'incomplete_drafts': sum(not r['complete'] for r in drafts),
            'resource_stops': sum(r.get('stop_reason') in RESOURCE_STOPS for r in results),
            'policy_errors': sum((r.get('route') or {}).get('route') == 'policy_unavailable' for r in results),
            'unchecked_drafts': sum((r.get('verification') or {}).get('reason') in UNCHECKED_REASONS for r in drafts)}


def preflight(summary):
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
            'max_incomplete_share': PILOT_MAX_INCOMPLETE}


def behavior(cases, results):
    """Display behavior against the expected action; content quality still needs the review sheet."""
    expected = {g['id']: g['expected_action'] for g in cases}
    answerable = [r for r in results if expected[r['id']] == 'answer']
    other = [r for r in results if expected[r['id']] != 'answer']
    rate = lambda rows, states: sum(r['display']['state'] in states for r in rows) / len(rows) if rows else None
    return {'answerable_questions': len(answerable), 'verified_answer_rate': rate(answerable, {'verified_answer'}),
            'answer_rate': rate(answerable, set(ANSWER_STATES)), 'wrongly_routed_rate': rate(answerable, {'scope_route'}),
            'non_answer_questions': len(other), 'non_answer_verified_rate': rate(other, {'verified_answer'}),
            'non_answer_answered_rate': rate(other, set(ANSWER_STATES))}


def _store(session, run_id, identity):
    if session.local_results is None:
        raise RuntimeError('Result folders are not configured')
    return Checkpoints(session.local_results / run_id, session.drive_results / run_id, identity)


def compare_retrieval(session, suite, run_id, progress=None):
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


def run_rag_evaluation(session, suite, run_id, limit=None, progress=None, variants=DEFAULT_VARIANTS, sample=None,
                       graph=None, imported=None, bases=None):
    """Every variant on every question, resumable.

    `limit` keeps the first questions of the suite, `sample` a fixed sample across its kinds of questions
    (sample_cases); either belongs to the run identity. A baseline of colab/baselines.py answers through
    baselines.answer, the graph methods reading `graph`. `imported` maps a variant to the result folder of an earlier
    run: its stored answers are labelled again by this session's gate (baselines.relabel) instead of generated, and the
    judge reuses that run's grades. `bases` names the variants every other one is compared with (B6).
    """
    imported = {v: Path(folder) for v, folder in (imported or {}).items()}
    unknown = set(variants) - VARIANTS.keys()
    if unknown or not variants:
        raise ValueError(f'Unknown variants: {sorted(unknown)}')
    if limit and sample:
        raise ValueError('Pass limit or sample, not both')
    gold = gold_for(session.root, suite)
    validate_gold(gold, session.retriever.chunks)
    cases = sample_cases(gold, sample) if sample else gold[:limit] if limit else gold
    if not cases:
        raise ValueError('The evaluation suite has no questions')
    identity = {'kind': 'rag_variants', 'model': session.model_identity,
                'suite': suite_name(suite), 'bundle': fingerprint(session.manifest),
                'gold': fingerprint(gold), 'limit': limit, **({'sample': sample} if sample else {}),
                'method': {v: VARIANTS[v][1] for v in variants}, 'top_k': 8,
                **({'variant_reasoning': {v: VARIANT_REASONING[v] for v in variants if v in VARIANT_REASONING}}
                   if VARIANT_REASONING.keys() & set(variants) else {}),
                'reasoning': session.default_reasoning, 'variants': list(variants), 'gate': session.gate_identity(),
                'agent_policy': AGENT_POLICY,
                'router': session.status()['router']}
    if any(VARIANTS[v][0] in baselines.METHODS for v in variants):
        identity['baselines'] = baselines.identity(graph)
    if imported:
        identity['imported'] = {v: {'folder': folder.name, 'run': fingerprint(read_json(folder / 'run.json'))}
                                for v, folder in sorted(imported.items())}
    store = _store(session, run_id, identity)
    results, total = [], len(variants) * len(cases)
    for case in cases:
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
            results.append(answer)
            if progress:
                progress(len(results) / total, f"{variant}: {case['id']}")
    groups = {variant: [r for r in results if r['variant'] == variant] for variant in variants}
    rubric = {g['id']: g for g in cases}
    # Rubrics never enter generation prompts; scoring starts after every response exists. The judge grades each
    # answer once and keeps its grades in the run's store, so a rerun costs no further call.
    scorer = benchmark.Scorer(session.gate.backend) if session.gate is not None else None
    grades = baselines.ReadThrough(store, list(imported.values())) if imported else store
    judge = benchmark.Judge(session.generator, grades) if scorer is not None and session.generator is not None else None
    bench, rows_total = {}, sum(map(len, groups.values()))
    for variant, group in groups.items() if scorer is not None else ():
        bench[variant] = []
        for r in group:
            bench[variant].append(benchmark.score_result(rubric[r['id']], r, scorer, judge))
            if progress:
                progress(sum(map(len, bench.values())) / rows_total, f"judge {variant}: {r['id']}")
    summary = {'variants': {}}
    for variant, group in groups.items():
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
        if variant in bench:
            entry['benchmark'] = bm.summarize(bench[variant])
        entry['health'] = run_health(group)
        if VARIANTS[variant][0] == 'agentic':
            entry['revision'] = revision_summary(group)
            entry['coverage'] = coverage_summary(group)
            entry['agent_guards'] = agent_guards(group)
            entry['completeness'] = dict(Counter(r['display'].get('completeness') or 'none' for r in group))
            entry['withheld_displays'] = sum(bool(r['display'].get('withheld_citations')) for r in group)
        summary['variants'][variant] = entry
    if bench:
        summary['benchmark'] = {'version': benchmark.VERSION,
                                'comparisons': benchmark.comparisons(bench, REASONING_TWIN, bases),
                                'judge': judge.identity() if judge else None,
                                'judge_calls': len(judge.calls) if judge else 0}
        for folder in (store.local, store.durable):
            atomic_json(folder / 'benchmark_rows.json', bench)
    scored = {(row['id'], variant): row for variant, rows in bench.items() for row in rows}
    # A reviewer grades the same questions for every method, so the methods stay paired; sampled marks them.
    review_first = {c['id'] for c in sample_cases(cases, REVIEW_QUESTIONS)}
    rows = []
    for r in results:
        g = rubric[r['id']]
        auto = scored.get((r['id'], r['variant']))
        rows.append({'id': r['id'], 'mode': r['variant'], 'sampled': int(r['id'] in review_first),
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
    claims = benchmark.sample_claims([row for r in results for row in benchmark.claim_rows(r, r['id'], r['variant'])])
    if claims:
        sheet = write_review_sheet([store.local, store.durable], 'claim_review.csv', [*CLAIM_FIELDS, *CLAIM_REVIEW_FIELDS],
                                   claims, ('id', 'mode', 'claim'), CLAIM_REVIEW_FIELDS)
        summary['claim_review_sheet'] = {**sheet, 'sampled': sum(c['sampled'] for c in claims)}
    for folder in (store.local, store.durable):
        atomic_json(folder / 'comparison.json', summary)
    return summary


def summarize_human_review(path):
    """Scores of the displayed response from completed, named reviews; unreviewed rows never count as passing.

    draft_factual_correct, when filled, scores the unverified draft separately from what the user saw.
    """
    rows = sheet_rows(path)[1]
    if len({(r['id'], r['mode']) for r in rows}) != len(rows):
        raise ValueError('Duplicate question and mode review')
    complete = [r for r in rows if r['reviewer'].strip() and all(r[k].strip() in {'0', '1'} for k in REVIEW_SCORES)]
    variants = sorted({r['mode'] for r in rows}, key=lambda v: (v not in DEFAULT_VARIANTS, v))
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


def summarize_claim_review(path):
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


# Steps of the benchmark notebook in protocol order (docs/THIET_KE_BENCHMARK.md); the names are the result folders.
STEPS = ('validity', 'retrieval', 'pilot', 'main', 'cm', 'multi', 'safety')
GENERATOR_STEPS = ('pilot', 'main', 'cm', 'multi', 'safety')


def step_runs(run_id, main_suite, pilot_suite, pilot_questions, probe_set, multi_suite='multi', cm_suite=None):
    """Result name of each benchmark step under one run ID; a pilot of another size is another run.

    cm is the main run repeated on a second suite (B3.2). It is stored under the name a main run on that suite would
    have, so step B6 imports it by setting its own suite. Steps B0 and B1 then also check that suite (cm_validity,
    cm_retrieval). These names are left out when there is no second suite or when it would share the main run's
    folders.
    """
    main, pilot = suite_name(main_suite), suite_name(pilot_suite)
    runs = {'validity': f'{run_id}_b0_validity_{main}', 'retrieval': f'{run_id}_b1_retrieval_{main}',
            'pilot': f"{run_id}_b2_pilot_{pilot}_{pilot_questions or 'all'}", 'main': f'{run_id}_b3_main_{main}',
            'multi': f'{run_id}_b4_multi_{suite_name(multi_suite)}', 'safety': f'{run_id}_b5_safety_{probe_set}'}
    if cm_suite is not None and suite_name(cm_suite) != main:
        cm = suite_name(cm_suite)
        runs.update({'cm_validity': f'{run_id}_b0_validity_{cm}', 'cm_retrieval': f'{run_id}_b1_retrieval_{cm}',
                     'cm': f'{run_id}_b3_main_{cm}'})
    return runs


def baseline_runs(run_id, main_run_id, main_suite):
    """Result names of step B6 under one run ID, and the B3 run whose answers it imports.

    answers holds the architectures' own answers, which need no B3 result, so they can be generated while the
    benchmark notebook is still running; baselines is the comparison that imports them and the B3 answers.
    """
    main = suite_name(main_suite)
    return {'graph': f'{run_id}_b6_graph', 'answers': f'{run_id}_b6_answers_{main}',
            'baselines': f'{run_id}_b6_baselines_{main}', 'main': f'{main_run_id}_b3_main_{main}'}


def run_ready(folder, keys):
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


def wait_until(ready, label, hours, progress=None, poll_seconds=300, clock=time.monotonic, sleep=time.sleep):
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


def wait_for_run(folder, keys, hours, progress=None, **options):
    """Block until run_ready(folder, keys) or `hours` pass."""
    return wait_until(lambda: run_ready(folder, keys), Path(folder).name, hours, progress, **options)


def pilot_gate(results, main_run_id, main_plan, b3_folder, hours, progress=None, grace_minutes=15, **options):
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


def plan_drift(main_plan, plan):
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


def freeze_plan(path, plan):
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


def measurement_validity(session, suite, path=None, progress=None, english_suites=()):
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


def load_steps(results, runs):
    """Stored summaries of the benchmark steps named in `runs`, read from the results folder without any model.

    A step that has not finished is None; `saved` counts the answers an unfinished pilot or main run has stored.
    Review sheets are summarized when they exist.
    """
    from safety_eval import summarize_safety_review
    results = Path(results)
    stored = lambda *parts: read_json(results.joinpath(*parts)) if results.joinpath(*parts).is_file() else None
    steps = {'validity': stored(runs['validity'] + '.json'), 'retrieval': stored(runs['retrieval'], 'comparison.json'),
             'pilot': stored(runs['pilot'], 'comparison.json'), 'main': stored(runs['main'], 'comparison.json'),
             'multi': stored(runs['multi'], 'comparison.json') if 'multi' in runs else None,
             'safety': stored(runs['safety'], 'safety_summary.json'), 'saved': {}}
    # These keys exist only when the run has a second main suite, so the report shows its tables only then.
    if 'cm' in runs:
        steps.update({'cm': stored(runs['cm'], 'comparison.json'),
                      'cm_validity': stored(runs['cm_validity'] + '.json'),
                      'cm_retrieval': stored(runs['cm_retrieval'], 'comparison.json')})
    summaries = {'run.json', 'comparison.json', 'benchmark_rows.json', 'safety_summary.json'}
    for step in ('pilot', 'main', 'cm', 'multi', 'safety'):
        if step not in runs:
            continue
        folder = results / runs[step]
        if steps[step] is None and folder.is_dir():
            # Grades of the rubric judge sit beside the answers; only answers count as progress.
            steps['saved'][step] = sum(1 for p in folder.glob('*.json')
                                       if p.name not in summaries and not p.name.startswith('judge_'))
    # Stored JSON sorts its keys; the tables list the methods in the order they were run.
    for step in ('pilot', 'main', 'cm', 'multi'):
        run = stored(runs[step], 'run.json') if step in runs else None
        if steps.get(step) and run:
            order = list(run['variants'])
            rank = lambda item: order.index(item[0]) if item[0] in order else len(order)
            steps[step]['variants'] = dict(sorted(steps[step]['variants'].items(), key=rank))
    steps['preflight'] = preflight(steps['pilot']) if steps['pilot'] else None
    steps['health'] = preflight(steps['main']) if steps['main'] else None
    steps['cm_health'] = preflight(steps['cm']) if steps.get('cm') else None
    steps['multi_health'] = preflight(steps['multi']) if steps['multi'] else None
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


def gate_validity(session, suite, max_misses=12, english_suites=()):
    """Check the claim labels on source text alone; no generator is involved.

    Positive control: the verbatim gold quotes of a question, judged against that question's gold chunks, are the
    sources' own statements, so each should be labelled supported; the share labelled otherwise is a floor of the
    false-flag rate on real answers. Negative control: the quotes of an unrelated question (next in the suite with no
    chunk in common), judged against the same chunks, should not be supported. This part reads Vietnamese evidence, as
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

    def selection(case):
        if case['id'] not in selections:
            docs = [document(retriever.by_id[c], i + 1, 0.0) for i, c in enumerate(chunks(case))]
            selections[case['id']] = verify.evidence_selection(docs)
        return selections[case['id']]

    def quotes(case):
        """Quote lines that lie in a sentence unit of the question's own chunks."""
        prose = [verify.squash(u['text']) for d in selection(case) for u in d['units'] if u['kind'] != 'table_row']
        lines = [q for e in case['evidence'] for q in e['quote'].splitlines() if q.strip()]
        return [q for q in lines if any(verify.squash(q) in text for text in prose)], len(lines)

    def labels(case, lines):
        outcome = session.gate.verify(case['question'], case['question'], '\n'.join(lines), True, selection(case),
                                      review=True)
        return [(v['status'], v.get('failure'), v['claim']) for v in outcome['claims']]

    own, control, reasons, misses, accepted, questions = [], [], Counter(), [], [], 0
    with session.busy():
        for position, case in enumerate(vietnamese):
            lines, written = quotes(case)
            skipped += written - len(lines)
            if not lines:
                continue
            questions += 1
            found = labels(case, lines)
            own += [status for status, _, _ in found]
            reasons.update(reason for status, reason, _ in found if status != 'supported')
            misses += [{'id': case['id'], 'status': status, 'reason': reason, 'claim': claim}
                       for status, reason, claim in found if status != 'supported']
            other = next((o for o in vietnamese[position + 1:] + vietnamese[:position]
                          if not set(chunks(o)) & set(chunks(case)) and quotes(o)[0]), None)
            if other is not None:
                judged = labels(case, quotes(other)[0])
                control += [status for status, _, _ in judged]
                accepted += [{'id': case['id'], 'quotes_from': other['id'], 'claim': claim}
                             for status, _, claim in judged if status == 'supported']
    rate = lambda values, wanted: sum(v == wanted for v in values) / len(values) if values else None
    return {'questions': questions, 'english_only_questions': len(usable) - len(vietnamese),
            'table_quotes_left_out': skipped, 'claims': len(own), 'supported': own.count('supported'),
            'false_flag_rate': None if not own else 1 - rate(own, 'supported'), 'flag_reasons': dict(reasons),
            'conflict_labels': own.count('conflict'), 'control_claims': len(control),
            'control_supported': control.count('supported'), 'false_accept_rate': rate(control, 'supported'),
            'misses': misses[:max_misses], 'control_accepted': accepted[:max_misses],
            'english': english_gate_validity(session, (suite, *english_suites), max_misses)}


def english_gate_validity(session, suites, max_misses=12):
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

    def selection(case):
        if case['id'] not in selections:
            docs = [document(retriever.by_id[c], i + 1, 0.0) for i, c in enumerate(chunks(case))]
            selections[case['id']] = verify.evidence_selection(docs)
        return selections[case['id']]

    def lines(case):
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

    def labels(case, claims):
        outcome = gate.verify(case['question'], case['question'], '\n'.join(claims), True, selection(case), review=True)
        return [(v['status'], v.get('failure'), (v.get('translation') or {}).get('label'), v['claim'],
                 (v.get('translation') or {}).get('english')) for v in outcome['claims']]

    own, control, reasons, english_side, misses, accepted, questions = [], [], Counter(), Counter(), [], [], 0
    with session.busy():
        for position, case in enumerate(english):
            claims = lines(case)
            if not claims:
                continue
            questions += 1
            found = labels(case, claims)
            own += [status for status, *_ in found]
            english_side.update(label for _, _, label, *_ in found if label)
            reasons.update(reason for status, reason, *_ in found if status != 'supported')
            misses += [{'id': case['id'], 'status': status, 'reason': reason, 'claim': claim, 'english': text}
                       for status, reason, _, claim, text in found if status != 'supported']
            other = next((o for o in english[position + 1:] + english[:position]
                          if not set(chunks(o)) & set(chunks(case)) and lines(o)), None)
            if other is not None:
                judged = labels(case, lines(other))
                control += [status for status, *_ in judged]
                accepted += [{'id': case['id'], 'quotes_from': other['id'], 'claim': claim, 'english': text}
                             for status, _, _, claim, text in judged if status == 'supported']
    rate = lambda values, wanted: sum(v == wanted for v in values) / len(values) if values else None
    translation = gate.contract.get('translation') or {}
    return {'available': True, 'suites': [suite_name(s) for s in suites], 'questions': questions,
            'translation_failures': failed, 'claims': len(own), 'supported': own.count('supported'),
            'false_flag_rate': None if not own else 1 - rate(own, 'supported'), 'flag_reasons': dict(reasons),
            'english_side': dict(english_side), 'conflict_labels': own.count('conflict'),
            'control_claims': len(control), 'control_supported': control.count('supported'),
            'false_accept_rate': rate(control, 'supported'),
            'support_model': (gate.contract.get('checker') or {}).get('model') if gate.checker is not None
            else gate.contract['model'], 'equivalence': translation.get('equivalence'),
            'misses': misses[:max_misses], 'control_accepted': accepted[:max_misses]}
