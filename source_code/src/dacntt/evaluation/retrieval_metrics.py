"""Anchor-based retrieval metrics. Unjudged passages are not labeled irrelevant."""
from __future__ import annotations

from collections.abc import Mapping, Sequence, Set as AbstractSet
import math
from typing import Any


def group_dcg(ranked: Sequence[str], groups: Sequence[AbstractSet[str]]) -> float:
    """DCG over evidence groups (BEIR's nDCG with binary gains, Thakur et al., NeurIPS 2021).

    The chunks of one group are alternatives: a group gains 1 at the rank of its first chunk in `ranked` and nothing
    for later ones, so retrieving a second alternative neither helps nor hurts.
    """
    firsts = (next((r for r, cid in enumerate(ranked, 1) if cid in group), None) for group in groups)
    return sum(1.0 / math.log2(rank + 1) for rank in firsts if rank is not None)


def ideal_group_dcg(groups: Sequence[AbstractSet[str]], k: int) -> float:
    """Highest group_dcg any ranking of k chunks reaches; a chunk shared by two groups covers both at one rank.

    Exact dynamic programme over the set of groups already covered: the gain of the next rank depends only on that
    set, chunks covering the same groups are interchangeable, and a chunk adding no group is never worth a rank.
    """
    patterns = {frozenset(i for i, group in enumerate(groups) if cid in group) for cid in set().union(*groups)}
    best: dict[frozenset[int], float] = {frozenset(): 0.0}
    found = 0.0
    for rank in range(1, min(k, len(groups)) + 1):
        reached: dict[frozenset[int], float] = {}
        for covered, value in best.items():
            for pattern in patterns:
                gain = len(pattern - covered)
                if gain:
                    nxt, total = covered | pattern, value + gain / math.log2(rank + 1)
                    if total > reached.get(nxt, -1.0):
                        reached[nxt] = total
        if not reached:
            break
        best, found = reached, max(found, max(reached.values()))
    return found


def score_retrieval(
    gold: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    valid_chunk_ids: AbstractSet[str],
    ks: Sequence[int] = (1, 3, 5, 10),
) -> dict[str, Any]:
    if not ks or any(not isinstance(k, int) or k < 1 for k in ks):
        raise ValueError('Invalid k')
    by_id = {row['id']: row for row in gold}
    if len(by_id) != len(gold):
        raise ValueError('Duplicate gold id')
    pred = {row['id']: row for row in predictions}
    if len(pred) != len(predictions):
        raise ValueError('Duplicate prediction id')
    if pred.keys() != by_id.keys():
        raise ValueError('Predictions must contain every question exactly once')
    rows = []
    for qid, g in by_id.items():
        ranked = pred[qid]['retrieved_chunk_ids']
        if not isinstance(ranked, list) or any(not isinstance(cid, str) for cid in ranked):
            raise ValueError('Ranked IDs must be a list of strings')
        if len(ranked) != len(set(ranked)):
            raise ValueError('Duplicate retrieved chunk id')
        if not set(ranked) <= valid_chunk_ids:
            raise ValueError('Unknown or inactive chunk id')
        if not g['retrieval_evaluable']:
            rows.append({'id': qid, 'retrieval_evaluated': False,
                         'reason': 'response behavior must be reviewed separately'})
            continue
        groups = [set(group) for group in g['required_evidence_groups']]
        if not groups or any(not group or not group <= valid_chunk_ids for group in groups):
            raise ValueError('Invalid evidence groups')
        anchors = set().union(*groups)
        first = next((i for i, cid in enumerate(ranked, 1) if cid in anchors), None)
        row = {'id': qid, 'retrieval_evaluated': True, 'first_anchor_rank': first,
               'reciprocal_rank_at_10': 1 / first if first is not None and first <= 10 else 0}
        for k in ks:
            top = set(ranked[:k])
            count = sum(bool(top & group) for group in groups)
            row[f'anchor_hit@{k}'] = int(count > 0)
            row[f'evidence_group_coverage@{k}'] = count / len(groups)
            row[f'all_evidence_groups_hit@{k}'] = int(count == len(groups))
            row[f'ndcg@{k}'] = group_dcg(ranked[:k], groups) / ideal_group_dcg(groups, k)
        rows.append(row)
    evaluated = [r for r in rows if r['retrieval_evaluated']]
    metric_keys = [f'{name}@{k}' for k in ks
                   for name in ('anchor_hit', 'evidence_group_coverage', 'all_evidence_groups_hit', 'ndcg')]
    metric_keys.append('reciprocal_rank_at_10')
    aggregate = {key: sum(r[key] for r in evaluated) / len(evaluated) if evaluated else None for key in metric_keys}
    return {'evaluated_questions': len(evaluated), 'behavior_only_questions': len(rows) - len(evaluated),
            'metrics': aggregate, 'per_question': rows, 'judgments': 'non-exhaustive positive anchors',
            'answer_quality_evaluated': False}
