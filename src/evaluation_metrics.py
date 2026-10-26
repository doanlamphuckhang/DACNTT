"""Anchor-based retrieval metrics. Unjudged passages are not labeled irrelevant."""


def score_retrieval(gold, predictions, valid_chunk_ids, ks=(1, 3, 5, 10)):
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
        rows.append(row)
    evaluated = [r for r in rows if r['retrieval_evaluated']]
    metric_keys = [f'{name}@{k}' for k in ks
                   for name in ('anchor_hit', 'evidence_group_coverage', 'all_evidence_groups_hit')]
    metric_keys.append('reciprocal_rank_at_10')
    aggregate = {key: sum(r[key] for r in evaluated) / len(evaluated) if evaluated else None for key in metric_keys}
    return {'evaluated_questions': len(evaluated), 'behavior_only_questions': len(rows) - len(evaluated),
            'metrics': aggregate, 'per_question': rows, 'judgments': 'non-exhaustive positive anchors',
            'answer_quality_evaluated': False}
