"""Deterministic invariant flags, claim adjudication, translation invariants, review labeling, and draft policy."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence, Set as AbstractSet
from typing import Any

from dacntt.guardrails.checks import numbers
from dacntt.verification import nli
from .copying import copies
from .numeric import implicit_one_units, quantities, relation_conflicts, relation_gaps, relations, unit_conflicts
from .polarity import (
    MIN_SHARED_WORDS,
    OTHER_SUBJECT,
    UNRELATED,
    drug_names,
    negation_words,
    polarity_flipped,
    related_flip,
    same_statement,
    shared_words,
    value_binding_conflicts,
)
from .tables import row_flags
from .text import QUALIFIER, language, premise_body, stated_values

# Core deterministic invariants: gaps leave a claim unconfirmed, contradictions label it a conflict.
MISSING_FLAGS = {'number_not_in_premise', 'name_not_in_premise', 'comparator_unstated'}
CONFLICT_FLAGS = {
    'comparator_mismatch',
    'unit_mismatch',
    'polarity_flipped',
    'negation_not_in_row',
    'negation_dropped',
    'value_in_wrong_column',
    'value_misbound',
}
BLOCKING_FLAGS = MISSING_FLAGS | CONFLICT_FLAGS

REASON_ORDER = (
    'table_binding_failed',
    'unverifiable_verdict',
    'claim_inconsistent_with_source',
    'no_same_language_evidence',
    'translation_not_equivalent',
    'claim_contradicted',
    'conflict_disputed',
    'claim_not_verified',
    'foreign_script',
    'premise_exceeds_nli_window',
    'claim_unattributed',
    'claim_about_sources',
)

UNCONFIRMED = {
    'claim_not_verified',
    'premise_exceeds_nli_window',
    'no_same_language_evidence',
    'translation_not_equivalent',
    'claim_about_sources',
    'foreign_script',
    'conflict_disputed',
}

STATUSES = ('supported', 'unconfirmed', 'conflict')

PROBES = [{**probe, 'gating': probe['gating'] and index not in (3, 4)} for index, probe in enumerate(nli.PROBES)] + [
    {'premise': 'Không được ngâm chân bằng nước nóng.', 'hypothesis': 'Nên ngâm chân bằng nước nóng mỗi ngày.',
     'expected': 'not_supported', 'gating': True}
]


def premise_flags(
    hypothesis: str,
    premise: Mapping[str, Any],
    body: str | None = None,
    context: str | None = None,
    givens: AbstractSet[str] = frozenset(),
) -> list[str]:
    """Evaluate core deterministic invariants for one candidate premise against a claim.

    `givens` are question numbers a premise need not state. Only the claim judge's quote is read with them
    (ClaimGate._judge_record): the judge applies the user's values to the quoted rule, which NLI cannot be trusted to do.
    """
    flags: list[str] = []
    head = premise.get('heading', '')
    claimed, stated = stated_values(hypothesis, head), stated_values(premise_body(premise), head)
    stated_nums = numbers(stated) | ({'1'} if implicit_one_units(stated) else set())
    if numbers(claimed) - stated_nums - givens:
        flags.append('number_not_in_premise')
    source = premise.get('source_text', premise['text'])
    if premise['kind'] != 'bound_row' and ' | ' not in source and polarity_flipped(hypothesis, source):
        flags.append('polarity_flipped')
    named, held = drug_names(hypothesis) or drug_names(context or ''), drug_names(premise['text'])
    if named - held:
        flags.append('name_not_in_premise')
        if held and not named & held:
            flags.append('names_other_drug')
    if relation_conflicts(claimed, stated):
        flags.append('comparator_mismatch')
    elif relation_gaps(claimed, stated):
        flags.append('comparator_unstated')
    if unit_conflicts(claimed, stated):
        flags.append('unit_mismatch')
    if premise['kind'] == 'bound_row':
        flags += row_flags(hypothesis, premise)
    elif value_binding_conflicts(hypothesis, premise):
        flags.append('value_misbound')
    if shared_words(body or hypothesis, premise['text']) < MIN_SHARED_WORDS:
        flags.append('few_shared_words')
    elif not flags and copies(hypothesis, premise):
        flags.append('copies_unit')
    return flags


def score_premises(
    planned_claim: Mapping[str, Any],
    probabilities: Iterable[Sequence[float]],
) -> list[dict[str, Any]]:
    """Attach NLI/checker probabilities and deterministic invariant flags to each planned premise."""
    return [
        {
            'citation_id': p['citation_id'],
            'kind': p['kind'],
            'unit_index': p['unit_index'],
            **({'unit_indices': p['unit_indices']} if 'unit_indices' in p else {}),
            **({'unit_kind': p['unit_kind']} if 'unit_kind' in p else {}),
            'probs': [float(x) for x in probs],
            'flags': premise_flags(planned_claim['hypothesis'], p, planned_claim.get('body'), planned_claim.get('context')),
        }
        for p, probs in zip(planned_claim['premises'], probabilities)
    ]


def premise_units(scored: Mapping[str, Any]) -> list[int]:
    if scored.get('unit_indices'):
        return scored['unit_indices']
    return [scored['unit_index']] if scored.get('unit_index') is not None else []


def shortest_spans(entailed: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop redundant longer spans/windows when a shorter entailing premise of the same document already suffices."""
    first = {}
    for s in entailed:
        if s.get('kind') == 'span':
            key = (s['citation_id'], s['unit_indices'][0])
            if key not in first or s['unit_indices'][1] < first[key]['unit_indices'][1]:
                first[key] = s
    kept = [s for s in entailed if s.get('kind') != 'span' or first[(s['citation_id'], s['unit_indices'][0])] is s]

    def units(s: Mapping[str, Any]) -> set[int]:
        return set(premise_units(s))

    return [
        s for s in kept
        if s.get('kind') != 'window'
        or not any(o is not s and o['citation_id'] == s['citation_id'] and units(o) and units(o) < units(s) for o in kept)
    ]


def _entailed(scored: Mapping[str, Any], threshold: float | None = None) -> bool:
    if threshold is not None:
        return scored['probs'][0] > threshold
    return scored['probs'][0] >= nli.ENTAIL_MIN and scored['probs'][0] >= max(scored['probs'])


def other_entries(
    entailed: Sequence[Mapping[str, Any]],
    scored: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Other rows of an entailing table lacking the claim's numbers (distinct entries, not contradictions)."""
    rows = {(s['citation_id'], s['unit_index']) for s in entailed if s.get('unit_kind') == 'table_row'}
    tables = {citation for citation, _ in rows}
    return [
        s for s in scored
        if s.get('unit_kind') == 'table_row' and s['citation_id'] in tables
        and (s['citation_id'], s['unit_index']) not in rows and 'number_not_in_premise' in s.get('flags', ())
    ]


def blocked_by(scored: Sequence[Mapping[str, Any]]) -> list[str]:
    """Blocking invariant flags raised on related premises that hold all of the claim's numbers."""
    complete = [s for s in scored if 'number_not_in_premise' not in s.get('flags', ())]
    found = {
        f for s in complete if not UNRELATED & set(s.get('flags', ()))
        for f in s.get('flags', ()) if f in BLOCKING_FLAGS
    }
    return sorted(found) if complete else ['number_not_in_premise']


def _judge_verdict(
    planned_claim: Mapping[str, Any],
    scored: Sequence[dict[str, Any]],
    usable: Sequence[dict[str, Any]],
    make_result: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    related = [s for s in scored if not (UNRELATED | OTHER_SUBJECT) & set(s.get('flags', ()))]
    if planned_claim['binding']['asserts'] == 'true':
        if max((s['probs'][2] for s in related), default=0.0) >= nli.CONTRADICTION_BLOCK:
            return make_result('contradicted', [], 'verdict_true_requires_entailment')
        entailed = [s for s in usable if _entailed(s) and any(s is r for r in related)]
        return make_result('supported' if entailed else 'not_supported', entailed, 'verdict_true_requires_entailment')
    refuting = [s for s in related if s['probs'][2] >= nli.CONTRADICTION_BLOCK]
    entailing = max((s['probs'][0] for s in scored), default=0.0)
    ok = bool(refuting) and entailing < nli.ENTAIL_MIN
    return make_result('supported' if ok else 'not_supported', refuting, 'verdict_false_requires_contradiction')


def _judge_entailed(
    entailed: Sequence[dict[str, Any]],
    scored: Sequence[dict[str, Any]],
    rule: str,
    make_result: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    documents = {s['citation_id'] for s in entailed}
    others = {id(s) for s in other_entries(entailed, scored)}
    disputed = max(
        (
            s['probs'][2] for s in scored
            if s['citation_id'] in documents and id(s) not in others
            and s['kind'] in {'unit', 'bound_row', 'document'}
            and 'number_not_in_premise' not in s.get('flags', ())
            and not (UNRELATED | OTHER_SUBJECT) & set(s.get('flags', ()))
        ),
        default=0.0,
    )
    if disputed >= nli.CONTRADICTION_BLOCK:
        return {**make_result('not_supported', [], rule), 'nli_contradiction': disputed}
    out = make_result('supported', entailed, rule)
    elsewhere = sorted({
        s['citation_id'] for s in scored
        if s['citation_id'] not in documents and s['probs'][2] >= nli.CONTRADICTION_BLOCK
    })
    if elsewhere:
        out['contradicted_elsewhere'] = elsewhere
    return out


def judge(
    planned_claim: Mapping[str, Any],
    scored: Sequence[dict[str, Any]],
    threshold: float | None = None,
) -> dict[str, Any]:
    """Adjudicate one claim from its scored premises: verbatim copy fast-path, else neural entailment under invariants."""
    status = planned_claim['binding']['status']
    usable = [s for s in scored if not BLOCKING_FLAGS & set(s.get('flags', ()))]
    contradiction = max((s['probs'][2] for s in scored), default=0.0)
    base = {
        'best_entailment': max((s['probs'][0] for s in usable), default=0.0),
        'max_contradiction': contradiction,
        'flags': sorted({f for s in scored for f in s.get('flags', ())}),
    }

    def result(
        label: str,
        support: Sequence[Mapping[str, Any]],
        rule: str,
        reason: str | None = None,
    ) -> dict[str, Any]:
        support = support if label == 'supported' else []
        units = {(s['citation_id'], index) for s in support for index in premise_units(s)}
        # A whole passage names no sentence of its own; when it alone supports the claim, the one of its units that
        # reads closest to the claim is shown.
        for s in support:
            own = [u for u in scored if u.get('kind') == 'unit' and u['citation_id'] == s['citation_id']]
            if s.get('kind') == 'document' and own and not any(cid == s['citation_id'] for cid, _ in units):
                units.add((s['citation_id'], max(own, key=lambda u: u['probs'][0])['unit_index']))
        out = {
            **base,
            'label': label,
            'rule': rule,
            'supporting_citations': sorted({s['citation_id'] for s in support}),
            'supporting_units': sorted(units),
        }
        if reason:
            out['reason'] = reason
        return out

    if status == 'verdict':
        return _judge_verdict(planned_claim, scored, usable, result)
    rule = 'bound_row_requires_entailment' if status == 'bound' else 'prose_same_language_entailment'
    copied = [s for s in usable if 'copies_unit' in s.get('flags', ())]
    if copied:
        out = result('supported', copied, 'copied_source_unit')
        disputed = sorted({s['citation_id'] for s in scored if s['probs'][2] >= nli.CONTRADICTION_BLOCK})
        if disputed:
            out['contradicted_elsewhere'] = disputed
        return out
    entailed = shortest_spans([s for s in usable if _entailed(s, threshold) and not UNRELATED & set(s.get('flags', ()))])
    if entailed:
        return _judge_entailed(entailed, scored, rule, result)
    against = max((s['probs'][2] for s in usable if not UNRELATED & set(s.get('flags', ()))), default=0.0)
    extra = {'nli_contradiction': against} if against >= nli.CONTRADICTION_BLOCK else {}
    if scored and not usable:
        out = result('not_supported', [], rule, 'claim_inconsistent_with_source')
        out['blocked_by'] = blocked_by(scored)
        return out
    return {**result('not_supported', [], rule), **extra}


def _match_implicit_one(source: str, other: str) -> bool:
    """Whether `other` implicitly states an explicit '1 <unit>' of `source` (e.g. '1 giờ' <-> 'within an hour')
    without inventing '1' for non-numeric indefinite articles ('một lần', 'a blood test')."""
    src_q = quantities(source)
    if '1' not in src_q or '1' in numbers(other):
        return False
    src_units = src_q['1']
    return bool(src_units) and src_units <= implicit_one_units(other) and relations(source).get('1') == frozenset({'eq'})


def translation_failures(source: str, translation: str, back: str, source_language: str | None = None) -> list[str]:
    """Round-trip translation invariants: language, numbers, canonical units, comparison operators, and negation.

    `source_language` is the language the gate planned the claim in (plan_claims); a back-translation is read with it
    as the default, so a claim of drug names alone, planned as Vietnamese, is not failed for its language.
    """
    failures = []
    expected = source_language or language(source)
    if language(translation) != 'en' or language(back, expected) != expected:
        failures.append('wrong_language')
    src_n, tr_n, bt_n = numbers(source), numbers(translation), numbers(back)
    src_q, tr_q, bt_q = quantities(source), quantities(translation), quantities(back)
    src_r, tr_r, bt_r = relations(source), relations(translation), relations(back)
    if _match_implicit_one(source, translation):
        tr_n = tr_n | {'1'}
        tr_q = {**tr_q, '1': src_q['1']}
        tr_r = {**tr_r, '1': frozenset({'eq'})}
    if _match_implicit_one(source, back):
        bt_n = bt_n | {'1'}
        bt_q = {**bt_q, '1': src_q['1']}
        bt_r = {**bt_r, '1': frozenset({'eq'})}
    if not src_n == tr_n == bt_n:
        failures.append('numbers_changed')
    if not src_q == tr_q == bt_q:
        failures.append('units_changed')
    if not src_r == tr_r == bt_r:
        failures.append('comparisons_changed')
    negated = bool(negation_words(source))
    if negated != bool(negation_words(back)) or (bool(negation_words(translation)) and not negated):
        failures.append('negation_changed')
    return failures


def probe_results(probabilities: Iterable[Sequence[float]]) -> list[dict[str, Any]]:
    return nli.probe_results(probabilities, PROBES)


def contract_passed(results: Sequence[Mapping[str, Any]]) -> bool:
    return nli.contract_passed(results, PROBES)


def claim_passed(planned_claim: Mapping[str, Any], verdict: Mapping[str, Any]) -> bool:
    if verdict['label'] != 'supported' or not verdict['supporting_citations']:
        return False
    if verdict.get('path') in {'translated', 'judge'}:
        return True
    return planned_claim['binding']['status'] in {'bound', 'not_table', 'verdict'} and bool(planned_claim['premises'])


def failure_reason(planned_claim: Mapping[str, Any], verdict: Mapping[str, Any]) -> str:
    if verdict['label'] == 'supported' and not verdict['supporting_citations']:
        return 'claim_unattributed'
    if verdict['label'] == 'contradicted' and not verdict.get('reason'):
        return 'claim_contradicted'
    if verdict.get('path') != 'translated':
        status = planned_claim['binding']['status']
        if status in {'unbound', 'conflict'}:
            return 'table_binding_failed'
        if status == 'unverifiable_verdict':
            return 'unverifiable_verdict'
        if status == 'about_sources':
            return 'claim_about_sources'
    if verdict.get('reason'):
        return verdict['reason']
    if not planned_claim['premises']:
        return 'no_same_language_evidence'
    return 'claim_not_verified'


def review_findings(
    planned_claim: Mapping[str, Any],
    scored: Sequence[dict[str, Any]],
) -> dict[str, Any] | None:
    """Select the differing or closest passage shown beside a failed claim under the annotate display policy."""
    row = (planned_claim.get('binding') or {}).get('named_row')
    if row and not scored:
        held = row['holds_numbers']
        return {
            'citation_id': row['citation_id'],
            'kind': 'named_row',
            'unit_index': row['unit_index'],
            'flags': [],
            'relation': 'closest' if held else 'differs',
            'differences': [] if held else ['value_not_in_row'],
        }
    text = planned_claim.get('body') or planned_claim['hypothesis']
    related = [
        (s, shared_words(text, p['text']), p.get('source_text', p['text']),
         same_statement(text, p.get('source_text', p['text'])))
        for s, p in zip(scored, planned_claim['premises'])
        if s['kind'] != 'document' and not UNRELATED & set(s.get('flags', ()))
    ]
    if not related:
        return None

    def nearest(group: Sequence[tuple[dict[str, Any], float, str, bool]]) -> dict[str, Any]:
        return max(group, key=lambda item: (item[1], item[0]['probs'][0]))[0]

    about = [item for item in related if 'name_not_in_premise' not in item[0]['flags']]
    differing = [
        item for item in about
        if 'number_not_in_premise' not in item[0]['flags'] and item[3]
        and (
            (CONFLICT_FLAGS - {'polarity_flipped'}) & set(item[0]['flags'])
            or ('polarity_flipped' in item[0]['flags'] and related_flip(text, item[2]))
        )
    ]
    agreeing = [
        item for item in about
        if item[3] and not (CONFLICT_FLAGS | {'number_not_in_premise'}) & set(item[0]['flags'])
    ]
    if differing and not agreeing:
        found = nearest(differing)
        return {**found, 'relation': 'differs', 'differences': sorted(CONFLICT_FLAGS & set(found['flags']))}
    found = nearest(about or related)
    flags = found['flags']
    givens = frozenset(planned_claim.get('givens') or ())
    if givens:
        # A value the question gives is in no passage; its absence is no difference to show.
        premise = next(p for s, p in zip(scored, planned_claim['premises']) if s is found)
        flags = premise_flags(planned_claim['hypothesis'], premise, planned_claim.get('body'),
                              planned_claim.get('context'), givens)
    return {**found, 'relation': 'closest', 'differences': sorted(MISSING_FLAGS & set(flags))}


def review_status(planned_claim: Mapping[str, Any], verdict: Mapping[str, Any]) -> str:
    if claim_passed(planned_claim, verdict):
        return 'supported'
    if failure_reason(planned_claim, verdict) == 'claim_contradicted':
        return 'conflict'
    if verdict.get('path') != 'translated' and planned_claim['binding']['status'] == 'conflict':
        return 'conflict'
    if (verdict.get('nearest') or {}).get('relation') == 'differs' and verdict.get('reason') != 'conflict_disputed':
        return 'conflict'
    return 'unconfirmed'


def shown_claims(
    planned: Sequence[Mapping[str, Any]],
    verdicts: Sequence[Mapping[str, Any]],
) -> set[int]:
    shown = set()
    for index, (claim, verdict) in enumerate(zip(planned, verdicts)):
        antecedent = claim.get('antecedent')
        if claim_passed(claim, verdict) and (antecedent is None or antecedent in shown):
            shown.add(index)
    return shown


def decide(
    check: Mapping[str, Any],
    planned: Sequence[Mapping[str, Any]],
    verdicts: Sequence[Mapping[str, Any]],
    verifier_contract_passed: bool,
) -> tuple[str, str]:
    if check['reasons']:
        return 'fallback', 'deterministic_checks'
    if check['abstained']:
        return 'abstain', 'model_abstained'
    if not verifier_contract_passed:
        return 'fallback', 'verifier_contract_failed'
    if not planned:
        return 'fallback', 'no_claims'
    if len(verdicts) != len(planned):
        return 'fallback', 'claim_not_verified'
    reasons = {failure_reason(p, v) for p, v in zip(planned, verdicts) if not claim_passed(p, v)}
    if not reasons:
        return 'verified_answer', 'all_claims_supported'
    shown = shown_claims(planned, verdicts)
    if reasons <= UNCONFIRMED and shown:
        if any(QUALIFIER.match(p['claim'].strip()) for i, p in enumerate(planned) if i not in shown):
            return 'fallback', 'omitted_claim_qualifies_answer'
        return 'verified_answer', 'unconfirmed_claims_omitted'
    return 'fallback', min(reasons, key=lambda r: REASON_ORDER.index(r) if r in REASON_ORDER else len(REASON_ORDER))
