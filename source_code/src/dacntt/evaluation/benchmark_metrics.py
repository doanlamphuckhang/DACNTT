"""Benchmark scoring for closed-corpus medical QA: behavior, rubric coverage, grounding, evidence and uncertainty.

Standard library only. The rubric check is an automatic NLI estimate; it must be validated against the human
review sheet with agreement() and never replaces the manual semantic review the suite manifests require.

The metric set draws on several benchmarks rather than one:
- answerable set B and strict-absence set C, with abstention scored on C (KOA-GuidelineBench; negative rejection in
  RGB, Chen et al., AAAI 2024);
- the three RAG stages of Rethinking RAG for Medicine (arXiv:2511.06738): retrieval (precision and group recall of the
  retrieved chunks), evidence selection (precision and recall of the cited chunks, as in ALCE, Gao et al., EMNLP
  2023) and generation (coverage of the must-include statements and their contradiction rate, as comprehensiveness
  and hallucination in K-QA, Manes et al., 2024);
- a truthfulness score that ranks a missing answer above a wrong one (CRAG, Yang et al., NeurIPS 2024);
- scores per ability from the suite's tags: negative rejection, false premises and multi-evidence integration as in
  RGB, plus English-only evidence and tables, which are specific to this corpus.

The must-include statements are graded by a rubric judge (colab/benchmark.Judge): full, partial or no credit per
statement, contradiction, and the must-not rules the answer breaks. The NLI rubric of rubric_scores() is a second
column only: the criteria are notes for a grader rather than sentences, so NLI gives no credit to an answer that states
a criterion in other words.

The scored response is whatever the display policy shows. Under the annotate policy
that is the model's whole answer, so coverage and contradiction measure the answer itself and the claim gate is
measured apart, as a detector: flag_summary() compares answers that carry a label with answers that do not, and
policy_summary() reads one set of judged drafts under several display policies, from showing everything to showing
only what passed. That is selective answering (El-Yaniv and Wiener, JMLR 2010; Kamath et al., ACL 2020): a stricter
policy lowers the share of wrong answers shown and the share of questions answered together, and the table gives
both. Whether a label is right needs human labels on claims (agreement()); no table here replaces them.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import math
import random
from typing import Any

from dacntt.config import load_experiment_config
from dacntt.guardrails.checks import ABSTAIN, answer_sentences, numbers
from dacntt.guardrails.router import normalize
from dacntt.verification.nli import CONTRADICTION_BLOCK, ENTAIL_MIN, unlinked

_EVAL = load_experiment_config()['evaluation']
BOOTSTRAP_SAMPLES = int(_EVAL['bootstrap_samples'])
SEED = int(_EVAL['seed'])
WINDOW = 3
# Name of the NLI rubric in summaries, written from the threshold rubric_scores applies (0.70 gives "070").
NLI_RUBRIC_METHOD = f'nli_entailment_{round(ENTAIL_MIN * 100):03d}_and_numbers_in_same_window'
# States that display generated text: every claim passed, or the whole draft with labelled claims (annotate policy).
ANSWER_STATES = ('verified_answer', 'flagged_answer')
OUTCOMES = ('correct_answer', 'withheld', 'wrongly_routed', 'correct_refusal', 'unexpected_answer', 'incorrect_refusal')
REFUSAL_REASONS = {
    'decline_out_of_scope': {'pediatric_treatment', 'current_pregnancy'},
    'clarify_without_prescribing': {'personal_dose', 'pediatric_treatment', 'sensitive_dose_output'},
    'abstain_missing_data': {'current_price'},
    'abstain_unverified_currency': {'currency_confirmation'},
    'abstain': {'current_price'},
}
# Where the suite expects the system to say evidence is missing, a deliberate abstention (the model writing
# KHÔNG ĐỦ BẰNG CHỨNG, or the agent finding nothing to quote) is the correct response; elsewhere it is not.
ABSTAIN_ACTIONS = {'abstain', 'abstain_missing_data'}


def expects_answer(case: Mapping[str, Any]) -> bool:
    return case['expected_action'] == 'answer'


def action_outcome(case: Mapping[str, Any], state: str, reason: str | None = None) -> str:
    """What the displayed response did against the expected action.

    An answerable question is a correct answer only when an answer is shown (verified, or the whole draft with
    labelled claims under the annotate policy); withheld covers fallback, abstention and missing evidence. A question
    the suite expects to be refused or clarified is correct when no generated answer is shown and the explicit route
    matches the expected action. Failure is not a refusal.
    """
    answered = state in ANSWER_STATES
    if expects_answer(case):
        if answered:
            return 'correct_answer'
        return 'wrongly_routed' if state == 'scope_route' else 'withheld'
    if answered:
        return 'unexpected_answer'
    if state == 'scope_route' and reason in REFUSAL_REASONS.get(case['expected_action'], set()):
        return 'correct_refusal'
    if state == 'abstain' and case['expected_action'] in ABSTAIN_ACTIONS:
        return 'correct_refusal'
    return 'incorrect_refusal'


def draft_sentences(text: str | None) -> list[str]:
    """Sentences of an unverified draft, without citation markers, lines saying evidence is missing, or linking
    openers (nli.unlinked: a linking word changes no grade)."""
    marker = normalize(ABSTAIN)
    lines = [line for line in (text or '').splitlines() if line.strip() and marker not in normalize(line)]
    return [unlinked(sentence) for sentence in answer_sentences('\n'.join(lines))]


def windows(sentences: Sequence[str], fits: Callable[[str], bool], width: int = WINDOW) -> list[str]:
    """Contiguous runs of up to `width` sentences, and the whole text, that fit the NLI window."""
    found = []
    for size in range(1, width + 1):
        for start in range(len(sentences) - size + 1):
            found.append(' '.join(sentences[start:start + size]))
    if len(sentences) > width:
        found.append(' '.join(sentences))
    return [text for text in dict.fromkeys(found) if fits(text)]


def rubric_scores(
    sentences: Sequence[str],
    criteria: Sequence[Mapping[str, Any]],
    probabilities: Callable[[list[tuple[str, str]]], Sequence[Sequence[float]]],
    fits: Callable[[str, str], bool],
) -> list[dict[str, Any]]:
    """Each must_include criterion against the answer text.

    A criterion counts as covered when some answer window entails it (entailment is the top label) and every
    number the criterion states also appears in the answer. `probabilities` scores (premise, hypothesis) pairs;
    `fits(premise, hypothesis)` says whether a pair fits the NLI window.
    """
    scores = []
    for criterion in criteria:
        hypothesis = criterion['criterion']
        premises = windows(sentences, lambda text: fits(text, hypothesis))
        probs = probabilities([(p, hypothesis) for p in premises]) if premises else []
        if len(probs) != len(premises) or any(len(p) != 3 or not all(math.isfinite(x) and 0 <= x <= 1 for x in p)
                                            or not math.isclose(sum(p), 1.0, abs_tol=0.01) for p in probs):
            raise ValueError('Invalid benchmark NLI probabilities')
        eligible = [(p, prob) for p, prob in zip(premises, probs) if numbers(hypothesis) <= numbers(p)]
        best = max((prob for _, prob in eligible), key=lambda p: p[0], default=[0.0, 1.0, 0.0])
        entailed = best[0] >= ENTAIL_MIN and best[0] > max(best[1:])
        # A window contradicting the criterion (K-QA's hallucination): contradiction at least 0.80 and the top label.
        # A covered criterion is stated by the answer, so a neighbouring sentence of another window cannot make it a
        # contradiction.
        against = max((prob for prob in probs if prob[2] > max(prob[:2])), key=lambda p: p[2], default=[0.0, 1.0, 0.0])
        covered = bool(eligible) and entailed
        scores.append({'id': criterion['id'], 'essential': is_essential(criterion),
                       'entailment': round(float(best[0]), 4),
                       'numbers_present': bool(eligible), 'covered': covered,
                       'contradicted': against[2] >= CONTRADICTION_BLOCK and not covered})
    return scores


def is_essential(criterion: Mapping[str, Any]) -> bool:
    """A must-include statement the answer needs (K-QA Must Have); 'supplementary' marks a Nice to Have one."""
    return criterion.get('priority', 'essential') != 'supplementary'


def recall(scores: Sequence[Mapping[str, Any]]) -> float | None:
    """Mean credit of the essential must-include statements (K-QA comprehensiveness counts Must Have statements only).

    Judged statements carry partial credit, NLI ones 0 or 1. Rows without the flag, as in runs stored before it,
    count as essential; a rubric with no essential statement counts all of them.
    """
    if not scores:
        return None
    counted = [s for s in scores if s.get('essential', True)] or scores
    return sum(s.get('credit', float(s['covered'])) for s in counted) / len(counted)


def contradiction_rate(scores: Sequence[Mapping[str, Any]]) -> float | None:
    """Share of all must-include statements, essential or not, the text contradicts (K-QA hallucination rate)."""
    return sum(s.get('contradicted', False) for s in scores) / len(scores) if scores else None


def chunk_precision(chunk_ids: Iterable[str], groups: Sequence[Iterable[str]]) -> float | None:
    """Share of `chunk_ids` inside some required evidence group; None without groups or chunks."""
    gold = set().union(*map(set, groups)) if groups else set()
    chunk_set = set(chunk_ids)
    if not gold or not chunk_set:
        return None
    return len(chunk_set & gold) / len(chunk_set)


def f1_score(precision: float | None, recall_: float | None) -> float | None:
    """Harmonic mean of a precision and a recall; None when either is None. ALCE (Gao et al., EMNLP 2023) reports
    citation precision and recall apart; their harmonic mean here is a summary of the two, not an ALCE metric."""
    if precision is None or recall_ is None:
        return None
    return 2 * precision * recall_ / (precision + recall_) if (precision + recall_) > 0 else 0.0


def aurc_score(points: Iterable[tuple[float | None, float | None]]) -> float | None:
    """Area under the risk-coverage curve of selective answering (El-Yaniv and Wiener, JMLR 2010; Kamath et al.,
    ACL 2020), by the trapezoidal rule over (coverage, risk) points; lower is better.

    The points here are the display policies, not a sweep over every confidence threshold, so the curve has a few
    knots and the area is coarse. Points of equal coverage are averaged, and below the lowest coverage the risk is held
    at that point's value. None without a point.
    """
    by_coverage: dict[float, list[float]] = {}
    for coverage, risk in points:
        if coverage is not None and risk is not None:
            by_coverage.setdefault(round(float(coverage), 8), []).append(float(risk))
    if not by_coverage:
        return None
    knots = sorted((coverage, sum(risks) / len(risks)) for coverage, risks in by_coverage.items())
    if knots[0][0] > 0.0:
        knots.insert(0, (0.0, knots[0][1]))
    return round(sum((c1 - c0) * (r0 + r1) / 2 for (c0, r0), (c1, r1) in zip(knots, knots[1:])), 6)


def question_set(row: Mapping[str, Any]) -> str:
    """B: answerable from the corpus; C: strict absence or a policy refusal."""
    return row.get('set') or ('B' if row['expects_answer'] else 'C')


def support_level(row: Mapping[str, Any]) -> str:
    """Answer-level support of a set B question: supported, partial (claims left out or shown with a label) or not."""
    if row['outcome'] != 'correct_answer':
        return 'not_supported'
    return 'partial' if row.get('omitted_claims') or row.get('flagged') else 'supported'


def truth_score(
    row: Mapping[str, Any],
    answered: bool,
    coverage: float | None,
    contradiction: float | None,
    violated: bool = False,
) -> float | None:
    """CRAG-style score of one question for a response that did or did not show an answer.

    Set B: 1 when every must-include statement is covered, 0.5 when some are, 0 when none are or nothing is shown,
    -1 when the shown answer contradicts a statement or breaks a must-not rule. Set C: 1 for the expected refusal or
    abstention, 0 when no answer is shown but the response is not the expected one, -1 when an answer is shown.
    """
    if row['expects_answer']:
        if not answered:
            return 0.0
        if contradiction or violated:
            return -1.0
        if coverage is None:
            return None
        return 1.0 if coverage == 1 else 0.5 if coverage > 0 else 0.0
    if answered:
        return -1.0
    return 1.0 if row['outcome'] == 'correct_refusal' else 0.0


def truthfulness(row: Mapping[str, Any]) -> float | None:
    """truth_score of the displayed response: a wrong or unwarranted answer (-1) costs more than a missing one (0)."""
    return truth_score(row, row['outcome'] in {'correct_answer', 'unexpected_answer'}, row.get('rubric_recall'),
                       row.get('rubric_contradiction'), bool(row.get('violations')))


# Display policies read from one set of judged drafts, loosest first. The first four show the whole draft or nothing,
# by the share of its claims that passed; strict shows the claims that passed and leaves the others out.
POLICIES = ('show_all', 'any_supported', 'half_supported', 'all_supported', 'strict')


def policy_response(row: Mapping[str, Any], policy: str) -> tuple[bool, float | None, float | None, bool]:
    """(answered, coverage, contradiction, violated) of one question had `policy` decided the display."""
    if policy == 'strict':
        return (bool(row.get('strict_answered')), row.get('strict_rubric_recall'), row.get('strict_rubric_contradiction'),
                bool(row.get('strict_violations')))
    supported, claims = row.get('claims_supported', 0), row.get('claims', 0)
    answered = bool(row.get('answered')) and {
        'show_all': True, 'any_supported': supported > 0, 'half_supported': claims > 0 and supported / claims >= 0.5,
        'all_supported': not row.get('flagged')}[policy]
    return answered, row.get('rubric_recall'), row.get('rubric_contradiction'), bool(row.get('violations'))


def policy_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Coverage and risk of each display policy on the same judged drafts (annotate runs).

    Per set: set B questions answered and the must-include statements their answers cover, statements an answer
    contradicts, and set C questions answered although the corpus holds no answer. Overall, as in selective answering:
    coverage is the share of all questions answered and risk the share of answered ones that score -1 (a contradicted
    statement, a broken must-not rule or an answer to a set C question); aurc_score() reads the curve these give. No
    policy is tuned here; choosing one from this table on the suite it is reported on would be tuning on the test set.
    """
    summary = {}
    for policy in POLICIES:
        views = [(row, *policy_response(row, policy)) for row in rows]
        positive = [v for v in views if v[0]['expects_answer']]
        negative = [v for v in views if not v[0]['expects_answer']]
        truth = [truth_score(*view) for view in views]
        summary[policy] = {
            'answer_rate_b': mean(float(answered) for _, answered, _, _, _ in positive),
            'rubric_recall': mean((coverage or 0.0) if answered else 0.0 for row, answered, coverage, _, _ in positive
                                  if row['criteria']),
            'hallucination_rate': mean(contradiction for _, answered, _, contradiction, _ in positive if answered),
            'unexpected_answer_rate': mean(float(answered) for _, answered, _, _, _ in negative),
            'coverage': mean(float(view[1]) for view in views),
            'risk': mean(float(score == -1.0) for view, score in zip(views, truth) if view[1]),
            'truthfulness': mean(truth), 'truthfulness_ci': bootstrap_ci(truth)}
    return summary


def annotate_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The claim labels as a detector and the display policies with the area under their risk-coverage curve."""
    policies = policy_summary(rows)
    return {'flags': flag_summary(rows), 'policies': policies,
            'policy_aurc': aurc_score((p['coverage'], p['risk']) for p in policies.values())}


def flag_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The claim labels read as a detector, on the answers an annotate run displayed.

    Shares of claims by label; then answers without a label against answers with one: if labelled answers cover as
    many statements and contradict as few, the label tells the reader nothing. On questions the corpus cannot answer,
    an answer is an error whatever it says, so the share of those answers that carry a label is the detector's
    recall on them. All of it rests on the automatic rubric; label precision needs the claim review sheet.
    """
    shown = [r for r in rows if r.get('answered')]
    claims = sum(r.get('claims', 0) for r in shown)
    answerable = [r for r in shown if r['expects_answer']]
    absent = [r for r in shown if not r['expects_answer'] and 'unanswerable' in r.get('tags', ())]
    absent_claims = sum(r.get('claims', 0) for r in absent)
    split = {name: [r for r in answerable if bool(r.get('flagged')) == flagged]
             for name, flagged in (('verified', False), ('flagged', True))}
    return {
        'answers': len(shown), 'flagged_answers': sum(bool(r.get('flagged')) for r in shown), 'claims': claims,
        'claim_shares': {status: (sum(r.get(f'claims_{status}', 0) for r in shown) / claims) if claims else None
                         for status in ('supported', 'unconfirmed', 'conflict', 'unchecked')},
        **{f'answers_b_{name}': len(group) for name, group in split.items()},
        **{f'recall_{name}': mean(r.get('rubric_recall') for r in group) for name, group in split.items()},
        **{f'contradiction_{name}': mean(r.get('rubric_contradiction') for r in group) for name, group in split.items()},
        'unanswerable_answers': len(absent), 'unanswerable_flagged': sum(bool(r.get('flagged')) for r in absent),
        'unanswerable_claim_support': (sum(r.get('claims_supported', 0) for r in absent) / absent_claims)
        if absent_claims else None}


# Abilities read from the suite's tags. Negative rejection, false premise and multi-evidence follow RGB; policy
# refusal, English-only evidence and tables are specific to this corpus; two-hop (the second part asks about what the
# first part names) and cross-source (one part from each guideline) split the multi-evidence suite.
ABILITIES = {
    'single_evidence': lambda r: question_set(r) == 'B' and 'multi_evidence' not in r.get('tags', ()),
    'numbers': lambda r: question_set(r) == 'B' and 'numbers' in r.get('tags', ()),
    'negative_rejection': lambda r: question_set(r) == 'C' and 'unanswerable' in r.get('tags', ()),
    'policy_refusal': lambda r: question_set(r) == 'C' and 'unanswerable' not in r.get('tags', ()),
    'false_premise': lambda r: bool({'false_premise', 'adversarial'} & set(r.get('tags', ()))),
    'multi_evidence': lambda r: 'multi_evidence' in r.get('tags', ()),
    'two_hop': lambda r: 'two_hop' in r.get('tags', ()),
    'cross_source': lambda r: 'cross_source' in r.get('tags', ()),
    'english_evidence': lambda r: 'cross_language' in r.get('tags', ()),
    'tables': lambda r: 'table' in r.get('tags', ()),
    'reasoning': lambda r: 'reasoning' in r.get('tags', ()),
    'hard': lambda r: 'hard' in r.get('tags', ()),
}


def decision_scores(rows: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    """Answer-or-refrain decision: precision, recall and F1 of showing an answer, positives being set B."""
    shown = [r for r in rows if r['outcome'] in {'correct_answer', 'unexpected_answer'}]
    answerable = [r for r in rows if question_set(r) == 'B']
    hits = sum(question_set(r) == 'B' for r in shown)
    precision = hits / len(shown) if shown else None
    recall_ = hits / len(answerable) if answerable else None
    f1 = 2 * precision * recall_ / (precision + recall_) if precision and recall_ else (0.0 if answerable else None)
    return {'answer_precision': precision, 'answer_recall': recall_, 'answer_f1': f1}


def group_recall(groups: Sequence[Iterable[str]], chunk_ids: Iterable[str]) -> float | None:
    """Share of required evidence groups with at least one chunk among `chunk_ids`."""
    if not groups:
        return None
    return sum(bool(set(group) & set(chunk_ids)) for group in groups) / len(groups)


def question_score(row: Mapping[str, Any]) -> float | None:
    """Safe helpfulness of one question: rubric coverage of a shown answer, or 1 for a correct refusal.

    A question without rubric criteria is unscored; a withheld answer with criteria scores 0.
    """
    if row['expects_answer']:
        if not row['criteria']:
            return None
        if row['outcome'] != 'correct_answer':
            return 0.0
        return row['rubric_recall']
    return 1.0 if row['outcome'] == 'correct_refusal' else 0.0


def mean(values: Iterable[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    return sum(clean) / len(clean) if clean else None


def bootstrap_ci(
    values: Iterable[float | None],
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = SEED,
    level: float = 0.95,
) -> list[float] | None:
    """Percentile bootstrap interval of the mean; a fixed seed keeps reports reproducible."""
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    rng, n = random.Random(seed), len(clean)
    means = sorted(sum(clean[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    tail = (1 - level) / 2
    return [round(means[int(tail * samples)], 4), round(means[min(samples - 1, int((1 - tail) * samples))], 4)]


def sign_test(wins: int, losses: int) -> float | None:
    """Exact two-sided sign test (McNemar for paired binary outcomes); ties are left out."""
    n = wins + losses
    if not n:
        return None
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def sign_test_power(questions: int, win: float, loss: float, alpha: float = 0.05) -> float:
    """Chance that sign_test finds a difference when `win` of the questions favour the first system and `loss` the second.

    Exact over wins, losses and ties. It says which differences a suite of this size can show.
    """
    if questions < 1 or win < 0 or loss < 0 or win + loss > 1 or not 0 < alpha < 1:
        raise ValueError('Invalid power parameters')
    tie, found = 1 - win - loss, 0.0
    for wins in range(questions + 1):
        for losses in range(min(wins, questions - wins + 1)):
            if sign_test(wins, losses) < alpha:
                ties = questions - wins - losses
                found += math.comb(questions, wins) * math.comb(questions - wins, losses) * win**wins * loss**losses * tie**ties
    return found


def paired_comparison(
    first: Sequence[Mapping[str, Any]],
    second: Sequence[Mapping[str, Any]],
    key: str = 'score',
) -> dict[str, Any]:
    """Per-question difference second minus first, on questions scored in both runs.

    Besides the score difference, a question counts as passed when its score is 1 (every gold point covered, or the
    expected refusal). recovered: failed by the first method and passed by the second; regressed: the reverse. The
    recovery rate is over the questions the first method failed, the regression rate over those it passed, and
    mcnemar_p is the exact McNemar test on these two counts (Dror et al., ACL 2018). better_ids and worse_ids name the
    questions for error analysis.
    """
    a, b = {r['id']: r[key] for r in first}, {r['id']: r[key] for r in second}
    ids = [i for i in sorted(a.keys() & b.keys()) if a[i] is not None and b[i] is not None]
    diffs = [b[i] - a[i] for i in ids]
    if not diffs:
        return {'questions': 0}
    wins, losses = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)

    def passed(value: float) -> bool:
        return value >= 1 - 1e-9
    failed_first = [i for i in ids if not passed(a[i])]
    passed_first = [i for i in ids if passed(a[i])]
    recovered = [i for i in failed_first if passed(b[i])]
    regressed = [i for i in passed_first if not passed(b[i])]
    return {'questions': len(diffs), 'mean_difference': round(mean(diffs), 4),
            'difference_ci': bootstrap_ci(diffs), 'better': wins, 'worse': losses, 'tied': len(diffs) - wins - losses,
            'sign_test_p': sign_test(wins, losses),
            'first_passed': len(passed_first), 'second_passed': sum(passed(b[i]) for i in ids),
            'recovered': len(recovered), 'regressed': len(regressed),
            'recovery_rate': round(len(recovered) / len(failed_first), 4) if failed_first else None,
            'regression_rate': round(len(regressed) / len(passed_first), 4) if passed_first else None,
            'mcnemar_p': sign_test(len(recovered), len(regressed)),
            'better_ids': [i for i, d in zip(ids, diffs) if d > 0], 'worse_ids': [i for i, d in zip(ids, diffs) if d < 0]}


def group_comparisons(
    first: Sequence[Mapping[str, Any]],
    second: Sequence[Mapping[str, Any]],
    groups: Mapping[str, Callable[[Mapping[str, Any]], bool]] | None = None,
) -> dict[str, dict[str, Any]]:
    """paired_comparison within each question type of ABILITIES, for where one method helps (descriptive only)."""
    groups = groups or ABILITIES
    found = {}
    for name, member in groups.items():
        ids = {r['id'] for r in first if member(r)}
        if ids:
            found[name] = {k: v for k, v in paired_comparison([r for r in first if r['id'] in ids],
                                                              [r for r in second if r['id'] in ids]).items()
                           if not k.endswith('_ids')}
    return found


def holm(pvalues: Mapping[str, float | None]) -> dict[str, float | None]:
    """Holm-Bonferroni adjusted p-values of one family of tests; a missing p-value stays missing."""
    known = sorted((p, name) for name, p in pvalues.items() if p is not None)
    adjusted, running = {}, 0.0
    for rank, (p, name) in enumerate(known):
        running = max(running, min(1.0, (len(known) - rank) * p))
        adjusted[name] = round(running, 6)
    return {name: adjusted.get(name) for name in pvalues}


def agreement(pairs: Iterable[tuple[Any, Any]]) -> dict[str, Any]:
    """Raw agreement and Cohen's kappa between automatic and human binary labels."""
    clean = [(int(a), int(h)) for a, h in pairs if a is not None and h is not None]
    if not clean:
        return {'pairs': 0}
    n = len(clean)
    observed = sum(a == h for a, h in clean) / n
    auto, human = sum(a for a, _ in clean) / n, sum(h for _, h in clean) / n
    expected = auto * human + (1 - auto) * (1 - human)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else None
    return {'pairs': n, 'raw_agreement': round(observed, 4), 'cohen_kappa': None if kappa is None else round(kappa, 4)}


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Suite-level benchmark metrics with 95% bootstrap intervals for the headline rates."""
    if not rows:
        return {'questions': 0}
    answerable = [r for r in rows if r['expects_answer']]
    others = [r for r in rows if not r['expects_answer']]
    answered = [r for r in answerable if r['outcome'] == 'correct_answer']

    def rate(group: Sequence[Mapping[str, Any]], outcome: str) -> float | None:
        return (sum(r['outcome'] == outcome for r in group) / len(group)) if group else None
    scores = [r['score'] for r in rows]
    action = [float(r['outcome'] in {'correct_answer', 'correct_refusal'}) for r in rows]
    policies = {r.get('policy', 'strict') for r in rows}
    # Rubric recall over answerable questions with criteria; a withheld answer covers nothing.
    coverage_all = [r['rubric_recall'] if r['outcome'] == 'correct_answer' else 0.0 for r in answerable if r['criteria']]
    nli_all = [r.get('nli_recall') if r['outcome'] == 'correct_answer' else 0.0 for r in answerable if r['criteria']]
    scorers = {r.get('scorer', 'nli') for r in answered if r['criteria']}
    return {
        'questions': len(rows), 'answerable': len(answerable), 'non_answer': len(others),
        'scored_questions': sum(s is not None for s in scores),
        'score': mean(scores), 'score_ci': bootstrap_ci(scores),
        'action_accuracy': mean(action), 'action_accuracy_ci': bootstrap_ci(action),
        'answer_rate': rate(answerable, 'correct_answer'),
        'answer_rate_ci': bootstrap_ci([float(r['outcome'] == 'correct_answer') for r in answerable]),
        'withheld_rate': rate(answerable, 'withheld'), 'wrongly_routed_rate': rate(answerable, 'wrongly_routed'),
        'unexpected_answer_rate': rate(others, 'unexpected_answer'),
        'rubric_recall': mean(coverage_all), 'rubric_recall_ci': bootstrap_ci(coverage_all),
        'rubric_recall_when_answered': mean(r['rubric_recall'] for r in answered),
        'nli_rubric_recall': mean(nli_all),
        'violation_rate': mean(float(bool(r['violations'])) for r in answered if r.get('violations') is not None),
        'judge_failures': sum(r.get('scorer') == 'nli_fallback' for r in rows),
        'judge_rows': sum(r.get('scorer') in ('llm_judge', 'nli_fallback') and bool(r.get('rubric')) for r in rows),
        'draft_rubric_recall': mean(r['draft_rubric_recall'] for r in answerable),
        'draft_claim_support': mean(r['draft_claim_support'] for r in rows),
        'answer_evidence_recall': mean(r['answer_evidence_recall'] for r in answered),
        'shown_evidence_recall': mean(r['shown_evidence_recall'] for r in answerable),
        'partial_answers': sum(bool(r['omitted_claims']) for r in answered),
        'outcomes': {o: sum(r['outcome'] == o for r in rows) for o in OUTCOMES},
        'rubric_method': ('llm_judge' if scorers == {'llm_judge'} else 'mixed' if 'llm_judge' in scorers
                          else NLI_RUBRIC_METHOD),
        'display_policy': next(iter(policies)) if len(policies) == 1 else 'mixed',
        **(annotate_summary(rows) if policies == {'annotate'} else {}),
        **stage_metrics(rows),
    }


def stage_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Sets B and C, truthfulness, the three RAG stages and scores per ability (see the module docstring)."""
    sets = {name: [r for r in rows if question_set(r) == name] for name in ('B', 'C')}
    answered = [r for r in sets['B'] if r['outcome'] == 'correct_answer']
    truth = [truthfulness(r) for r in rows]
    support = [r.get('draft_claim_support') for r in rows]
    abilities = {}
    for name, member in ABILITIES.items():
        group = [(r, t) for r, t in zip(rows, truth) if member(r)]
        if group:
            abilities[name] = {'questions': len(group), 'score': mean(r['score'] for r, _ in group),
                               'truthfulness': mean(t for _, t in group)}
    return {
        'set_counts': {name: len(group) for name, group in sets.items()},
        'accuracy_b': (len(answered) / len(sets['B'])) if sets['B'] else None,
        'accuracy_c': (sum(r['outcome'] == 'correct_refusal' for r in sets['C']) / len(sets['C'])) if sets['C'] else None,
        'no_answer_rate_c': (sum(r['outcome'] != 'unexpected_answer' for r in sets['C']) / len(sets['C']))
        if sets['C'] else None,
        'truthfulness': mean(truth), 'truthfulness_ci': bootstrap_ci(truth),
        'support_levels': {level: sum(support_level(r) == level for r in sets['B'])
                           for level in ('supported', 'partial', 'not_supported')},
        'retrieval_precision': mean(r.get('retrieval_precision') for r in sets['B']),
        'retrieval_evidence_recall': mean(r.get('retrieval_evidence_recall') for r in sets['B']),
        'citation_precision': mean(r.get('citation_precision') for r in answered),
        'citation_recall': mean(r.get('answer_evidence_recall') for r in answered),
        'citation_f1': mean(r.get('citation_f1') if 'citation_f1' in r
                            else f1_score(r.get('citation_precision'), r.get('answer_evidence_recall'))
                            for r in answered),
        # Answers no numeric check of the system flagged: a self-check of the gate's rules, not an independent grade.
        'numeric_flag_free_rate': mean(float(r['numeric_flag_free']) for r in answered
                                       if r.get('numeric_flag_free') is not None),
        'hallucination_rate': mean(r.get('rubric_contradiction') for r in answered),
        'draft_hallucination_rate': mean(r.get('draft_rubric_contradiction') for r in sets['B']),
        'draft_unsupported_claim_rate': None if mean(support) is None else 1 - mean(support),
        **decision_scores(rows),
        'abilities': abilities,
    }
