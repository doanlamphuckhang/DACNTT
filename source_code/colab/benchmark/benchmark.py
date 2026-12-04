"""Score displayed QA output against a gold rubric, independently of generator model comparisons."""
from __future__ import annotations

import hashlib
from itertools import combinations
import json
import re
import threading
from typing import Any, Callable, Sequence

from dacntt.config import load_prompts  # noqa: E402
from dacntt.guardrails.checks import answer_sentences  # noqa: E402
from dacntt.evaluation import benchmark_metrics as bm  # noqa: E402
from dacntt.verification import gate  # noqa: E402
from dacntt.verification.nli import unlinked  # noqa: E402
from dacntt.core import parse_object, run_parallel  # noqa: E402
from dacntt.verification import nli  # noqa: E402
from dacntt.verification import pipeline as verify  # noqa: E402

# The scored response is what the display policy shows (the whole answer under annotate); rows carry the claim labels
# and the strict decision on the same draft. A rubric judge grades the must-include statements and the must-not rules,
# a violation counting only with the sentences the judge cites; the NLI rubric is a second column.
VERSION = 'dacntt_bench'
# How many claims of each label the claim review sheet asks a reviewer to judge first.
CLAIM_SAMPLE = 40

# Rubric judge. The criteria of the suites are notes for a grader ("HbA1c <8,5%; glucose lúc đi ngủ 110-200 mg/dL;
# huyết áp <150/90 mmHg", "Giữ đơn vị inch và điều kiện không mang thai"), not sentences an NLI model can compare
# with an answer. The judge reads the criteria as a grader does, with partial credit, after HealthBench-style rubric
# grading. It never sees which method wrote the answer, and it is the generator itself, so its grades are checked on
# gold quotes in B0 and against the human sheet. Each part of a criterion listed with ';' is graded on its own
# (criterion_parts), and the judge reads the name of each source the shown answer cites, as the interface prints it
# beside the claim, for criteria on the source or its year.
JUDGE_VERSION = 'rubric_judge'
JUDGE_TOKENS = 512
GRADES = {'du': 1.0, 'mot_phan': 0.5, 'khong': 0.0, 'mau_thuan': 0.0}
GRADE_NAMES = {'du': 'du', 'đủ': 'du', 'mot_phan': 'mot_phan', 'mot phan': 'mot_phan', 'một phần': 'mot_phan',
               'khong': 'khong', 'không': 'khong', 'mau_thuan': 'mau_thuan', 'mau thuan': 'mau_thuan',
               'mâu thuẫn': 'mau_thuan'}
_BENCHMARK_PROMPTS = load_prompts('benchmark')
JUDGE_SYSTEM = _BENCHMARK_PROMPTS['JUDGE_SYSTEM']
JUDGE_RETRY = _BENCHMARK_PROMPTS['JUDGE_RETRY']


def judge_messages(request: dict[str, Any]) -> list[dict[str, str]]:
    """The judge's prompt: the question, the criteria as Y1.., the must-not rules as C1.., the numbered sentences."""
    criteria = '\n'.join(f'Y{i}: {text}' for i, text in enumerate(request['criteria'], 1))
    forbidden = '\n'.join(f'C{i}: {text}' for i, text in enumerate(request['forbidden'], 1)) or '(không có)'
    answer = '\n'.join(f'[{i}] {text}' for i, text in enumerate(request['sentences'], 1))
    user = (f"CÂU HỎI: {request['question']}\n\nÝ CHUẨN:\n{criteria}\n\nĐIỀU CẤM:\n{forbidden}\n\n"
            f'CÂU TRẢ LỜI:\n{answer}')
    return [{'role': 'system', 'content': JUDGE_SYSTEM}, {'role': 'user', 'content': user}]


def _lines(value: Any, count: int) -> list[int]:
    """Sentence numbers a judgment cites; numbers written as text are read, anything out of range is refused."""
    if not isinstance(value, list):
        raise ValueError('Sentence numbers must be a list')
    found = set()
    for item in value:
        number = int(item) if isinstance(item, str) and item.strip().isdigit() else item
        if not isinstance(number, int) or isinstance(number, bool) or not 1 <= number <= count:
            raise ValueError(f'Sentence number out of range: {item!r}')
        found.add(number)
    return sorted(found)


def parse_judgment(text: str, criteria: int, rules: int, sentences: int) -> dict[str, Any]:
    """Grades of a judge's answer for `criteria` statements, `rules` must-not rules and `sentences` numbered lines."""
    parsed = parse_object(text)
    grades, violations = parsed.get('grades'), parsed.get('violations', [])
    if not isinstance(grades, list) or not isinstance(violations, list):
        raise ValueError('Grades and violations must be lists')
    found = {}
    for item in grades:
        if not isinstance(item, dict):
            raise ValueError('Invalid grade item')
        key = re.sub(r'[\s\[\]]', '', str(item.get('id', ''))).upper()
        grade = GRADE_NAMES.get(str(item.get('grade', '')).strip().casefold())
        if not re.fullmatch(r'Y\d+', key) or not 1 <= int(key[1:]) <= criteria or key in found or grade is None:
            raise ValueError(f'Invalid grade: {item!r}'[:120])
        found[key] = {'grade': grade, 'sentences': _lines(item.get('sentences', []), sentences)}
    if len(found) != criteria:
        raise ValueError('Every criterion needs exactly one grade')
    broken = {}
    for item in violations:
        key, lines = (item, []) if not isinstance(item, dict) else (item.get('id', ''), item.get('sentences', []))
        key = re.sub(r'[\s\[\]]', '', str(key)).upper()
        key = f'C{key}' if key.isdigit() else key
        if not re.fullmatch(r'C\d+', key) or not 1 <= int(key[1:]) <= rules:
            raise ValueError(f'Invalid violation: {item!r}'[:120])
        broken.setdefault(key, set()).update(_lines(lines, sentences))
    return {'grades': found, 'violations': [{'id': k, 'sentences': sorted(v)} for k, v in sorted(broken.items())],
            'sentences': sentences}


class Judge:
    """Rubric grading of one answer by the generator, with reasoning off; results are kept in `store` by content.

    `read_only` asks no model: a judgment missing from the store comes back failed and its request is counted in
    `missing`, so a run can tell whether a judge model must be loaded at all (colab/scoring/judges.py).
    """

    def __init__(self, generator: Any, store: Any = None, read_only: bool = False) -> None:
        self.generator, self.store, self.read_only = generator, store, read_only
        self.calls: list[dict[str, Any]] = []
        self._missing: set[str] = set()
        # One lock per judgment: answers graded in parallel threads can share a judgment (two identical refusals), and
        # it must be asked once, or two decodings of one request would race to store different results.
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    @property
    def missing(self) -> int:
        """Distinct requests a read-only judge found no stored judgment for; identical answers share one."""
        return len(self._missing)

    def identity(self) -> dict[str, Any]:
        model = getattr(self.generator, 'identity', None) or {}
        return {'prompt': JUDGE_VERSION, 'model': {k: model[k] for k in ('repo', 'revision', 'precision', 'engine')
                                                   if k in model}}

    def grade(
        self,
        question: str,
        criteria: Sequence[dict[str, Any]],
        forbidden: Sequence[str],
        sentences: Sequence[str],
    ) -> dict[str, Any]:
        """The judgment of `sentences` on the criteria parts and must-not rules; {'failed': True} after two invalid
        answers. 'parts' gives the criterion of each graded part. A stop request or a resource failure of the
        generator is raised, never graded."""
        parts = criterion_parts(criteria)
        request = {'version': JUDGE_VERSION, 'question': question, 'criteria': [text for _, text in parts],
                   'forbidden': list(forbidden), 'sentences': list(sentences)}
        digest = hashlib.sha256(json.dumps(request, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()
        key = 'judge_' + digest[:40]
        with self._guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            stored = self.store.read(key) if self.store is not None else None
            if stored is not None:
                return stored
            if self.read_only:
                with self._guard:
                    self._missing.add(key)
                return {'failed': True, 'missing': True, 'error': 'not graded yet', 'sentences': len(sentences)}
            result = {**self._ask(request), 'parts': [index for index, _ in parts]}
            if self.store is not None:
                self.store.save(key, result)
            return result

    def _ask(self, request: dict[str, Any]) -> dict[str, Any]:
        messages, error = judge_messages(request), None
        for attempt in range(2):
            if attempt:
                messages = [messages[0], {'role': 'user', 'content': messages[1]['content'] + '\n\n'
                                          + JUDGE_RETRY.format(error=error)}]
            response = self.generator.generate(messages, reasoning='off', max_new_tokens=JUDGE_TOKENS)
            self.calls.append({'stage': 'judge', **{k: v for k, v in response.items()
                                                    if k not in ('raw_answer', 'reasoning_text')}})
            try:
                if not response['complete']:
                    raise ValueError('Judge output was truncated')
                judged = parse_judgment(response['raw_answer'], len(request['criteria']), len(request['forbidden']),
                                        len(request['sentences']))
                return {**judged, 'failed': False, 'retries': attempt}
            except ValueError as failure:
                error = str(failure)[:200]
        return {'failed': True, 'error': error, 'sentences': len(request['sentences'])}


def criterion_parts(criteria: Sequence[dict[str, Any]]) -> list[tuple[int, str]]:
    """(criterion index, text) of each part a criterion lists with ';'.

    Graded whole, such a criterion could earn full credit for its first part alone. Each part is graded on its own, as
    HealthBench grades rubric items.
    """
    return [(index, part.strip()) for index, criterion in enumerate(criteria)
            for part in criterion['criterion'].split(';') if part.strip(' .')]


def judgment_scores(
    judgment: dict[str, Any],
    criteria: Sequence[dict[str, Any]],
    keep: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Rubric rows of a judgment, the shape rubric_scores() gives, with the credit of each statement.

    A criterion's credit is the mean credit of its parts; it is contradicted when a part is, and its grade is the
    grade its parts share, 'mau_thuan' when one is, else 'mot_phan'. A judgment stored without 'parts' graded each
    criterion whole. `keep` holds the numbers of the sentences a stricter display would show (None: all). A part
    keeps its credit when every sentence that states it is kept and half of it when only some are; one the judge tied
    to no sentence is taken to need the whole answer.
    """
    rows, every = [], set(range(1, judgment['sentences'] + 1))
    owners = judgment.get('parts') or list(range(len(criteria)))
    for index, criterion in enumerate(criteria):
        credits, grades, contradicted, sentences = [], [], False, set()
        for number in (k for k, owner in enumerate(owners, 1) if owner == index):
            entry = judgment['grades'][f'Y{number}']
            lines, credit = set(entry['sentences']) or every, GRADES[entry['grade']]
            held = lines if keep is None else lines & keep
            if keep is not None and credit:
                credit = 0.0 if not held else credit if lines <= keep else min(credit, 0.5)
            credits.append(credit)
            grades.append(entry['grade'])
            contradicted = contradicted or (entry['grade'] == 'mau_thuan' and bool(held))
            sentences |= set(entry['sentences'])
        grade = 'mau_thuan' if 'mau_thuan' in grades else grades[0] if len(set(grades)) == 1 else 'mot_phan'
        credit = sum(credits) / len(credits)
        rows.append({'id': criterion['id'], 'essential': bm.is_essential(criterion), 'grade': grade, 'credit': credit,
                     'covered': credit == 1.0,
                     'contradicted': contradicted, 'sentences': sorted(sentences)})
    return rows


def judged_violations(judgment: dict[str, Any], keep: set[int] | None = None) -> int:
    """Must-not rules a judged answer breaks in the sentences `keep` holds (all when None).

    A violation the judge ties to no sentence is not counted: the prompt asks for the sentences, and an untied
    violation may name a rule the answer itself warns against.
    """
    return sum(bool(v['sentences']) and (keep is None or bool(set(v['sentences']) & keep))
               for v in judgment['violations'])


class Scorer:
    """Rubric scoring on an NLI backend exposing count() and probabilities(), as the claim gate uses."""

    def __init__(self, backend: Any) -> None:
        self.backend = backend

    def fits(self, premise: str, hypothesis: str) -> bool:
        return self.backend.count(*gate.nli_pair(premise, hypothesis)) <= nli.MAX_PAIR_TOKENS

    def probabilities(self, pairs: Sequence[tuple[str, str]]) -> list[dict[str, float]]:
        """NLI scores with the gate's input normalization, so rubric and gate read texts alike."""
        return self.backend.probabilities([gate.nli_pair(p, h) for p, h in pairs])

    def rubric(self, sentences: Sequence[str], criteria: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        if not sentences or not criteria:
            return [{'id': c['id'], 'entailment': 0.0, 'numbers_present': False, 'covered': False} for c in criteria]
        return bm.rubric_scores(sentences, criteria, self.probabilities, self.fits)


def claim_status(verdict: dict[str, Any]) -> str:
    """Label of a stored claim verdict; a verdict without one is read from its supported flag."""
    return verdict.get('status') or ('supported' if verdict['label'] == 'supported' else 'unconfirmed')


def source_lines(blocks: Sequence[dict[str, Any]] | None, names: dict[Any, str]) -> list[str]:
    """The source name the interface prints beside each citation of the shown answer, once per cited document."""
    cited = dict.fromkeys(c for b in blocks or [] for s in b['sentences'] for c in s.get('citations', []) if c in names)
    return [f'Nguồn [{cid}]: {names[cid]}' for cid in cited]


# Reasons the system's own checks give a claim, a shown sentence or a strict decision for a wrong number, unit,
# comparator, table cell or polarity.
NUMERIC_FLAGS = {'numbers_not_in_evidence', 'number_not_in_evidence', 'number_not_in_premise', 'number_not_in_source',
                 'unit_mismatch', 'comparator_mismatch', 'value_in_wrong_column', 'value_not_in_row', 'polarity_flipped'}


def numeric_flag_free(
    claims: Sequence[dict[str, Any]] | None,
    sentences: Sequence[dict[str, Any]] | None,
    strict: dict[str, Any] | None,
) -> bool:
    """True when no numeric check of the system flagged the answer. A self-check of the gate's rules, not an
    independent grade of numeric fidelity."""
    reasons = {item.get('reason') for item in [*(claims or []), *(sentences or [])]}
    reasons |= set(((strict or {}).get('failure_counts') or {}))
    return not reasons & NUMERIC_FLAGS


def _usable_judgment(judgment: dict[str, Any] | None) -> bool:
    """True when an LLM judge returned a parsed verdict without error."""
    return judgment is not None and not judgment.get('failed')


def _strict_projection(
    policy: str,
    answered: bool,
    sentences: Sequence[dict[str, Any]],
    shown: Sequence[str],
    strict: dict[str, Any] | None,
    scorer: Any,
    criteria: Sequence[dict[str, Any]],
    nli_rubric: list[dict[str, Any]],
) -> tuple[bool, set[int] | None, list[dict[str, Any]]]:
    """Project an annotate-mode display down to the subset of claims strict mode would show."""
    if policy == 'strict':
        return answered, None, nli_rubric
    passed = {s.get('claim') for s in sentences} & set((strict or {}).get('shown_claims') or ())
    kept = {i for i, s in enumerate(sentences, 1) if s.get('claim') in passed and s.get('claim') is not None}
    strict_answered = answered and (strict or {}).get('state') == 'verified_answer' and bool(kept)
    nli_strict = scorer.rubric([shown[i - 1] for i in sorted(kept)], criteria) if strict_answered else []
    return strict_answered, kept, nli_strict


def _grade_rubrics(
    case: dict[str, Any],
    judge: Any,
    policy: str,
    answered: bool,
    shown: list[str],
    blocks: Sequence[dict[str, Any]] | None,
    source_names: dict[Any, str] | None,
    draft: list[str],
    criteria: Sequence[dict[str, Any]],
    forbidden: Sequence[str],
    nli_rubric: list[dict[str, Any]],
    nli_draft: list[dict[str, Any]],
    strict_answered: bool,
    kept: set[int] | None,
    nli_strict: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], int | None, int | None]:
    """Run optional LLM rubric grading and resolve fallback to NLI rubric scores."""
    judged = judged_draft = None
    if judge is not None and criteria:
        judged = (judge.grade(case['question'], criteria, forbidden, shown + source_lines(blocks, source_names or {}))
                  if answered else None)
        # Under annotate the shown answer is the draft, so it is graded once.
        same = policy == 'annotate' and judged is not None
        judged_draft = judged if same else judge.grade(case['question'], criteria, forbidden, draft) if draft else None
    if _usable_judgment(judged) or (judge is not None and not answered):
        method = 'llm_judge' if judge is not None else 'nli'
    else:
        method = 'nli_fallback' if judge is not None and criteria else 'nli'
    rubric = judgment_scores(judged, criteria) if _usable_judgment(judged) else nli_rubric
    draft_rubric = judgment_scores(judged_draft, criteria) if _usable_judgment(judged_draft) else nli_draft
    strict_rubric = ((judgment_scores(judged, criteria, kept) if _usable_judgment(judged) else nli_strict)
                     if strict_answered else [])
    violations = judged_violations(judged) if _usable_judgment(judged) else None
    strict_violations = judged_violations(judged, kept) if _usable_judgment(judged) and strict_answered else None
    return method, rubric, draft_rubric, strict_rubric, violations, strict_violations


def _evidence_metrics(
    blocks: Sequence[dict[str, Any]] | None,
    quotes: Sequence[dict[str, Any]] | None,
    chunk_of: dict[Any, str],
    groups: Sequence[Any],
    answered: bool,
    retrieved: Sequence[str],
) -> dict[str, Any]:
    """Compute retrieval and citation precision/recall/F1 metrics for one answer."""
    answer_chunks = {chunk_of[c] for b in blocks or [] for s in b['sentences'] for c in s.get('citations', [])
                     if c in chunk_of} if answered else set()
    quote_chunks = {chunk_of[q['citation_id']] for q in quotes or [] if q['citation_id'] in chunk_of}
    cited_precision = bm.chunk_precision(answer_chunks, groups) if answered else None
    cited_recall = bm.group_recall(groups, answer_chunks) if answered else None
    return {
        'retrieval_precision': bm.chunk_precision(retrieved, groups),
        'retrieval_evidence_recall': bm.group_recall(groups, set(retrieved)) if retrieved else None,
        'citation_precision': cited_precision,
        'answer_evidence_recall': cited_recall,
        'citation_f1': bm.f1_score(cited_precision, cited_recall) if answered else None,
        'shown_evidence_recall': bm.group_recall(groups, answer_chunks | quote_chunks),
    }


def _rubric_summary_fields(
    answered: bool,
    raw_answer: str | None,
    strict_answered: bool,
    rubric: list[dict[str, Any]],
    nli_rubric: list[dict[str, Any]],
    draft_rubric: list[dict[str, Any]],
    strict_rubric: list[dict[str, Any]],
    violations: int | None,
    strict_violations: int | None,
) -> dict[str, Any]:
    """Assemble rubric recall, contradiction, and violation fields for shown, draft, and strict views."""
    out = {
        'rubric': rubric,
        'rubric_recall': bm.recall(rubric) if answered else None,
        'rubric_contradiction': bm.contradiction_rate(rubric) if answered else None,
        'violations': violations if answered else None,
        'nli_recall': bm.recall(nli_rubric) if answered else None,
        'nli_contradiction': bm.contradiction_rate(nli_rubric) if answered else None,
        'draft_rubric': draft_rubric,
        'draft_rubric_recall': bm.recall(draft_rubric) if raw_answer else None,
        'draft_rubric_contradiction': bm.contradiction_rate(draft_rubric) if raw_answer else None,
        'strict_answered': strict_answered,
        'strict_rubric_recall': bm.recall(strict_rubric) if strict_answered else None,
        'strict_rubric_contradiction': bm.contradiction_rate(strict_rubric) if strict_answered else None,
        'strict_violations': strict_violations,
    }
    return out


def _claim_summary_fields(
    claims: Sequence[dict[str, Any]],
    labels: list[str],
    sentences: Sequence[dict[str, Any]],
    strict: dict[str, Any] | None,
    answered: bool,
    state: str,
    omitted_claims: int,
    policy: str,
) -> dict[str, Any]:
    """Assemble claim counts, support rate, display flags, and numeric-flag status."""
    counts = {f'claims_{status}': labels.count(status)
              for status in ('supported', 'unconfirmed', 'conflict', 'unchecked')}
    return {
        'draft_claim_support': sum(c['label'] == 'supported' for c in claims) / len(claims) if claims else None,
        'numeric_flag_free': numeric_flag_free(claims, sentences, strict) if answered else None,
        'omitted_claims': omitted_claims,
        'policy': policy,
        'answered': answered,
        'flagged': answered and state == 'flagged_answer',
        'claims': len(labels),
        **counts,
    }


def score_record(
    case: dict[str, Any],
    scorer: Any,
    state: str,
    blocks: Sequence[dict[str, Any]] | None,
    quotes: Sequence[dict[str, Any]] | None,
    claims: Sequence[dict[str, Any]],
    raw_answer: str | None,
    chunk_of: dict[Any, str],
    omitted_claims: int = 0,
    reason: str | None = None,
    retrieved: Sequence[str] = (),
    policy: str = 'strict',
    strict: dict[str, Any] | None = None,
    judge: Any = None,
    source_names: dict[Any, str] | None = None,
) -> dict[str, Any]:
    """One benchmark row from what the user saw (state, blocks, quotes), the unverified draft and the retrieval.

    `source_names` maps citation ids to source names; the judge reads the names of the sources the shown answer cites
    after its sentences, so the numbering of the answer's own sentences is unchanged.

    `strict` is the strict decision on the same draft, {'state', 'shown_claims'}, for a row displayed under the
    annotate policy; a row displayed under the strict policy is its own strict decision. With a `judge` the rubric is
    graded by it and the NLI rubric is kept as nli_*; a judgment that failed twice falls back to NLI ('nli_fallback').
    """
    expects = bm.expects_answer(case)
    criteria = (case.get('must_include') or []) if expects else []
    forbidden = case.get('must_not') or []
    answered = state in bm.ANSWER_STATES and any(b.get('sentences') for b in blocks or [])
    if state in bm.ANSWER_STATES and not answered:
        state = 'fallback'
    sentences = [s for b in blocks or [] for s in b['sentences']] if answered else []
    # Graded as the gate checked them: without linking openers, which the display keeps (nli.unlinked).
    shown = [unlinked(s['text']) for s in sentences]
    draft = bm.draft_sentences(verify.strip_citations(raw_answer)) if raw_answer else []
    nli_rubric = scorer.rubric(shown, criteria) if answered else []
    nli_draft = scorer.rubric(draft, criteria) if raw_answer else []
    labels = [claim_status(c) for c in claims] if claims else [s['status'] for s in sentences if s.get('status')]
    strict_answered, kept, nli_strict = _strict_projection(
        policy, answered, sentences, shown, strict, scorer, criteria, nli_rubric)
    method, rubric, draft_rubric, strict_rubric, violations, strict_violations = _grade_rubrics(
        case, judge, policy, answered, shown, blocks, source_names, draft, criteria, forbidden,
        nli_rubric, nli_draft, strict_answered, kept, nli_strict)
    evidence = _evidence_metrics(blocks, quotes, chunk_of, case.get('required_evidence_groups') or [],
                                 answered, retrieved)
    row = {
        'id': case['id'], 'expects_answer': expects, 'expected_action': case['expected_action'],
        'set': case.get('set') or ('B' if expects else 'C'), 'tags': case.get('tags', []),
        'state': state, 'outcome': bm.action_outcome(case, state, reason),
        'criteria': len(criteria), 'scorer': method,
        **_rubric_summary_fields(answered, raw_answer, strict_answered, rubric, nli_rubric, draft_rubric,
                                 strict_rubric, violations, strict_violations),
        **evidence,
        **_claim_summary_fields(claims, labels, sentences, strict, answered, state, omitted_claims, policy),
    }
    row['score'] = bm.question_score(row)
    return row


def score_result(
    case: dict[str, Any],
    result: dict[str, Any],
    scorer: Any,
    judge: Any = None,
) -> dict[str, Any]:
    """Benchmark row of one session.answer result (any mode)."""
    display = result['display']
    reason = display.get('reason')
    if display['state'] == 'scope_route' and not (display.get('message') or '').strip():
        reason = None
    chunk_of = {d['citation_id']: d['chunk_id'] for d in result.get('documents') or []}
    names = {d['citation_id']: d.get('source_label') or '' for d in result.get('documents') or []}
    record = result.get('verification') or {}
    return score_record(case, scorer, display['state'], display.get('blocks'), display.get('quotes'),
                        record.get('claims') or [], result.get('raw_answer'), chunk_of,
                        display.get('omitted_claims', 0), reason, result.get('retrieved_chunk_ids') or [],
                        display.get('policy', 'strict'), record, judge, source_names=names)


def claim_rows(result: dict[str, Any], case_id: str, variant: str) -> list[dict[str, Any]]:
    """One row per claim of an answer displayed under the annotate policy, for the claim review sheet.

    The row holds the claim with its lead-in, the automatic label and the source text shown beside it, so a reviewer
    can judge whether the sources support the claim without opening the run record.
    """
    display = result['display']
    if display.get('policy') != 'annotate' or display['state'] not in bm.ANSWER_STATES:
        return []
    verdicts = (result.get('verification') or {}).get('claims') or []
    rows = []
    for block in display.get('blocks') or []:
        for sentence in block['sentences']:
            if sentence.get('status') is None:
                continue
            index = sentence.get('claim')
            text = verdicts[index]['claim'] if index is not None and index < len(verdicts) else sentence['text']
            rows.append({'id': case_id, 'mode': variant, 'claim': len(rows) + 1, 'question': result['question'],
                         'claim_text': text, 'auto_status': sentence['status'], 'auto_reason': sentence.get('reason') or '',
                         'source_text': '\n'.join(f"[{e['citation_id']}] {e['text']}" for e in sentence.get('evidence') or [])})
    return rows


def sample_claims(rows: Sequence[dict[str, Any]], per_status: int = CLAIM_SAMPLE) -> list[dict[str, Any]]:
    """Mark the claims to review first: up to `per_status` of each label, in an order fixed by a hash of the row key.

    The hash order does not depend on which variants ran or in what order, so a rerun marks the same claims.
    """
    order = lambda row: hashlib.sha256(f"{row['id']}|{row['mode']}|{row['claim']}".encode('utf-8')).hexdigest()
    chosen = set()
    for status in {row['auto_status'] for row in rows}:
        group = sorted((row for row in rows if row['auto_status'] == status), key=order)
        chosen |= {(row['id'], row['mode'], row['claim']) for row in group[:per_status]}
    return [{**row, 'sampled': int((row['id'], row['mode'], row['claim']) in chosen)} for row in rows]


def comparisons(
    rows_by_variant: dict[str, list[dict[str, Any]]],
    twin: dict[str, str] | None = None,
    bases: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Paired differences in question score on the same questions.

    Up to three variants are compared pairwise; with more, every method is compared with the closed-book baseline
    and with the basic pipeline, so the number of tests stays small. A variant listed in `twin` (reasoning off) is
    compared only with its twin, the same pipeline with the session's reasoning level. With `bases` (B6), every other
    method except the closed-book one is compared with each base, and the p-values of that family are adjusted by
    Holm's method ('holm_p').
    """
    twin = twin or {}
    names = [n for n in rows_by_variant if n not in twin]
    # Each pair also carries the same comparison within every question type (by_ability), for where a method helps.
    compare = lambda a, b: {**bm.paired_comparison(rows_by_variant[a], rows_by_variant[b]),
                            'by_ability': bm.group_comparisons(rows_by_variant[a], rows_by_variant[b])}
    if bases:
        found = [b for b in bases if b in rows_by_variant]
        pairs = [(other, base) for base in found for other in names if other not in found and other != 'closed_book']
        result = {f'{a}_vs_{b}': compare(a, b) for a, b in pairs}
        adjusted = bm.holm({name: c.get('sign_test_p') for name, c in result.items()})
        return {name: {**c, 'holm_p': adjusted.get(name)} for name, c in result.items()}
    if len(names) <= 3:
        pairs = list(combinations(names, 2))
    else:
        pairs = [(base, other) for base in ('closed_book', 'basic') if base in rows_by_variant
                 for other in names if other not in (base, 'closed_book')]
    pairs += [(base, name) for name, base in twin.items() if name in rows_by_variant and base in rows_by_variant]
    return {f'{a}_vs_{b}': compare(a, b) for a, b in pairs}


def scorer_validity(cases: Sequence[dict[str, Any]], scorer: Any, max_misses: int = 12) -> dict[str, Any]:
    """Check the rubric scorer on source text alone; no generator is involved.

    Positive control: the verbatim gold quotes of a question are the best answer the corpus can give, so they should
    cover that question's criteria. Negative control: the quotes of an unrelated question (next in the suite with no
    chunk in common) should cover none. The scorer compares Vietnamese with Vietnamese, so questions with English
    evidence are counted and left out. A ceiling well under 100% means every score of a system is a lower bound.
    """
    usable = [c for c in cases if c.get('must_include') and c.get('evidence')]
    vietnamese = [c for c in usable if all(e.get('language') == 'vi' for e in c['evidence'])]
    quotes = lambda case: [s for e in case['evidence'] for s in answer_sentences(e['quote'])]
    chunks = lambda case: {e['chunk_id'] for e in case['evidence']}
    covered = criteria = controls = false_cover = contradicted = 0
    recalls, misses = [], []
    for position, case in enumerate(vietnamese):
        own = scorer.rubric(quotes(case), case['must_include'])
        criteria += len(own)
        covered += sum(s['covered'] for s in own)
        contradicted += sum(bool(s.get('contradicted')) for s in own)
        recalls.append(bm.recall(own))
        misses += [{'id': case['id'], 'criterion': s['id'], 'entailment': s['entailment'],
                    'numbers_present': s['numbers_present']} for s in own if not s['covered']]
        other = next((o for o in vietnamese[position + 1:] + vietnamese[:position] if not chunks(o) & chunks(case)),
                     None)
        if other is not None:
            wrong = scorer.rubric(quotes(other), case['must_include'])
            controls += len(wrong)
            false_cover += sum(s['covered'] for s in wrong)
    return {'questions': len(vietnamese), 'english_only_questions': len(usable) - len(vietnamese),
            'criteria': criteria, 'covered_by_own_quotes': covered, 'ceiling': covered / criteria if criteria else None,
            'mean_question_recall': bm.mean(recalls), 'contradicted_by_own_quotes': contradicted,
            'control_criteria': controls, 'covered_by_other_quotes': false_cover,
            'false_cover_rate': false_cover / controls if controls else None, 'misses': misses[:max_misses]}


def judge_validity(
    cases: Sequence[dict[str, Any]],
    judge: Any,
    progress: Callable[[float, str], None] | None = None,
    max_misses: int = 12,
    workers: int = 1,
) -> dict[str, Any]:
    """Check the rubric judge on source text alone, as scorer_validity checks the NLI rubric.

    Positive control: the gold quotes of a question as its answer should earn the full credit of its criteria.
    Negative control: the quotes of an unrelated question (next in the suite with no chunk in common) should earn
    none. Quotes in English are kept: the judge reads both languages, so no question is left out. `workers` grades
    that many questions at once; the result does not depend on it.
    """
    usable = [c for c in cases if bm.expects_answer(c) and c.get('must_include') and c.get('evidence')]
    quotes = lambda case: [s for e in case['evidence'] for s in answer_sentences(e['quote'])]
    chunks = lambda case: {e['chunk_id'] for e in case['evidence']}
    finished = [0]

    def check(position: int) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
        case = usable[position - 1]
        judged = judge.grade(case['question'], case['must_include'], case.get('must_not') or [], quotes(case))
        other = next((o for o in usable[position:] + usable[:position - 1] if not chunks(o) & chunks(case)), None)
        # The control is asked only when the own quotes were graded, as the score counts it only then.
        wrong = (judge.grade(case['question'], case['must_include'], [], quotes(other))
                 if other is not None and not judged.get('failed') else None)
        return case, judged, wrong

    def done(item: tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]) -> None:
        finished[0] += 1
        if progress:
            progress(finished[0] / len(usable), f"judge: {item[0]['id']}")

    own, control, misses, failures, questions = [], [], [], 0, 0
    for case, judged, wrong in run_parallel(range(1, len(usable) + 1), check, workers, done=done):
        if judged.get('failed'):
            failures += 1
            continue
        questions += 1
        scores = judgment_scores(judged, case['must_include'])
        own += scores
        misses += [{'id': case['id'], 'criterion': s['id'], 'grade': s['grade']} for s in scores if not s['covered']]
        if wrong is not None:
            failures += bool(wrong.get('failed'))
            control += [] if wrong.get('failed') else judgment_scores(wrong, case['must_include'])
    credit = lambda rows: sum(r['credit'] for r in rows) / len(rows) if rows else None
    return {'questions': questions, 'english_questions': sum(any(e.get('language') == 'en' for e in c['evidence'])
                                                            for c in usable),
            'criteria': len(own), 'full_by_own_quotes': sum(r['covered'] for r in own), 'ceiling': credit(own),
            'contradicted_by_own_quotes': sum(r['contradicted'] for r in own), 'control_criteria': len(control),
            'control_credit': credit(control), 'control_full': sum(r['covered'] for r in control), 'failures': failures,
            'identity': judge.identity(), 'misses': misses[:max_misses]}
