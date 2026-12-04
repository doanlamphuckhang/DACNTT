"""Premise construction (units, per-cell table slices, contiguous prose runs, lead-in spans) and claim planning."""
from __future__ import annotations

from collections.abc import Mapping, Sequence, Set as AbstractSet
import re
from typing import Any

from dacntt.guardrails.checks import numbers, squash
from dacntt.verification import nli
from .copying import copies, copy_tokens, without_attribution, without_opening
from .numeric import number_unit_pairs, relation_differs, unit_conflicts
from .polarity import FUNCTION_WORDS, MIN_SHARED_WORDS, NEGATORS, negation_words, shared_words
from .tables import columns_named, named_row, row_cell_premises, row_pairs, table_rows
from .text import (ABOUT_SOURCES, ANAPHOR, PROPOSITION, VERDICT, heading, language, spelled_out, stated_values, tokens,
                   unit_language, whole_terms)

MAX_JOINED_UNITS = 3
WINDOW_SIZES = (2, 3)
MAX_LIST_RUN = 8


def lead_in_spans(
    hypothesis: str,
    lead_in: str,
    doc: Mapping[str, Any],
    units: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Contiguous source spans from the unit opening a bullet lead-in's list to a later unit holding part of the item.

    The opening unit states the lead-in's numbers. A lead-in without numbers ("Những BN ĐTĐ típ 2 đang điều trị bằng
    các thuốc có thể gây hạ đường huyết (insulin, sulfonylurea)") opens the list only from a unit it copies word for
    word, and a span from it stops before the next unit ending in a colon, which opens another list.
    A span ends only at a unit that adds something of the item: one of its own numbers or one of its content words.
    A span ending at a unit that adds nothing holds the same evidence as the shorter span before it plus unrelated
    text, so it is left out; without this rule every unit after the anchor ended a span.
    """
    if not lead_in:
        return []
    head = heading(doc)
    wanted = numbers(stated_values(lead_in, head))
    claimed = numbers(stated_values(hypothesis, head))
    prefix = lead_in + ': '
    item = hypothesis[len(prefix):] if hypothesis.startswith(prefix) else hypothesis
    words = _content_words(item)
    spans = []
    for j, anchor in enumerate(units):
        text = squash(anchor['text'])
        if not (wanted <= numbers(text) if wanted else
                copies(lead_in, {'kind': 'unit', 'unit_text': text, 'text': f'{head}: {text}', 'heading': head})):
            continue
        own = numbers(stated_values(item, head)) - numbers(anchor['text'])
        for i in range(j + 1, len(units)):
            end = units[i]['text']
            if not wanted and squash(end).endswith(':'):
                break
            adds_item = bool(own & numbers(end)) or bool(words & tokens(whole_terms(spelled_out(end))))
            body = ' '.join(squash(u['text']) for u in units[j:i + 1])
            if adds_item and claimed <= numbers(body):
                spans.append({
                    'citation_id': doc['citation_id'],
                    'kind': 'span',
                    'unit_index': None,
                    'unit_indices': [anchor['index'], units[i]['index']],
                    'unit_texts': [squash(u['text']) for u in units[j:i + 1]],
                    'text': f'{head}: {body}',
                    'heading': head,
                    'source_text': body,
                })
    return spans


def _content_words(text: str) -> set[str]:
    """Content words of `text` as shared_words() counts them: abbreviations and compound terms normalized, function
    words and negations left out."""
    text = whole_terms(spelled_out(text))
    return {w for w in tokens(text) if len(w) > 1} - FUNCTION_WORDS - NEGATORS - negation_words(text)


def source_runs(
    hypothesis: str,
    doc: Mapping[str, Any],
    units: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Contiguous runs of prose units that together cover a claim no single unit covers alone."""
    head = heading(doc)
    claimed = stated_values(hypothesis, head)
    wanted = numbers(claimed)
    claim_toks = copy_tokens(without_attribution(hypothesis, head))
    items = len([p for p in re.split(r';\s+', hypothesis) if p.strip()])
    longest = min(max(MAX_JOINED_UNITS, items + 1), MAX_LIST_RUN)
    prose = [u for u in units if u['kind'] in {'sentence', 'note'}]
    passage = ' '.join(squash(u['text']) for u in units)
    found = []
    for start in range(len(prose)):
        toks_full = copy_tokens(prose[start]['text'])
        toks_open = copy_tokens(without_opening(prose[start]['text']))
        best, chosen, exact = 0.0, None, False
        for size in range(2, longest + 1):
            run = prose[start:start + size]
            if len(run) < size or run[-1]['index'] != run[-2]['index'] + 1:
                break
            added = copy_tokens(run[-1]['text'])
            toks_full = toks_full + added
            toks_open = toks_open + added
            body = ' '.join(squash(u['text']) for u in run)
            if claim_toks and (claim_toks == toks_full or claim_toks == toks_open):
                chosen, exact = (run, body), True
                break
            share = shared_words(hypothesis, body)
            if (wanted <= numbers(body) and not relation_differs(claimed, body)
                    and not unit_conflicts(claimed, body)
                    and shared_words(hypothesis, f'{head}: {body}') >= MIN_SHARED_WORDS):
                # Pair a matching sentence with its preceding antecedent sentence when that neighbour shares a topic word.
                antecedent_context = (
                    size == 2 and chosen is None and wanted <= numbers(run[1]['text'])
                    and shared_words(hypothesis, f"{head}: {run[1]['text']}") >= MIN_SHARED_WORDS
                    and shared_words(hypothesis, run[0]['text']) > 0
                )
                if (share > best and share > max(shared_words(hypothesis, u['text']) for u in run)) or antecedent_context:
                    best, chosen = share, (run, body)
        if chosen:
            run, body = chosen
            found.append((exact, {
                'citation_id': doc['citation_id'],
                'kind': 'window',
                'unit_index': None,
                'unit_indices': [u['index'] for u in run],
                'unit_texts': [squash(u['text']) for u in run],
                'text': f'{head}: {body}',
                'heading': head,
                'unit_text': body,
                'source_text': body,
                'doc_text': passage,
            }))
    held = [set(p['unit_indices']) for _, p in found]
    return [p for (is_exact, p), own in zip(found, held) if is_exact or not any(other < own for other in held)]


def window_premises(
    hypothesis: str,
    selection: Sequence[Mapping[str, Any]],
    sizes: Sequence[int] = WINDOW_SIZES,
) -> list[dict[str, Any]]:
    """Consecutive 2- and 3-sentence prose windows in the claim's language for the English support checker."""
    wanted, found = language(hypothesis), []
    for doc in selection:
        units = [u for u in doc['units'] if u['kind'] in {'sentence', 'note'} and unit_language(doc, u) == wanted]
        head = heading(doc)
        for size in sizes:
            for start in range(len(units) - size + 1):
                run = units[start:start + size]
                if any(b['index'] != a['index'] + 1 for a, b in zip(run, run[1:])):
                    continue
                body = ' '.join(squash(u['text']) for u in run)
                found.append({
                    'citation_id': doc['citation_id'],
                    'kind': 'window',
                    'unit_index': None,
                    'unit_indices': [u['index'] for u in run],
                    'unit_texts': [squash(u['text']) for u in run],
                    'text': f'{head}: {body}',
                    'heading': head,
                    'source_text': body,
                })
    return found


def bind_claim(
    claim: str,
    selection: Sequence[Mapping[str, Any]],
    lang: str | None = None,
    givens: AbstractSet[str] = frozenset(),
) -> dict[str, Any]:
    """Bind a claim carrying table-only numbers to its row(s): 'not_table', 'bound', 'unbound', or 'conflict'.

    `lang` is the claim's language when the caller has decided it (plan_claim); else it is read from the claim.
    `givens` are the numbers the question states. A claim that states them reports a table row only when one row holds
    all its numbers, as a lookup does ("HbA1c 9% tương ứng 12 mmol/L"). Otherwise it applies the user's values to a rule
    ("HbA1c 8% chưa đạt mục tiêu < 7%", "đường huyết đói 7,2 mmol/L" beside a 4,4-7,2 target range) and is read as prose.
    """
    lang = lang or language(claim)
    values = claim
    for doc in selection:
        values = stated_values(values, heading(doc))
    found = numbers(values)
    if found & givens and found <= givens:
        return {'status': 'not_table', 'rows': [], 'table_numbers': [], 'reason': 'applies_question_values'}
    result = _bind_numbers(claim, values, found, selection, lang)
    if found & givens and result['status'] in {'unbound', 'conflict'}:
        return {'status': 'not_table', 'rows': [], 'table_numbers': [], 'reason': 'applies_question_values'}
    return result


def _bind_numbers(
    claim: str,
    values: str,
    wanted: AbstractSet[str],
    selection: Sequence[Mapping[str, Any]],
    lang: str,
) -> dict[str, Any]:
    """bind_claim for the numbers `wanted` of the claim."""
    if wanted and any(
        wanted <= numbers(u['text']) and not relation_differs(values, u['text']) and not unit_conflicts(values, u['text'])
        for d in selection for u in d['units'] if u['kind'] != 'table_row' and unit_language(d, u) == lang
    ):
        return {'status': 'not_table', 'rows': [], 'table_numbers': [], 'reason': 'numbers_in_prose_unit'}
    if wanted and any(source_runs(claim, d, [u for u in d['units'] if unit_language(d, u) == lang]) for d in selection):
        return {'status': 'not_table', 'rows': [], 'table_numbers': [], 'reason': 'numbers_in_prose_run'}
    rows = table_rows(selection, lang)
    table_numbers = {n for n in wanted if any(n in r['numbers'] for r in rows)}
    if not table_numbers:
        return {'status': 'not_table', 'rows': [], 'table_numbers': []}
    words = tokens(claim)
    claim_pairs = {p for p in number_unit_pairs(claim) if p[0] in table_numbers}
    candidates = [r for r in rows if table_numbers <= r['numbers']]
    bound = []
    for row in candidates:
        if not claim_pairs <= row_pairs(row['text']) or not columns_named(words, row['text'], table_numbers):
            continue
        named = bool(words & row['distinct']) if row['values'] else len(candidates) == 1
        if named:
            bound.append(row)
    result = {'table_numbers': sorted(table_numbers)}
    if not bound:
        return {**result, 'status': 'unbound', 'rows': [], **named_row(words, rows, table_numbers)}
    bound_distinct = set().union(*(r['distinct'] for r in bound))
    conflicts = [
        r for r in rows
        if r not in bound and any(r['title'] == b['title'] for b in bound)
        and (words - FUNCTION_WORDS) & (r['distinct'] - bound_distinct)
    ]
    if conflicts:
        return {
            **result,
            'status': 'conflict',
            'rows': [],
            'conflicting_rows': [{'citation_id': r['citation_id'], 'unit_index': r['unit_index']} for r in conflicts],
        }
    return {
        **result,
        'status': 'bound',
        'rows': [{'citation_id': r['citation_id'], 'unit_index': r['unit_index']} for r in bound],
    }


def claim_premises(
    claim: str,
    binding: Mapping[str, Any],
    selection: Sequence[Mapping[str, Any]],
    lead_in: str = '',
    lang: str | None = None,
) -> list[dict[str, Any]]:
    """Candidate premises of a claim: its bound rows, or the units, cell slices, lead-in spans, prose runs and whole
    documents written in the claim's language (`lang`, else read from the claim)."""
    by_id = {d['citation_id']: d for d in selection}
    if binding['status'] == 'bound':
        result = []
        for ref in binding['rows']:
            doc = by_id[ref['citation_id']]
            row = next(u for u in doc['units'] if u['index'] == ref['unit_index'])
            # Keep table notes and accompanying remarks for safety; exclude redundant caption already in heading.
            notes = ' '.join(squash(u['text']) for u in doc['units'] if u['kind'] not in {'table_row', 'caption'})
            head = heading(doc)
            result.append({
                'citation_id': doc['citation_id'],
                'kind': 'bound_row',
                'unit_index': row['index'],
                'text': f"{head}: {squash(row['text'])} {notes}".strip(),
                'heading': head,
                'row_text': row['text'],
                'row_title': doc['title'],
            })
        return result
    if binding['status'] not in {'not_table', 'verdict'}:
        return []
    wanted, result = lang or language(claim), []
    for doc in selection:
        head = heading(doc)
        units = [u for u in doc['units'] if unit_language(doc, u) == wanted]
        passage = ' '.join(squash(u['text']) for u in units)
        for u in units:
            result.append({
                'citation_id': doc['citation_id'],
                'kind': 'unit',
                'unit_index': u['index'],
                'unit_kind': u['kind'],
                'text': f"{head}: {squash(u['text'])}",
                'heading': head,
                'unit_text': squash(u['text']),
                'source_text': squash(u['text']),
                'doc_text': passage,
            })
            if u['kind'] == 'table_row':
                result += row_cell_premises(doc, u, passage)
        result += lead_in_spans(claim, lead_in, doc, units)
        result += source_runs(claim, doc, units)
        if len(units) > 1:
            result.append({
                'citation_id': doc['citation_id'],
                'kind': 'document',
                'unit_index': None,
                'unit_texts': [squash(u['text']) for u in units],
                'text': f'{head}: {passage}',
                'heading': head,
                'source_text': passage,
            })
    return result


def plan_claim(
    claim: str,
    hypothesis: str,
    selection: Sequence[Mapping[str, Any]],
    lead_in: str = '',
    default_language: str | None = None,
    givens: AbstractSet[str] = frozenset(),
) -> dict[str, Any]:
    """Binding and candidate premises of one claim. `default_language` is the language of the draft, used when the
    claim itself gives no majority (language()). `givens` are the question's numbers (plan_claims); the plan keeps
    those the claim states."""
    lang = language(hypothesis, default_language)
    binding = bind_claim(hypothesis, selection, lang, givens)
    return {
        'claim': claim,
        'hypothesis': hypothesis,
        'language': lang,
        'binding': binding,
        'premises': claim_premises(hypothesis, binding, selection, lead_in, lang),
        'givens': sorted(givens & numbers(hypothesis)),
        **({'lead_in': lead_in} if lead_in else {}),
    }


def plan_claims(
    answer: str,
    selection: Sequence[Mapping[str, Any]],
    question: str = '',
) -> list[dict[str, Any]]:
    """Plan every claim of a draft; a claim whose own words do not settle its language takes the draft's. The values
    the question states are givens of every claim (plan_claim). Its identifiers are no values: "típ 2", and numbers a
    source heading names the same way ("Bảng 3", "Bộ Y tế 2020"), read as bind_claim reads a claim's numbers."""
    draft_language = language(answer)
    asked = question
    for doc in selection:
        asked = stated_values(asked, heading(doc))
    givens = frozenset(numbers(asked))
    details = nli.claim_details(answer)
    parts = [(d['lead_in'], d['body']) for d in details]
    claims = [f'{lead_in}: {body}' if lead_in else body for lead_in, body in parts]
    planned = []
    for index, claim in enumerate(claims):
        if ABOUT_SOURCES.search(claim):
            planned.append({
                'claim': claim,
                'hypothesis': claim,
                'language': language(claim, draft_language),
                'binding': {'status': 'about_sources', 'rows': [], 'table_numbers': []},
                'premises': [],
            })
            continue
        verdict = VERDICT.match(claim.strip())
        if verdict:
            if question.startswith(PROPOSITION):
                proposition = question[len(PROPOSITION):].strip()
                binding = {'status': 'verdict', 'rows': [], 'table_numbers': [],
                           'asserts': 'true' if verdict.group(1) else 'false'}
                planned.append({
                    'claim': claim,
                    'hypothesis': proposition,
                    'language': language(proposition),
                    'binding': binding,
                    'premises': claim_premises(proposition, binding, selection),
                })
            else:
                planned.append({
                    'claim': claim,
                    'hypothesis': claim,
                    'language': language(claim, draft_language),
                    'binding': {'status': 'unverifiable_verdict', 'rows': [], 'table_numbers': []},
                    'premises': [],
                })
            continue
        continues = bool(index and ANAPHOR.match(claim))
        hypothesis = f'{claims[index - 1]} {claim}' if continues else claim
        planned.append(plan_claim(claim, hypothesis, selection, parts[index][0], draft_language, givens))
        planned[-1]['body'] = parts[index][1]
        if continues:
            planned[-1]['antecedent'] = index - 1
        if index and details[index]['continues']:
            planned[-1]['context'] = f"{planned[index - 1].get('context', '')} {claims[index - 1]}".strip()
    return planned
