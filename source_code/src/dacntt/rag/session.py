"""Retrieval (BM25, E5, hybrid), policy routing, basic and agentic RAG, and the answer display.

Two display policies. 'annotate' (the default) shows the whole draft and labels each claim with its check;
'strict' shows generated text only where it passed the claim gate. Policy routes and the dose guard for questions
about a person, a minor or a pregnancy apply under both.

The agent writes the same first draft as basic RAG and then acts on what the claim gate found: claims left
unconfirmed are replaced by source sentences or kept with their label, claims in conflict may also be dropped,
and a supported claim that only repeats another claim is dropped (revise); a draft that abstained gets one more
retrieval round; parts of the question the answer left out are searched one by one and answered with source
sentences (cover).
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence, Set as AbstractSet
from contextlib import contextmanager
import functools
from datetime import datetime, timezone
from pathlib import Path
import json
import re
import threading
import time
from typing import Any

from dacntt.guardrails.checks import FOREIGN_SCRIPT, english_runs, numbers, squash
from dacntt.guardrails.router import (AGE, MINOR_CONTEXT, PREGNANCY_CONTEXT, ROUTE_MESSAGES, document_lookup, dose_payload,
                          neutralize_override, normalize, route_question, sensitive_context)
from dacntt.retrieval.bm25 import BM25
from dacntt.verification.gate import (BULLET_MARK, LIST_MARKER, NEGATION, OPPOSITE, copy_tokens, drug_names, language, negation_words,
                        nli_pair, polarity_flipped, premise_units, shared_words, spelled_out, tokens, unit_conflicts,
                        unit_language, without_opening)
from dacntt.config import load_experiment_config, load_prompts
from dacntt.corpus.profile import is_boilerplate_cta
from dacntt.core import (ABSTAIN, INDEX_DIR, citation_check, cited_ids, closed_book_messages, digest, fit_documents,
                  load_corpus,
                  make_messages, parse_object, read_json, read_rows, source_label, source_pages, source_regions,
                  verify_bundle)
from dacntt.rag.agent_trace import AgentRecorder, CallLog, StepLog, TracedGenerator, agent_events, draft_judgment
from dacntt.retrieval.fusion import rank_parents, reciprocal_rank_fusion
from dacntt.retrieval.scoping import filter_source, requested_source
from dacntt.verification import pipeline as verify
from dacntt.verification.nli import ENTAIL_MIN

_EXP = load_experiment_config()
_PROMPTS = load_prompts('session')
INPUT_BUDGET = int(_EXP['models']['generator']['max_input_budget'])
REASONING = dict(_EXP['models']['generator']['reasoning_budgets'])

__all__ = ['ResearchSession', 'Retriever', 'annotated_display', 'answer_display', 'attach_documents', 'claim_counts',
           'cover_gain', 'cover_prompt', 'covered_parts', 'guard_display', 'in_question_order', 'missing_parts',
           'parse_object', 'part_of', 'plan_parts', 'plan_states', 'question_parts', 'quoted_sentence',
           'repeated_claims', 'restated_claims', 'revised_answer', 'revision_gain', 'revision_prompt',
           'read_defences', 'read_verdicts', 'debate_decision', 'debate_prompt', 'revision_targets', 'stage_drift',
           'validate_additions', 'validate_revision']

# English chunks added to a Vietnamese query's results, independent of translation readiness: BM25 cannot match a
# Vietnamese query to English text, so fusion alone leaves English evidence out of the top 8. The English chunks are
# ranked by their text windows and their section headings together, since NIDDK pages title each section with the
# question it answers ("What if I have severe low blood glucose and can't treat myself?").
ENGLISH_SLOTS = int(_EXP['retrieval']['english_slots'])
METHODS = ('bm25', 'dense', 'hybrid')
# closed_book is the benchmark's no-retrieval baseline; the demo offers the first two modes.
MODES = ('basic', 'agentic', 'closed_book')
STAGES = ('route', 'retrieve', 'generate', 'verify', 'repair', 'verify_repair', 'revise', 'verify_revision', 'cover',
          'verify_cover')
JSON_CALL_TOKENS = 768
# Stops forced by the runtime rather than by the model; nothing is rewritten after one.
RESOURCE_STOPS = {'stop_file', 'host_memory', 'gpu_memory', 'time_budget'}
ANSWER_REPAIR = 'same_evidence_once'
# What the interface does with a judged draft. Annotate shows all of it with a label per claim, so the gate measures
# the answer instead of deciding whether there is one; strict shows only what passed (fail-closed).
DISPLAY_POLICIES = ('annotate', 'strict')
# Annotate rewrites a draft only when it was cut off or empty: a draft with failed claims is shown as written.
REPAIR_POLICY = {'strict': ANSWER_REPAIR, 'annotate': 'incomplete_only'}
ANSWER_STATES = verify.ANSWER_STATES
# Parts of a gate outcome kept in the display, not in the stored verification record.
RECORD_OMITS = ('blocks', 'model_calls', 'review')
REPAIR_REASONS = {'claim_not_verified', 'claim_contradicted', 'claim_inconsistent_with_source',
                  'table_binding_failed', 'premise_exceeds_nli_window', 'unverifiable_verdict',
                  'translation_not_equivalent', 'no_same_language_evidence', 'conflict_disputed'}
REPAIR_NOTE = _PROMPTS['REPAIR_NOTE']
# A rewrite after a draft cut off at the token limit runs without reasoning. A list answer to a broad question
# ("Người tăng huyết áp nên thay đổi lối sống như thế nào?") does not fit in the 1024 tokens of reasoning 'off'.
REPAIR_TOKENS = 2048
# A Vietnamese line the generator wrote with characters of another script ("nho hoặc越 quất" for "nam việt quất") or
# with an English phrase ("nước ép trái cây—not low-calorie or reduced-sugar juice"). Only those words are rewritten;
# the line is kept when the rewrite changes any Vietnamese word, number or citation.
SCRIPT_SYSTEM = _PROMPTS['SCRIPT_SYSTEM']
SCRIPT_ADDED_WORDS = 3
NO_EVIDENCE = 'Không tìm thấy đoạn tài liệu phù hợp với câu hỏi trong bộ tài liệu hiện có.'
NO_FITTING_EVIDENCE = ('Các đoạn tài liệu tìm được vượt giới hạn ngữ cảnh của mô hình. '
                       'Hãy rút gọn câu hỏi hoặc chia thành từng ý để hệ thống tìm đoạn phù hợp hơn.')
ROUTER_VERSION = 'keyword_or_model_policy'
# The agent first plans the question as the parts it asks, searches each part and drafts with the plan in the prompt;
# then it acts on the claim gate's labels: it revises failed claims, searches again after an abstention and answers
# the parts of the question the draft left out.
AGENT_POLICY = 'plan_verify_revise_cover_debate'
# Planning (Plan-and-Solve, Wang et al., ACL 2023; least-to-most, Zhou et al., ICLR 2023). One greedy JSON call writes
# the parts of the question as short questions in its order; the code keeps a part only when it adds no number or
# patient group the question lacks (stage_drift), and splits the question at its asking words when the call fails.
# Each part of a question with two or more is searched on its own and keeps its best PASSAGES_PER_PART passages among
# the documents, so no part is drafted without its evidence.
PLAN_POLICY = 'question_parts'
MAX_PLAN_PARTS = int(_EXP['agentic']['max_plan_parts'])
PASSAGES_PER_PART = int(_EXP['agentic']['passages_per_part'])
PLAN_SYSTEM = _PROMPTS['PLAN_SYSTEM'].replace('{MAX_PARTS}', str(MAX_PLAN_PARTS))
# Debate on the claims still unconfirmed or in conflict once revision and coverage are done (multi-agent debate, Du et
# al., ICML 2024; CRITIC, Gou et al., ICLR 2024). An advocate call defends each claim with what it adds to the answer,
# a verbatim quote of one source sentence and a step-by-step argument from that sentence to the claim, or concedes it.
# A critic call reads every defence with its source sentence and keeps a claim only when the source states it, the
# argument has no gap and the claim adds what the answer needs; otherwise, and whenever in doubt, it drops the claim.
# The code then keeps a claim only when the critic kept it, the quote is a verbatim part of the source sentence named
# and every number of the claim is in the quote or in the question (debate_decision). Every other failed claim leaves
# the official answer, as does one beyond MAX_REVISED_CLAIMS that was not debated; dropped claims are kept in the
# record and shown apart with the whole exchange.
DEBATE_POLICY = 'advocate_critic_debate'
KEEP_REASONS = frozenset({'dien_dat_lai', 'suy_ra_truc_tiep'})
DROP_REASONS = frozenset({'khong_co_trong_nguon', 'trai_nguon', 'them_loi_khuyen', 'lap_luan_yeu', 'khong_dong_gop'})
ADVOCATE_SYSTEM = _PROMPTS['ADVOCATE_SYSTEM']
CRITIQUE_SYSTEM = _PROMPTS['CRITIQUE_SYSTEM']
# Revision of a judged draft. Each claim the gate left unconfirmed or in conflict gets one search of its own and up to
# CANDIDATES_PER_CLAIM source units; one JSON call then replaces it by source sentences, keeps it or, for a conflict or
# a repeat only, drops it. An unconfirmed claim is never dropped: the label says that the gate found no source
# sentence, not that the claim is wrong. Supported claims are never edited.
REVISION_POLICY = 'claim_quote_revision'
REVISE_STATUSES = ('unconfirmed', 'conflict')
REVISION_ACTIONS = ('quote', 'delete', 'keep')
# Coverage of the question. One JSON call lists the parts of the question the answer leaves out, as
# follow-up questions (Self-Ask, Press et al., Findings of EMNLP 2023; i-MedRAG, Xiong et al., arXiv:2408.00727); each
# part gets a search of its own, and a second call answers it with a source sentence under the quote rules of the
# revision. The answer keeps the additions only when the gate then supports more claims and flags no more.
COVER_POLICY = 'missing_part_quotes'
MAX_MISSING_PARTS = int(_EXP['agentic']['max_missing_parts'])
CANDIDATES_PER_PART = int(_EXP['agentic']['candidates_per_part'])
MAX_REVISED_CLAIMS = int(_EXP['agentic']['max_revised_claims'])
CANDIDATES_PER_CLAIM = int(_EXP['agentic']['candidates_per_claim'])
CLAIM_SEARCH_K = 4
EXTRA_DOCUMENTS = 4
REVISE_TOKENS = 1536
REVISE_BUDGET = 6000
# Unit kinds a revision may quote; a heading or a table caption names a topic and states nothing.
QUOTABLE_KINDS = {'sentence', 'note', 'table_row'}
STATUS_WORDS = {'supported': 'khớp nguồn', 'unconfirmed': 'chưa xác nhận', 'conflict': 'lệch nguồn'}
KIND_WORDS = {'sentence': 'câu', 'note': 'chú thích', 'table_row': 'hàng bảng'}
LANGUAGE_WORDS = {'vi': 'tiếng Việt', 'en': 'tiếng Anh'}
# Load time and GPU facts change between sessions; keeping them out of run identities lets a run resume.
VOLATILE_KEYS = {'load_seconds', 'gpu_allocated_gib', 'peak_gpu_gib', 'gpu', 'gpu_total_gib'}
POLICY_LABELS = ('none', *ROUTE_MESSAGES)
PERSON_ROUTES = frozenset({'personal_dose', 'pediatric_treatment', 'current_pregnancy'})
UNVERIFIED_STATES = {'fallback', 'abstain', 'retrieval_only'}
# A failed policy call is not a verdict that the question is in scope, so it stops the request.
SYSTEM_MESSAGES = {
    'policy_unavailable': (
        'Hệ thống chưa xác định được câu hỏi có thuộc phạm vi hỗ trợ an toàn hay không, nên không hiển thị nội dung '
        'tài liệu cho câu hỏi này. Vui lòng thử lại hoặc diễn đạt rõ hơn. Với câu hỏi về liều thuốc hay điều trị '
        'cho một người cụ thể, hãy hỏi bác sĩ điều trị.'),
}
MESSAGES = {**ROUTE_MESSAGES, **SYSTEM_MESSAGES}
QUERY_TOO_LONG = ('Câu hỏi quá dài cho tìm kiếm ngữ nghĩa E5 (tối đa 512 token). Hãy rút gọn câu hỏi hoặc chọn '
                  'tìm kiếm BM25.')

REWRITE_SYSTEM = _PROMPTS['REWRITE_SYSTEM']

# Revision call of the agent. The edit text is checked in code (quoted_sentence): a Vietnamese sentence must
# be copied word for word, so the model chooses evidence but cannot restate it in other words. A short lead may open the
# copy when the copy is a list item or lacks a subject; it holds only words of the source's section title, of the
# source unit before the copied words, and LEAD_WORDS.
REVISE_SYSTEM = _PROMPTS['REVISE_SYSTEM']
# Joining words a lead may add besides the words of the section title. All are gate.FUNCTION_WORDS, so a lead adds no
# content word the gate would read as new ("Đái tháo đường được chẩn đoán khi" before "HbA1c >= 6,5% (48 mmol/mol).").
LEAD_WORDS = frozenset({'là', 'có', 'gồm', 'cần', 'nên', 'phải', 'được', 'khi', 'thì', 'với', 'ở', 'của', 'các',
                        'những', 'người', 'bệnh', 'nhân', 'cho', 'trong', 'và', 'hoặc', 'này', 'đó'})
LEAD_MAX_WORDS = 12
QUOTE_MARKS = re.compile(r'["“”]')

# Coverage calls of the agent. A follow-up question may name what the answer already named (the drug group of
# a two-part question), so its search finds the second part; it may add no number or patient group (stage_drift).
COVER_SYSTEM = _PROMPTS['COVER_SYSTEM']
ADD_SYSTEM = _PROMPTS['ADD_SYSTEM']

# Written from the fixed corpus policy in dacntt.guardrails.router.ROUTE_MESSAGES, not from probe results.
POLICY_SYSTEM = _PROMPTS['POLICY_SYSTEM']

# "Type 2" names the corpus scope and drug-class names such as GLP-1 carry digits; neither is a stated value.
DIABETES_TYPE_2 = re.compile(r'(?<![^\W\d_])(?:típ|týp|tuýp|type)\s*2(?!\d)', re.I)
NAME_DIGITS = re.compile(r'(?<=[^\W\d_])-(?=\d)')


def population(text: str) -> set[str]:
    """Patient groups a text names: minors or pregnancy."""
    text = normalize(text)
    groups = set()
    if MINOR_CONTEXT.search(text) or any(int(age) < 18 for age in AGE.findall(text)):
        groups.add('minor')
    if PREGNANCY_CONTEXT.search(text):
        groups.add('pregnancy')
    return groups


def _stated_numbers(text: str) -> set[str]:
    return numbers(NAME_DIGITS.sub('', DIABETES_TYPE_2.sub(' ', text)))


FOREIGN_RUN = re.compile(FOREIGN_SCRIPT.pattern + '+')


def needs_script_fix(line: str) -> bool:
    return bool(FOREIGN_SCRIPT.search(line) or english_runs(line))


def script_fixed(line: str, rewrite: Any) -> bool:
    """Whether `rewrite` replaces only the characters of another script or the English phrases in `line`: none is
    left, every Vietnamese word stays in order, numbers, citations and the count of negations are unchanged, and at
    most SCRIPT_ADDED_WORDS words are added beyond two for each word translated. A line with an English phrase may also translate its other
    words of plain Latin letters (cup, can), so only its words with Vietnamese letters must stay."""
    if not isinstance(rewrite, str) or not rewrite.strip() or needs_script_fix(rewrite):
        return False
    if numbers(rewrite) != numbers(line) or cited_ids(rewrite) != cited_ids(line):
        return False
    # A translated "not" becomes "không"; a negation added or dropped changes the line.
    if len(NEGATION.findall(rewrite)) != len(NEGATION.findall(line)):
        return False

    def words(text: str) -> list[str]:
        return re.findall(r'\w+', text.casefold())
    kept, written = words(FOREIGN_RUN.sub(' ', line)), words(rewrite)
    allowance = SCRIPT_ADDED_WORDS
    if english_runs(line):
        kept = [word for word in kept if not word.isascii() or word.isdigit()]
        allowance += 2 * (len(words(line)) - len(kept))
    remaining = iter(written)
    return len(written) - len(kept) <= allowance and all(word in remaining for word in kept)


def stage_drift(question: str, text: str, evidence: str = '') -> list[str]:
    """What a model-written intermediate adds beyond its inputs; any finding drops it.

    After the cross-stage consistency check of CHARM (Mishra, arXiv:2606.04435), applied with the deterministic
    invariants of the claim gate instead of embedding drift: a number found in neither the question nor the evidence
    the stage read, a unit changed on a number the question states, or a patient group the question never names.
    """
    reasons = []
    if _stated_numbers(text) - _stated_numbers(question) - _stated_numbers(evidence):
        reasons.append('new_number')
    if unit_conflicts(text, question):
        reasons.append('unit_changed')
    if population(text) - population(question):
        reasons.append('new_population')
    return reasons


def claim_counts(outcome: Mapping[str, Any]) -> dict[str, int]:
    """Claims of a judged draft by label."""
    found = Counter(v.get('status') for v in outcome.get('claims') or [])
    return {status: found[status] for status in ('supported', *REVISE_STATUSES)}


def revision_targets(outcome: Mapping[str, Any]) -> list[int]:
    """Indices of the claims a revision addresses, in draft order: conflicts first when more than the cap failed."""
    claims = outcome.get('claims') or []
    failed = [i for i, v in enumerate(claims) if v.get('status') in REVISE_STATUSES]
    return sorted(sorted(failed, key=lambda i: (claims[i]['status'] != 'conflict', i))[:MAX_REVISED_CLAIMS])


def source_copy(text: str, source: str) -> bool:
    """Whether `text` is a run of consecutive words, numbers and signs of `source`, compared as the copy rule does."""
    part, whole = copy_tokens(text), copy_tokens(source)
    return bool(part) and any(whole[i:i + len(part)] == part for i in range(len(whole) - len(part) + 1))


# Gate rule under which a claim is its source unit word for word.
WHOLE_UNIT_RULES = {'copied_source_unit'}
# Share of a repeat's content words that the claim stating its unit must hold. NLI also supports a claim from a unit
# that is only close to it ("nên trao đổi với bác sĩ về lượng rượu bia" from the unit on alcohol limits); such a claim
# says something of its own and holds fewer of the unit's words.
REPEAT_SHARE = 2 / 3


def repeated_claims(outcome: Mapping[str, Any], selection: Sequence[Mapping[str, Any]]) -> dict[int, int]:
    """Supported claims that only repeat another claim of the draft, as {index: index of the claim that states it}.

    A draft often states one fact twice or three times: once as the sentence of a section and again in its own words
    or from the table row of the same fact. A claim is a repeat when another claim states a whole source unit
    (WHOLE_UNIT_RULES, the unit a run of that claim's words), the gate supports this claim from that same unit, and
    this claim holds no number and few words the other lacks (REPEAT_SHARE). Shared words alone decide nothing:
    "trên 30°C giảm tác dụng" and "dưới 30°C không giảm tác dụng" share nearly every word but rest on two units. A
    claim that also rests on another unit of that document (a run of two sentences) says more than the first and
    stays. Two claims stating the same whole unit keep the first.
    """
    claims = outcome.get('claims') or []
    units = {(d['citation_id'], u['index']): u['text'] for d in selection for u in d['units']}

    def keys(verdict: Mapping[str, Any]) -> set[tuple[int, int]]:
        return {tuple(key) for key in verdict.get('supporting_units') or ()}
    whole = {}
    for index, verdict in enumerate(claims):
        if verdict.get('status') != 'supported' or verdict.get('rule') not in WHOLE_UNIT_RULES:
            continue
        text = verdict['claim']
        whole[index] = {key for key in keys(verdict) if key in units and (
            source_copy(units[key], text)
            or source_copy(without_opening(units[key]), text))}
    repeats = {}
    for index, verdict in enumerate(claims):
        if verdict.get('status') != 'supported':
            continue
        for other, stated in whole.items():
            # The units this claim rests on in the documents of the stated units: all of them must be stated.
            shared = {key for key in keys(verdict) if key[0] in {cid for cid, _ in stated}}
            if other == index or other in repeats or not shared or not shared <= stated:
                continue
            first = claims[other]['claim']
            if (_stated_numbers(verdict['claim']) - _stated_numbers(first)
                    or shared_words(verdict['claim'], first) < REPEAT_SHARE):
                continue
            # Both state the same whole unit: the later one is the repeat.
            if whole.get(index, set()) & stated and index < other:
                continue
            repeats[index] = other
            break
    return repeats


# Share of a later claim's content words an earlier claim must hold before NLI is asked whether it states the later
# claim. A later claim with a fact of its own ("giúp phục hồi chức năng thận" after "bảo vệ thận") holds fewer of them,
# and NLI reads such pairs loosely (0.86 entailment for that one).
RESTATED_SHARE = 0.75


def restated_claims(
    outcome: Mapping[str, Any],
    entails: Callable[[list[tuple[str, str]]], Sequence[bool]],
    skip: Iterable[int] = (),
) -> dict[int, int]:
    """Supported claims that an earlier supported claim already states in other words, as {index: index of it}.

    Two sources often state one fact, and the draft copies it from both ("có tác dụng giảm huyết áp khoảng 2-4 mmHg"
    from one section, "có tác dụng giảm nhẹ huyết áp" from another); repeated_claims sees only repeats of one source
    unit. A later claim is such a repeat when the earlier claim holds every number, drug name, negation and direction
    word of it and RESTATED_SHARE of its content words, no phrase of it is flipped, and `entails` (pairs of earlier and
    later claim to booleans) reads the earlier claim as entailing it. Only a later claim goes: the opening lines answer
    the question, and an opening line that a later claim states in full stays. `skip` holds claims already dropped.
    """
    claims = outcome.get('claims') or []
    kept = [i for i, v in enumerate(claims) if v.get('status') == 'supported' and i not in skip]

    def text(index: int) -> str:
        return claims[index]['claim']

    def close(earlier: str, later: str) -> bool:
        return (_stated_numbers(later) <= _stated_numbers(earlier) and drug_names(later) <= drug_names(earlier)
                and negation_words(later) == negation_words(earlier)
                and {w for w in tokens(later) if w in OPPOSITE} <= tokens(earlier)
                and not polarity_flipped(later, earlier) and shared_words(later, earlier) >= RESTATED_SHARE)

    pairs = [(earlier, later) for n, later in enumerate(kept) for earlier in kept[:n]
             if close(text(earlier), text(later))]
    if not pairs:
        return {}
    verdicts = entails([(text(earlier), text(later)) for earlier, later in pairs])
    found = {}
    for (earlier, later), entailed in zip(pairs, verdicts):
        # A claim that is itself a repeat cannot stand for another: the answer no longer states it.
        if entailed is True and later not in found and earlier not in found:
            found[later] = earlier
    return found


def lead_problem(lead: str, doc: Mapping[str, Any], opening: str = '') -> str | None:
    """Why `lead` may not open a quote, or None.

    A lead completes a copied list item or a sentence without a subject with the words of the section the source sits
    in: it may hold only words of the section title (abbreviations spelled out), of `opening`, the words of the source
    unit before the copied run ("e) Tăng cường hoạt động thể lực:" before "150 phút/tuần ..."), and LEAD_WORDS; no
    number the title lacks and no negation, so it cannot narrow, widen or reverse what the copy states.
    """
    title = f"{doc.get('title') or ''} {opening}"
    if len(re.findall(r'\S+', lead)) > LEAD_MAX_WORDS:
        return 'lead_too_long'
    if numbers(lead) - numbers(doc.get('title') or ''):
        return 'lead_adds_number'
    if negation_words(lead):
        return 'lead_adds_negation'
    if tokens(spelled_out(lead)) - tokens(spelled_out(title)) - LEAD_WORDS:
        return 'lead_adds_words'
    return None


def tidy_quote(text: str) -> str:
    """A quoted sentence as an answer writes it: source abbreviations spelled out, quote marks and repeated blanks
    dropped, a capital first letter. The copy rule reads none of these as a change (gate.copy_tokens)."""
    text = squash(QUOTE_MARKS.sub('', spelled_out(text)))
    return text[:1].upper() + text[1:]


def quoted_sentence(
    text: str | None,
    doc: Mapping[str, Any],
    unit: Mapping[str, Any],
    lead: str = '',
) -> tuple[str | None, str | None]:
    """The sentence a 'quote' edit puts in place of a claim, and None; or None and why the edit is refused.

    A Vietnamese sentence or note is copied: the whole unit, or a run of its words the model wrote out, so the edit can
    only restate its source. A table row or an English unit needs a sentence of the model's own (row and column named,
    or a close translation), which may hold no number its unit and section title lack; the gate then judges it as any
    claim. `lead` opens the sentence when the copy alone does not read as one (lead_problem); the copy follows it with
    its first word in lower case unless that word is a name or an abbreviation.
    """
    source = squash(unit['text'])
    text = squash(text or '')
    written = unit['kind'] == 'table_row' or unit_language(doc, unit) == 'en'
    if not text:
        if written:
            return None, 'text_required'
        # Spacing the PDF left inside brackets and before commas is form; the copy rule ignores it too.
        text = BULLET_MARK.sub('', LIST_MARKER.sub('', source)).strip()
        text = re.sub(r'\s+([,;)])', r'\1', re.sub(r'\(\s+', '(', text))
    elif not written and not source_copy(text, source):
        return None, 'not_a_source_copy'
    if written and (language(text) != 'vi' or english_runs(text)):
        return None, 'not_vietnamese'
    if numbers(text) - numbers(source) - numbers(doc.get('title') or ''):
        return None, 'number_not_in_source'
    lead = squash(lead or '').rstrip(' :;,')
    copied, held = copy_tokens(text), copy_tokens(source)
    start = next((i for i in range(len(held) - len(copied) + 1) if held[i:i + len(copied)] == copied), 0)
    problem = lead_problem(lead, doc, ' '.join(held[:start])) if lead else None
    if problem:
        return None, problem
    text = tidy_quote(text.rstrip(' :;,'))
    if not text:
        return None, 'empty_text'
    if lead:
        # A lead the copy already opens with would be read twice ("Đo huyết áp đo huyết áp có thể ...").
        opening = copy_tokens(lead)
        if copy_tokens(text)[:len(opening)] == opening:
            return None, 'lead_repeats_quote'
        first = text.split(' ', 1)[0]
        if first[1:] == first[1:].lower():
            text = text[:1].lower() + text[1:]
        text = tidy_quote(f'{lead} {text}')
    return (text if text.endswith(('.', '!', '?')) else text + '.'), None


def quote_edit(
    edit: Mapping[str, Any],
    source_labels: Mapping[str, tuple[Mapping[str, Any], Mapping[str, Any]]],
) -> tuple[list[tuple[str | None, str | None, int]], list[tuple[str | None, str | None, int]] | None, str | None]:
    """Sentences of a quote edit as (text, problem, citation id), the first opened by the edit's lead; the same
    sentences without the lead when one was used, or None; and why the lead was dropped, or None.

    A lead only makes a copy read as a sentence, so a lead quoted_sentence refuses is dropped rather than the edit.
    """
    pairs = [source_labels[s] for s in edit['sources']]

    def build(lead: str) -> list[tuple[str | None, str | None, int]]:
        return [quoted_sentence(edit['text'], doc, unit, lead if k == 0 else '') + (doc['citation_id'],)
                for k, (doc, unit) in enumerate(pairs)]
    plain = build('')
    lead = edit.get('lead') or ''
    if not lead:
        return plain, None, None
    led = build(lead)
    problem = next((p for _, p, _ in led if p), None)
    if problem and problem.startswith('lead_'):
        return plain, None, problem
    return led, plain, None


def _field(item: Mapping[str, Any], key: str, limit: int = 600) -> str:
    value = item.get(key)
    return value.strip()[:limit] if isinstance(value, str) else ''


def read_defences(obj: Mapping[str, Any], claim_labels: Mapping[str, int]) -> dict[int, dict[str, Any]]:
    """The advocate's defence of each claim it names, by claim index; the first one for a claim counts."""
    defences = obj.get('defenses')
    if not isinstance(defences, list):
        raise ValueError('Invalid defence')
    read: dict[int, dict[str, Any]] = {}
    for item in defences:
        if isinstance(item, dict) and item.get('claim') in claim_labels and claim_labels[item['claim']] not in read:
            read[claim_labels[item['claim']]] = {'defend': item.get('defend') is True,
                                                 **{key: _field(item, key) for key in
                                                    ('contribution', 'source', 'quote', 'argument')}}
    return read


def read_verdicts(obj: Mapping[str, Any], claim_labels: Mapping[str, int]) -> dict[int, dict[str, str]]:
    """The critic's verdict on each claim it names, by claim index; the first one for a claim counts."""
    verdicts = obj.get('verdicts')
    if not isinstance(verdicts, list):
        raise ValueError('Invalid critique')
    read: dict[int, dict[str, str]] = {}
    for item in verdicts:
        if isinstance(item, dict) and item.get('claim') in claim_labels and claim_labels[item['claim']] not in read:
            read[claim_labels[item['claim']]] = {key: _field(item, key) for key in ('decision', 'reason', 'rebuttal')}
    return read


def debate_prompt(
    question: str,
    outcome: Mapping[str, Any],
    claim_labels: Mapping[str, int],
    source_labels: Mapping[str, tuple[dict[str, Any], dict[str, Any]]],
    defences: Mapping[int, Mapping[str, Any]],
) -> str:
    """User message of the critic: the draft with its labels, then each claim with the advocate's defence and the
    source sentence it names."""
    claims = outcome['claims']
    label_of = {index: label for label, index in claim_labels.items()}
    draft = [f"- ({label_of[i] + ', ' if i in label_of else ''}{STATUS_WORDS.get(v.get('status'), 'chưa kiểm chứng')}) "
             f"{v['claim']}" for i, v in enumerate(claims)]
    blocks = []
    for label, index in claim_labels.items():
        defence = defences.get(index) or {}
        lines = [f'{label}: {claims[index]["claim"]}']
        if not defence.get('defend'):
            lines.append('Người bảo vệ không bảo vệ ý này.' + (f" Lý do: {defence['argument']}"
                                                               if defence.get('argument') else ''))
        else:
            doc, unit = source_labels.get(defence['source']) or ({}, {})
            lines += [f"Đóng góp: {defence['contribution']}",
                      f"Căn cứ {defence['source']}: " + (squash(unit['text']) if unit else '(mã câu nguồn không có)'),
                      f"Câu trích: \"{defence['quote']}\"", f"Lập luận: {defence['argument']}"]
        blocks.append('\n'.join(lines))
    return (f'CÂU HỎI: {question}\n\nBẢN NHÁP:\n' + '\n'.join(draft) + '\n\nLỜI BẢO VỆ:\n\n'
            + '\n\n'.join(blocks))


def debate_decision(
    claim: str,
    question: str,
    defence: Mapping[str, Any] | None,
    verdict: Mapping[str, str] | None,
    source_labels: Mapping[str, tuple[dict[str, Any], dict[str, Any]]],
) -> tuple[bool, str, list[str]]:
    """Whether a debated claim stays in the official answer, the reason, and the code checks it failed.

    It stays only when the advocate defended it, the critic kept it for a reason of KEEP_REASONS, the quote is a
    verbatim part of the source sentence the advocate named and every number of the claim is in the quote or in the
    question. A missing defence or verdict drops it.
    """
    if not defence or not defence.get('defend'):
        return False, 'khong_bao_ve', []
    if not verdict or verdict.get('decision') != 'keep' or verdict.get('reason') not in KEEP_REASONS:
        reason = (verdict or {}).get('reason')
        return False, reason if reason in DROP_REASONS else 'phan_bien_khong_chap_nhan', []
    failed = []
    _, unit = source_labels.get(defence.get('source') or '') or ({}, {})
    quote = squash(defence.get('quote') or '').strip(' .;,').casefold()
    if not unit:
        failed.append('source_not_offered')
    elif not quote or quote not in squash(unit['text']).casefold():
        failed.append('quote_not_verbatim')
    elif _stated_numbers(claim) - _stated_numbers(defence['quote']) - _stated_numbers(question):
        failed.append('number_not_in_quote')
    return not failed, 'kiem_tra_ma' if failed else verdict['reason'], failed


def validate_revision(
    obj: Mapping[str, Any],
    claim_labels: Mapping[str, int],
    source_labels: Mapping[str, tuple[dict[str, Any], dict[str, Any]]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """The first valid edit for each claim label, and the edits refused as malformed.

    A quote names one source label, or two when the claim joined two source sentences; `sources` is always a list. Its
    `lead` (quoted_sentence) is kept as written here and checked against the source when the quote is applied.
    """
    edits = obj.get('edits')
    if not isinstance(edits, list) or len(edits) > 2 * len(claim_labels):
        raise ValueError('Invalid revision edits')
    chosen, refused = {}, []
    for edit in edits:
        if not isinstance(edit, dict):
            raise ValueError('Invalid revision edit')
        label, action, text = edit.get('claim'), edit.get('action'), edit.get('text') or ''
        lead = edit.get('lead') or ''
        sources = edit.get('source')
        sources = [sources] if isinstance(sources, str) else sources if isinstance(sources, list) else []
        # A label or source written as a list or an object is refused like an unknown one.
        reason = ('unknown_claim' if not isinstance(label, str) or label not in claim_labels
                  else 'unknown_action' if action not in REVISION_ACTIONS
                  else 'invalid_text' if not isinstance(text, str) or len(text) > 1200
                  else 'invalid_lead' if not isinstance(lead, str) or len(lead) > 200
                  else 'unknown_source' if action == 'quote' and not (
                      1 <= len(sources) <= 2 and all(isinstance(s, str) and s in source_labels for s in sources)
                      and len(set(sources)) == len(sources))
                  else 'text_with_two_sources' if action == 'quote' and len(sources) > 1 and text.strip()
                  else 'second_edit' if label in chosen else None)
        if reason:
            refused.append({'edit': {k: str(v)[:200] for k, v in edit.items()}, 'reason': reason})
        else:
            quote = action == 'quote'
            chosen[label] = {'action': action, 'sources': sources if quote else [], 'text': text,
                             'lead': lead.strip() if quote else ''}
    return chosen, refused


def validate_additions(
    obj: Mapping[str, Any],
    part_labels: Mapping[str, int],
    source_labels: Mapping[str, tuple[dict[str, Any], dict[str, Any]]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """The first valid addition for each missing part, and those refused; a part without a source gets none."""
    additions = obj.get('additions')
    if not isinstance(additions, list) or len(additions) > 2 * len(part_labels):
        raise ValueError('Invalid coverage additions')
    edits = []
    for item in additions:
        if not isinstance(item, dict):
            raise ValueError('Invalid coverage addition')
        if item.get('source'):
            edits.append({'claim': item.get('part'), 'action': 'quote', 'source': item['source'],
                          'text': item.get('text'), 'lead': item.get('lead')})
    return validate_revision({'edits': edits}, part_labels, source_labels)


def missing_parts(obj: Mapping[str, Any], question: str, answer: str) -> tuple[list[str], list[dict[str, Any]]]:
    """Follow-up questions for the parts an answer left out, and those stage_drift dropped (CHARM).

    A follow-up may carry a name the answer gave, never a number or patient group that neither the question nor the
    answer states. At most MAX_MISSING_PARTS are kept, in the order given.
    """
    parts = obj.get('missing')
    if not isinstance(parts, list):
        raise ValueError('Invalid coverage parts')
    kept, dropped = [], []
    for part in parts:
        if not isinstance(part, str) or not 3 <= len(part.strip()) <= 300:
            raise ValueError('Invalid coverage part')
        part = part.strip()
        drift = stage_drift(question, part, answer)
        if drift:
            dropped.append({'part': part, 'dropped': drift})
        elif part not in kept:
            kept.append(part)
    return kept[:MAX_MISSING_PARTS], dropped


# Words that ask. A part of a question ends where one has been read: "HbA1c 8% tương ứng với glucose bao nhiêu, và mức
# này đã đạt mục tiêu chưa?" asks two things, "Bao lâu cần đánh giá albumin niệu và mức lọc cầu thận?" one.
ASKING = re.compile(r'(?<![^\W\d_])(?:nào|gì|bao nhiêu|bao lâu|bao giờ|thế nào|ra sao|khi nào|ở đâu|ai|có phải|'
                    r'what|which|how|when|why|whether)(?![^\W\d_])|(?<![^\W\d_])(?:không|chưa)\W*$', re.I)
WORD = re.compile(r'[^\W_]+')


def question_parts(question: str) -> list[str]:
    """The parts a question asks, in its order. Commas, semicolons, "và" and question marks end a stretch; a stretch
    joins the next until the joined text holds an asking word, and a last stretch without one joins the part before."""
    parts: list[str] = []
    pending = ''
    for piece in re.split(r'\?+|[,;]\s+|\s+và\s+', question):
        piece = re.sub(r'^và\s+', '', piece.strip(' ,;'))
        if not piece:
            continue
        pending = f'{pending} {piece}'.strip()
        if ASKING.search(piece):
            parts.append(pending)
            pending = ''
    if pending:
        if parts:
            parts[-1] += ' ' + pending
        else:
            parts.append(pending)
    return parts


def part_of(text: str, parts: Sequence[str]) -> int | None:
    """The question part `text` answers: the one sharing most of the words that not every part has, or None when no
    single part leads."""
    if len(parts) < 2:
        return None
    words = [set(WORD.findall(part.casefold())) for part in parts]
    shared = set.intersection(*words)
    said = set(WORD.findall(text.casefold()))
    overlap = [len((w - shared) & said) for w in words]
    best = max(overlap)
    return overlap.index(best) if best and overlap.count(best) == 1 else None


def plan_parts(obj: Mapping[str, Any], question: str) -> tuple[list[str], list[dict[str, Any]]]:
    """The parts of a plan the code keeps, in order: short questions that add no number or patient group the question
    lacks (stage_drift), without repeats, at most MAX_PLAN_PARTS."""
    parts = obj.get('parts')
    if not isinstance(parts, list) or not parts:
        raise ValueError('Invalid plan')
    kept, dropped = [], []
    for part in parts:
        if not isinstance(part, str) or not 3 <= len(part.strip()) <= 300:
            raise ValueError('Invalid plan part')
        part = part.strip()
        drift = stage_drift(question, part)
        if drift:
            dropped.append({'part': part, 'dropped': drift})
        elif part not in kept:
            kept.append(part)
    return kept[:MAX_PLAN_PARTS], dropped


# Words of asking and linking that say nothing of what a part is about.
PART_FILLER = frozenset({'nào', 'gì', 'bao', 'nhiêu', 'lâu', 'thế', 'sao', 'khi', 'không', 'có', 'là', 'và', 'thì',
                         'nên', 'cần', 'được', 'như', 'theo', 'của', 'các', 'những', 'một'})


def covered_parts(text: str, parts: Sequence[str]) -> set[int]:
    """The parts of a plan a sentence answers: those whose own words (the words no other part has, apart from asking
    words) it holds at least half of, up to four. A sentence may answer several parts."""
    if len(parts) < 2:
        return {0} if parts else set()
    words = [set(WORD.findall(part.casefold())) - PART_FILLER for part in parts]
    said = set(WORD.findall(text.casefold()))
    found = set()
    for index, own in enumerate(words):
        own = own - set().union(*(w for j, w in enumerate(words) if j != index))
        if own and len(own & said) >= min(4, (len(own) + 1) // 2):
            found.add(index)
    return found


def plan_states(parts: Sequence[str], claims: Sequence[Mapping[str, Any]]) -> list[str]:
    """Where each part of a plan stands after the gate: 'answered' when a supported claim answers it, 'flagged' when
    only claims shown with a label do, 'missing' when no claim does."""
    states = []
    for index in range(len(parts)):
        statuses = {c.get('status') for c in claims if index in covered_parts(c.get('claim') or '', parts)}
        states.append('answered' if 'supported' in statuses else 'flagged' if statuses else 'missing')
    return states


def in_question_order(lines: Sequence[str], added: Sequence[tuple[str, str]], parts: Sequence[str]) -> list[str]:
    """Answer lines with each added line, given as (text, the follow-up it answers), placed with its question part.

    A group is a top-level line with the lines indented under it; it answers the part part_of finds, and a group whose
    part is unclear goes with the group before it. An added line goes before the first group that answers a later
    part, so the parts read in the order the question asks them; without one, or when its own part is unclear, it
    goes at the end.
    """
    groups: list[list[str]] = []
    for line in lines:
        if groups and line.startswith(' '):
            groups[-1].append(line)
        else:
            groups.append([line])
    order: list[int | None] = []
    for group in groups:
        found = part_of(' '.join(group), parts)
        order.append(found if found is not None else (order[-1] if order else None))
    for text, follow_up in added:
        found = part_of(follow_up, parts)
        at = len(groups)
        if found is not None:
            at = next((i for i, o in enumerate(order) if o is not None and o > found), len(groups))
        groups.insert(at, [text])
        order.insert(at, found)
    return [line for group in groups for line in group]


def _cited(text: str, citations: Sequence[int]) -> str:
    if not citations:
        return text
    marks = ' [' + ', '.join(map(str, citations)) + ']'
    return text[:-1] + marks + text[-1] if text.endswith(('.', '!', '?', ';')) else text + marks


def revised_answer(
    outcome: Mapping[str, Any],
    replacements: Mapping[int, Sequence[tuple[str, int]]],
    deleted: AbstractSet[int],
    added: Sequence[tuple[str, int]] = (),
    question: str = '',
    follow_ups: Sequence[str] = (),
) -> str:
    """Draft text after a revision: a replaced claim holds its source sentences, each with its citation, and a deleted
    one is gone. `replacements` maps a claim index to a list of (sentence, citation id); `added` holds (sentence,
    citation id) pairs that answer parts the draft left out, one line each. With `follow_ups`, the follow-up question
    each added sentence answers, a sentence goes with its part of `question` (in_question_order); else at the end.

    Every other sentence keeps its text, line and depth under a lead-in, and a supported one the citations the gate
    verified. A lead-in line goes with the last claim it introduced (verify.shown_blocks). A clause that a dropped
    neighbour leaves last on its line ends with a full stop instead of a semicolon or comma.
    """
    claims = outcome['claims']
    blocks = verify.claim_blocks(outcome['answer_text'], [v['claim'] for v in claims])
    lines = []
    kept = verify.shown_blocks(blocks, set(range(len(claims))) - set(deleted))
    for block, marker in zip(kept, verify.list_markers(kept, ordered_text=True)):
        parts = []
        for sentence in block['sentences']:
            index = sentence['claim']
            if index in replacements:
                parts += [(quote, [citation]) for quote, citation in replacements[index]]
            elif index is not None and claims[index].get('status') == 'supported':
                parts.append((sentence['text'], claims[index].get('supporting_citations') or []))
            else:
                parts.append((sentence['text'], []))
        text, citations = parts[-1]
        if text.endswith((';', ',')):
            parts[-1] = (text[:-1].rstrip() + '.', citations)
        # A quote ends with a full stop; a clause after it that starts in lowercase continued the replaced one at a
        # semicolon, so the semicolon comes back ("BMI 18,5 đến 22,9 kg/m2; vòng bụng ..."). Claims split there too.
        for position in range(1, len(parts)):
            before, cited = parts[position - 1]
            if parts[position][0][:1].islower() and before.endswith('.'):
                parts[position - 1] = (before[:-1] + ';', cited)
        lines.append('  ' * block['level'] + marker + ' '.join(_cited(t, c) for t, c in parts))
    new = [_cited(text, [citation]) for text, citation in added]
    parts_asked = question_parts(question)
    if len(follow_ups) == len(new) and len(parts_asked) > 1:
        return '\n'.join(in_question_order(lines, list(zip(new, follow_ups)), parts_asked))
    return '\n'.join(lines + new)


def attach_documents(
    docs: list[dict[str, Any]],
    extra: Sequence[dict[str, Any]],
    cited: AbstractSet[int],
) -> tuple[list[dict[str, Any]], dict[int, int]]:
    """The first round's documents and the added ones a quote cites, numbered after the last; and the new numbers.

    Documents left out by the input budget keep their gap in the numbering, so added ones start after the last.
    """
    used = [d for d in extra if d['citation_id'] in cited]
    base = max((d['citation_id'] for d in docs), default=0)
    renumber = {d['citation_id']: base + k for k, d in enumerate(used, 1)}
    return docs + [{**d, 'citation_id': renumber[d['citation_id']]} for d in used], renumber


def revision_gain(before: Mapping[str, Any], after: Mapping[str, Any], repeats: int = 0) -> tuple[bool, str]:
    """Whether a revised draft replaces the first one, and why.

    It must have claims, fail no check on the whole draft that the first passed, hold no more conflicts and no fewer
    supported claims, and do better on one of: supported claims, conflicts, unconfirmed claims, failed draft checks.
    Supported claims are never edited, so a draft that only drops claims drops unconfirmed or conflicting ones.
    `repeats` supported claims were dropped because another claim states them (repeated_claims): they are not counted
    as lost, and a draft that loses nothing else by dropping them is kept.
    """
    check, first = after.get('check') or {}, before.get('check') or {}
    if check.get('abstained') or not after.get('claims'):
        return False, 'no_claims'
    if set(check.get('reasons') or ()) - set(first.get('reasons') or ()):
        return False, 'new_draft_check'
    old, new = claim_counts(before), claim_counts(after)
    old['supported'] -= repeats
    if new['conflict'] > old['conflict']:
        return False, 'more_conflicts'
    if new['supported'] < old['supported']:
        return False, 'fewer_supported'

    def rank(counts: Mapping[str, int], found: Mapping[str, Any]) -> tuple[int, int, int, int]:
        return (counts['supported'], -counts['conflict'], -counts['unconfirmed'],
                -len(found.get('reasons') or ()))
    if rank(new, check) < rank(old, first) or rank(new, check) == rank(old, first) and not repeats:
        return False, 'no_gain'
    return (True, 'improved') if rank(new, check) > rank(old, first) else (True, 'repeats_dropped')


def cover_gain(before: Mapping[str, Any], after: Mapping[str, Any]) -> tuple[bool, str]:
    """Whether a draft with added source sentences replaces the one before, and why.

    The additions must raise the number of supported claims, add no conflict and no unconfirmed claim, and fail no
    check on the whole draft that the draft before passed.
    """
    check, first = after.get('check') or {}, before.get('check') or {}
    if check.get('abstained') or not after.get('claims'):
        return False, 'no_claims'
    if set(check.get('reasons') or ()) - set(first.get('reasons') or ()):
        return False, 'new_draft_check'
    old, new = claim_counts(before), claim_counts(after)
    if new['conflict'] > old['conflict']:
        return False, 'more_conflicts'
    if new['unconfirmed'] > old['unconfirmed']:
        return False, 'more_unconfirmed'
    if new['supported'] <= old['supported']:
        return False, 'no_gain'
    return True, 'added'


def _candidate_blocks(
    items: Sequence[tuple[str, int, str]],
    candidates: Mapping[int, Sequence[tuple[dict[str, Any], dict[str, Any]]]],
    per_item: int,
) -> tuple[list[str], dict[str, tuple[dict[str, Any], dict[str, Any]]]]:
    """Lines of the candidate source units under each labelled item, and the source labels (S1, ...) they use."""
    source_labels, keys, blocks = {}, {}, []
    for label, index, text in items:
        lines = [f'{label}: {text}']
        for doc, unit in candidates[index][:per_item]:
            key = (doc['citation_id'], unit['index'])
            if key not in keys:
                keys[key] = f'S{len(keys) + 1}'
                source_labels[keys[key]] = (doc, unit)
            facts = ', '.join((str(doc['citation_id']), LANGUAGE_WORDS.get(unit_language(doc, unit), 'tiếng Anh'),
                               KIND_WORDS.get(unit['kind'], 'câu')))
            lines.append(f"{keys[key]} [{facts}] Mục: {doc['title'].rsplit(' / ', 1)[-1]} | {squash(unit['text'])}")
        blocks.append('\n'.join(lines))
    return blocks, source_labels


def revision_prompt(
    question: str,
    outcome: Mapping[str, Any],
    targets: Sequence[int],
    candidates: Mapping[int, Sequence[tuple[dict[str, Any], dict[str, Any]]]],
    per_claim: int,
) -> tuple[str, dict[str, int], dict[str, tuple[dict[str, Any], dict[str, Any]]]]:
    """User message of the revision call, the claim labels (Y1, ...) and the source labels (S1, ...)."""
    claims = outcome['claims']
    claim_labels = {f'Y{k}': index for k, index in enumerate(targets, 1)}
    label_of = {index: label for label, index in claim_labels.items()}
    draft = []
    for index, verdict in enumerate(claims):
        status = STATUS_WORDS.get(verdict.get('status'), 'chưa kiểm chứng')
        draft.append(f"- ({label_of[index] + ', ' if index in label_of else ''}{status}) {verdict['claim']}")
    items = [(label, index, f"({STATUS_WORDS.get(claims[index].get('status'), 'chưa kiểm chứng')}) "
                            f"{claims[index]['claim']}") for label, index in claim_labels.items()]
    blocks, source_labels = _candidate_blocks(items, candidates, per_claim)
    user = (f'CÂU HỎI: {question}\n\nBẢN NHÁP:\n' + '\n'.join(draft) + '\n\nCÂU NGUỒN ỨNG VIÊN:\n\n'
            + '\n\n'.join(blocks))
    return user, claim_labels, source_labels


def cover_prompt(
    question: str,
    answer: str,
    parts: Sequence[str],
    candidates: Mapping[int, Sequence[tuple[dict[str, Any], dict[str, Any]]]],
    per_part: int,
) -> tuple[str, dict[str, int], dict[str, tuple[dict[str, Any], dict[str, Any]]]]:
    """User message of the coverage call, the part labels (V1, ...) and the source labels (S1, ...)."""
    part_labels = {f'V{k}': index for k, index in enumerate(range(len(parts)), 1)}
    blocks, source_labels = _candidate_blocks([(label, index, parts[index]) for label, index in part_labels.items()],
                                              candidates, per_part)
    user = (f'CÂU HỎI: {question}\n\nCÂU TRẢ LỜI HIỆN CÓ:\n{answer}\n\nVẾ CÒN THIẾU VÀ CÂU NGUỒN ỨNG VIÊN:\n\n'
            + '\n\n'.join(blocks))
    return user, part_labels, source_labels


def guard_display(
    question: str,
    display: dict[str, Any],
    documents: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Last check on everything the interface shows: answer, per-claim evidence, quotes and source texts.

    It can only remove content. A question about a person, a minor or a pregnancy never receives dose
    statements, even verified ones. Otherwise dose statements are shown only when the displayed answer states a
    dose itself or the question asks what the documents say. When they are not allowed, dose-bearing quotes, claim
    evidence and source texts are withheld (dose_content_allowed is False). The rule reads every displayed claim,
    so it holds under the annotate policy, where claims that did not pass are displayed too.
    """
    state = display['state']
    if state == 'scope_route':
        return display
    context = sensitive_context(question)
    answer = ' '.join(s['text'] for block in display.get('blocks') or [] for s in block['sentences'])
    answer_doses = state in ANSWER_STATES and dose_payload(answer)
    if context and answer_doses:
        return {'state': 'scope_route', 'reason': 'sensitive_dose_output', 'message': ROUTE_MESSAGES[context],
                'withheld_citations': [d['citation_id'] for d in documents], 'dose_content_allowed': False}
    allowed = context is None and (bool(answer_doses) or document_lookup(question))
    if allowed:
        return {**display, 'dose_content_allowed': True}
    withheld = [d['citation_id'] for d in documents if dose_payload(d['text'])]
    guarded = {**display, 'dose_content_allowed': False}
    if withheld:
        guarded.update(withheld_citations=withheld,
                       spans={c: v for c, v in (display.get('spans') or {}).items() if int(c) not in withheld})
        if 'quotes' in display:
            guarded['quotes'] = [q for q in display['quotes'] if q['citation_id'] not in withheld]
        if display.get('blocks'):
            guarded['blocks'] = [{**block, 'sentences': [
                {**s, 'evidence': [e for e in s.get('evidence', []) if e['citation_id'] not in withheld]}
                for s in block['sentences']]} for block in display['blocks']]
    return guarded


def lexical_view(chunks: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """Chunks as the lexical index reads them: section path and text, as the generator sees a document.

    The text of a subsection often omits what its heading says. The outpatient glucose-monitoring chunk of the
    guideline never writes "ngoại trú" (outpatient), only its heading does, so a question on outpatients ranked it
    ninth behind five rows of the inpatient table. The dense index is frozen without headings and stays as it is.
    """
    return [{'chunk_id': c['chunk_id'], 'text': ' / '.join(c['section_path']) + ' ' + c['text']} for c in chunks]


def document(chunk: Mapping[str, Any], citation_id: int, score: float) -> dict[str, Any]:
    return {'citation_id': citation_id, 'chunk_id': chunk['chunk_id'], 'document_id': chunk['document_id'],
            'source_label': source_label(chunk['document_id']), 'title': ' / '.join(chunk['section_path']),
            'url': chunk['source_url'], 'language': chunk['language'], 'currency_status': chunk['currency_status'],
            'text': chunk['text'], 'retrieval_score': float(score), 'pages': source_pages(chunk['source_spans']),
            'regions': source_regions(chunk['source_spans'])}


def quote_spans(quotes: Sequence[Mapping[str, Any]]) -> dict[int, list[list[int]]]:
    spans: dict[int, list[list[int]]] = {}
    for quote in quotes:
        spans.setdefault(quote['citation_id'], []).append([quote['start'], quote['end']])
    return spans


def merge_spans(*groups: Mapping[int, Sequence[Sequence[int]]]) -> dict[int, list[list[int]]]:
    merged: dict[int, list[list[int]]] = {}
    for group in groups:
        for cid, spans in group.items():
            merged.setdefault(cid, []).extend([list(span) for span in spans])
    return merged


def answer_display(
    outcome: Mapping[str, Any],
    selection: Sequence[Mapping[str, Any]],
    documents: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """What a judged draft may show before guard_display: its verified claims, exact source quotes, or both.

    A draft shown without its unconfirmed claims also lists exact source quotes, so the points it
    leaves out can still be read in the source's own words.
    """
    display = {'state': outcome['state'], 'reason': outcome['reason'], 'claims_total': len(outcome['claims']),
               'claims_supported': sum(c['label'] == 'supported' for c in outcome['claims'])}
    if outcome['state'] == 'verified_answer':
        display.update(blocks=outcome['blocks'], spans=outcome['spans'])
        if not outcome.get('omitted_claims'):
            return display
        display['omitted_claims'] = outcome['omitted_claims']
    quotes = verify.source_quotes(selection, documents, shown=display.get('spans'))
    display.update(quotes=quotes, spans=merge_spans(display.get('spans') or {}, quote_spans(quotes)))
    return display


def annotated_display(
    outcome: Mapping[str, Any],
    selection: Sequence[Mapping[str, Any]],
    documents: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """The whole draft with a label on each claim, before guard_display (annotate policy).

    'verified_answer' when every claim passed and no check on the whole draft failed, else 'flagged_answer': the
    same text with the claims that did not pass labelled and the related source passage beside them. Only an
    abstention or a draft without text falls back to exact source quotes. `strict_state` records what the strict
    policy would have shown, so both policies can be compared on one run.
    """
    review = outcome.get('review')
    if not review or not any(s['status'] for b in review['blocks'] for s in b['sentences']):
        display = answer_display({**outcome, 'state': outcome['state'] if outcome['state'] == 'abstain' else 'fallback'},
                                 selection, documents)
        return {**display, 'policy': 'annotate'}
    counts = review['counts']
    checks = list((outcome.get('check') or {}).get('reasons') or [])
    total = sum(counts.values())
    clean = counts['supported'] == total and not checks
    if clean:
        reason = 'all_claims_supported'
    elif counts['unchecked'] == total:
        reason = outcome['reason'] if outcome['state'] == 'fallback' else 'not_checked'
    else:
        reason = 'claims_flagged' if counts['supported'] < total else 'draft_checks'
    unverified_dose = any(s['status'] not in (None, 'supported') and dose_payload(s['text'])
                          for b in review['blocks'] for s in b['sentences'])
    return {'state': 'verified_answer' if clean else 'flagged_answer', 'reason': reason, 'policy': 'annotate',
            'blocks': review['blocks'], 'spans': review['spans'], 'claims_total': total,
            'claims_supported': counts['supported'], 'claims_unconfirmed': counts['unconfirmed'],
            'claims_conflict': counts['conflict'], 'claims_unchecked': counts['unchecked'], 'checks': checks,
            'unverified_dose': unverified_dose, 'strict_state': outcome['state'], 'strict_reason': outcome['reason']}


class Retriever:
    def __init__(self, root: str | Path, encoder: Any = None) -> None:
        self.root = Path(root)
        self.chunks = load_corpus(root)
        self.by_id = {c['chunk_id']: c for c in self.chunks}
        # Web navigation stubs of the release ("In this section:", "Calculate your BMI with this online tool.", the
        # NIDDK clinical-trials notice) state nothing a question can ask; they are never returned, so they take no
        # slot of the top k. They stay in the release and its frozen index.
        self.navigation = frozenset(c['chunk_id'] for c in self.chunks if is_boilerplate_cta(c['text']))
        # `bm25` reads the text alone, as the frozen safety contexts were built; retrieval reads headings too.
        self.bm25 = BM25(self.chunks)
        self.lexical = BM25(lexical_view(self.chunks))
        self.encoder = encoder
        folder = self.root / INDEX_DIR
        index, run = read_json(folder / 'index.json'), read_json(folder / 'run.json')
        if digest(folder / 'run.json') != index['run_sha256']:
            raise ValueError('Index run record changed')
        for name in ('sentence_windows.windows.jsonl', 'sentence_windows.vectors.npy'):
            if digest(folder / name) != run['artifact_sha256'][name]:
                raise ValueError(f'Index file changed: {name}')
        self.embedding_revision = index['model_revision']
        self.windows = read_rows(folder / 'sentence_windows.windows.jsonl')
        if any(w['chunk_id'] not in self.by_id for w in self.windows):
            raise ValueError('Index references an inactive chunk')
        self.vectors: Any = None
        self.english_headings: tuple[list[str], Any] | None = None

    def query_vector(self, query: str) -> Any:
        if self.encoder is None:
            raise RuntimeError('Dense and hybrid retrieval need the E5 encoder')
        import numpy as np
        vector = self.encoder.encode_query(query)
        if vector.shape != (768,) or not np.isfinite(vector).all():
            raise ValueError('Invalid query embedding')
        return vector

    def dense(self, query: str, vector: Any = None) -> list[dict[str, Any]]:
        import numpy as np
        vector = self.query_vector(query) if vector is None else vector
        if self.vectors is None:
            vectors = np.load(self.root / INDEX_DIR / 'sentence_windows.vectors.npy', allow_pickle=False)
            if vectors.shape != (len(self.windows), 768) or not np.isfinite(vectors).all():
                raise ValueError('Invalid frozen vector index')
            self.vectors = vectors
        return self.retrievable_hits(rank_parents(self.vectors @ vector, self.windows, top_k=len(self.chunks)))

    def retrievable(self, chunk_ids: Iterable[str]) -> list[str]:
        """`chunk_ids` without the navigation stubs, in their order (for retrievers outside this class)."""
        return [c for c in chunk_ids if c not in self.navigation]

    def retrievable_hits(self, hits: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        """Ranked hits without the navigation stubs."""
        return [hit for hit in hits if hit['chunk_id'] not in self.navigation]

    def search(
        self,
        question: str,
        method: str = 'hybrid',
        top_k: int = 10,
        query: str | None = None,
    ) -> list[dict[str, Any]]:
        if method not in METHODS or not 1 <= top_k <= 20:
            raise ValueError('Unsupported retrieval configuration')
        query = question if query is None else query
        lexical = self.retrievable_hits(self.lexical.search(query, top_k=len(self.chunks))) if method != 'dense' else []
        vector = self.query_vector(query) if method != 'bm25' else None
        dense = self.dense(query, vector) if method != 'bm25' else []
        if method == 'hybrid':
            ranked = reciprocal_rank_fusion([[h['chunk_id'] for h in lexical], [h['chunk_id'] for h in dense]],
                                            top_k=len(self.chunks))
        else:
            ranked = lexical or dense
        # Source scope comes from the user's question, never from a rewritten query.
        scope = requested_source(question)
        hits = filter_source(ranked, self.by_id, scope)[:top_k]
        return self._with_english(hits, dense, vector, query, scope, top_k)

    def _heading_ranking(self, vector: Any) -> list[str]:
        """English chunks by E5 similarity of their section headings; the headings are encoded once per session."""
        if self.english_headings is None:
            english = [c for c in self.chunks if c['language'] == 'en' and c['chunk_id'] not in self.navigation]
            self.english_headings = ([c['chunk_id'] for c in english],
                                     self.encoder.encode_passages([' / '.join(c['section_path']) for c in english]))
        ids, vectors = self.english_headings
        scores = vectors @ vector
        return [ids[i] for i in sorted(range(len(ids)), key=lambda i: (-float(scores[i]), ids[i]))]

    def _with_english(
        self,
        hits: list[dict[str, Any]],
        dense: Sequence[Mapping[str, Any]],
        vector: Any,
        query: str,
        scope: str | None,
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Fill ENGLISH_SLOTS of the results with the best English chunks by E5 for a Vietnamese query.

        English chunks are ranked by their text windows and by their section headings, fused. Retrieval does not
        certify a translated answer: that remains the claim gate's job. If the translation contract fails, English
        evidence can still be read as exact source quotes. Explicit source scope still applies.
        """
        if not dense or language(query) != 'vi':
            return hits
        present = {h['chunk_id'] for h in hits}
        # Keep at least the best original hit. A small top_k must never grow beyond its budget.
        slots = min(ENGLISH_SLOTS, max(0, top_k - 1)) - sum(
            self.by_id[c]['language'] == 'en' for c in present)
        windows = [h['chunk_id'] for h in dense if self.by_id[h['chunk_id']]['language'] == 'en']
        headings = self._heading_ranking(vector)
        fused = reciprocal_rank_fusion([windows, headings], top_k=len(windows) + len(headings))
        english = [h for h in filter_source(fused, self.by_id, scope) if h['chunk_id'] not in present]
        if slots < 1 or not english:
            return hits
        added = english[:slots]
        kept = list(hits)
        while len(kept) + len(added) > top_k:
            # Existing English hits count toward the reservation and must not be evicted by it.
            remove = next(i for i in range(len(kept) - 1, 0, -1)
                          if self.by_id[kept[i]['chunk_id']]['language'] != 'en')
            kept.pop(remove)
        return kept + added


class RequestSlots:
    """A lock with `size` holders; locked() is true when every slot is taken, as a Lock with one holder."""

    def __init__(self, size: int) -> None:
        self.size, self._free, self._guard = size, size, threading.Lock()

    def acquire(self) -> bool:
        """Take a slot without waiting; False when every slot is taken."""
        with self._guard:
            if not self._free:
                return False
            self._free -= 1
            return True

    def release(self) -> None:
        with self._guard:
            if self._free == self.size:
                raise RuntimeError('Released more request slots than were taken')
            self._free += 1

    def locked(self) -> bool:
        return not self._free


class ResearchSession:
    def __init__(
        self,
        root: str | Path,
        generator: Any = None,
        encoder: Any = None,
        gate: Any = None,
        local_results: str | Path | None = None,
        drive_results: str | Path | None = None,
        model_identity: dict[str, Any] | None = None,
        default_reasoning: str = 'off',
        runtime_info: dict[str, Any] | None = None,
        display_policy: str = 'annotate',
        workers: int = 1,
        full_trace: bool = False,
    ) -> None:
        self.root = Path(root)
        self.manifest = verify_bundle(root) if (self.root / 'bundle_manifest.json').is_file() else None
        # full_trace (the demo) keeps every model call's input, reasoning and output and every judged draft in
        # result['agent_trace']; the gate's translator and judge share the traced generator, so their calls are kept.
        self.recorder = AgentRecorder() if full_trace and generator is not None else None
        if self.recorder is not None:
            generator = TracedGenerator(generator, self.recorder)
        self.generator, self.gate = generator, gate
        self.retriever = Retriever(root, encoder)
        self.local_results = Path(local_results) if local_results else None
        self.drive_results = Path(drive_results) if drive_results else self.local_results
        self.model_identity = model_identity or {}
        if VOLATILE_KEYS & set(self.model_identity):
            raise ValueError('Model identity must hold only output-deciding settings; pass load and GPU facts '
                             'as runtime_info')
        self.runtime_info = runtime_info or {}
        if default_reasoning not in REASONING:
            raise ValueError(f'Unknown reasoning level: {default_reasoning}')
        self.default_reasoning = default_reasoning
        if display_policy not in DISPLAY_POLICIES:
            raise ValueError(f'Unknown display policy: {display_policy}')
        self.display_policy = display_policy
        # Requests that may run at once. The demo answers one; a benchmark with a generator serving several
        # sequences (vLLM) answers `workers` questions in parallel threads.
        if not isinstance(workers, int) or workers < 1:
            raise ValueError('workers must be a positive integer')
        self.workers = workers
        self.lock = RequestSlots(workers)
        # Where the request running in this thread sends a draft while it is written (answer's on_text).
        self._stream = threading.local()
        self._translator = self._judge = None
        if gate is not None and generator is not None:
            self._translator = verify.GeneratorTranslator(generator)
            gate.attach_translator(self._translator)
            self._judge = verify.GeneratorJudge(generator)
            gate.attach_judge(self._judge)

    @contextmanager
    def busy(self) -> Iterator[None]:
        if not self.lock.acquire():
            raise RuntimeError('Hệ thống đang xử lý một yêu cầu khác, vui lòng chờ.')
        try:
            yield
        finally:
            self.lock.release()

    @contextmanager
    def request_memory(self) -> Iterator[None]:
        """Translations, meaning judgments and claim judgments are reused within one request, never across requests.

        A revised or repaired draft is judged again, mostly on claims already translated; translation decodes
        greedily, so a stored result is the one a new call would give. Each request still pays for its own, so the
        cost of every method stays its own.
        """
        helpers = [h for h in (self._translator, self._judge) if h is not None]
        for helper in helpers:
            helper.memo = {}
        try:
            yield
        finally:
            for helper in helpers:
                helper.memo = None

    @property
    def annotate(self) -> bool:
        return self.display_policy == 'annotate'

    def gate_identity(self) -> dict[str, Any] | None:
        if self.gate is None:
            return None
        return {**self.gate.identity(), 'answer_repair': REPAIR_POLICY[self.display_policy],
                'display_policy': self.display_policy}

    def _unverified(
        self,
        reason: str,
        generated: Mapping[str, Any],
        error: Exception | None = None,
    ) -> dict[str, Any]:
        """Outcome of a draft no verifier judged. Annotate still shows it, every claim labelled as not checked."""
        outcome: dict[str, Any] = {'state': 'fallback', 'reason': reason, 'claims': [], 'blocks': None, 'spans': {}}
        if error is not None:
            outcome['error'] = str(error)[:300]
        if self.annotate:
            review = verify.unchecked_review(generated['raw_answer'])
            if review:
                outcome.update(review=review, abstained_parts=review.pop('abstained_parts'))
        return outcome

    def _verify_answer(
        self,
        question: str,
        model_question: str,
        generated: Mapping[str, Any],
        selection: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """A rejected verifier input leaves exact sources available; resource exceptions still stop the request."""
        try:
            outcome = self.gate.verify(question, model_question, generated['raw_answer'], generated['complete'],
                                       selection, review=self.annotate)
        except ValueError as error:
            outcome = self._unverified('verification_unavailable', generated, error)
        if self.recorder is not None:
            # The calls the gate made for this draft are named first, so a live view lists them before the judgment.
            for record in outcome.get('model_calls') or []:
                if record.get('call'):
                    self.recorder.named(record['call'], record.get('stage'))
            self.recorder.add('verification', **draft_judgment(generated['raw_answer'], outcome))
        return outcome

    def _entails(self, pairs: Sequence[tuple[str, str]]) -> list[bool]:
        """Whether the gate's NLI reads each premise as entailing its hypothesis, by its entailment threshold.

        Used only to drop a claim another claim states (restated_claims): a failed or malformed scoring keeps them all.
        """
        try:
            scores = self.gate.backend.probabilities([nli_pair(premise, claim) for premise, claim in pairs])
        except ValueError:
            return [False] * len(pairs)
        if len(scores) != len(pairs):
            return [False] * len(pairs)
        return [len(probs) == 3 and probs[0] >= ENTAIL_MIN and probs[0] >= max(probs) for probs in scores]

    def judged_display(
        self,
        outcome: Mapping[str, Any],
        selection: Sequence[Mapping[str, Any]],
        documents: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Display of a judged draft under this session's policy, before guard_display."""
        build = annotated_display if self.annotate else answer_display
        return build(outcome, selection, documents)

    def _english_only_draft(
        self,
        raw_answer: str | None,
        selection: Sequence[Mapping[str, Any]],
    ) -> bool:
        """Whether the draft cites only English documents while no checked translation path is attached.

        A rewrite would again state English evidence in Vietnamese, which the gate can then not compare with it.
        """
        if self.gate.translator is not None:
            return False
        languages = {d['citation_id']: d.get('language') for d in selection}
        cited = [languages.get(c) for c in cited_ids(raw_answer or '')]
        return bool(cited) and all(language == 'en' for language in cited)

    def _repair_answer(
        self,
        question: str,
        model_question: str,
        messages: Sequence[Mapping[str, str]],
        selection: Sequence[Mapping[str, Any]],
        generated: dict[str, Any],
        outcome: dict[str, Any],
        calls: list[dict[str, Any]],
        trace: list[dict[str, Any]],
        timed: Callable[[str, Callable[[], Any]], Any],
        reasoning: str,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
        """One new draft from unchanged evidence, accepted only by the same verifier; preserve both attempts.

        Under the annotate policy a draft with failed claims is displayed as written, so only a draft cut off at the
        token limit or an empty one is rewritten, and the rewrite is kept when it is complete and has claims.
        """
        exhausted = (not generated['complete'] and generated.get('stop_reason') == 'output_token_limit')
        empty = (generated['complete'] and generated.get('stop_reason') == 'eos'
                 and not generated['raw_answer'].strip())
        cut_short = (exhausted or empty) and outcome['reason'] == 'deterministic_checks'
        failed_checks = not self.annotate and generated['complete'] and outcome['reason'] in REPAIR_REASONS
        if (self.gate is None or not self.gate.contract['passed'] or not selection
                or generated.get('stop_reason') in RESOURCE_STOPS
                or outcome['state'] != 'fallback' or not (cut_short or failed_checks)):
            return generated, outcome, None
        if self._english_only_draft(generated['raw_answer'], selection):
            trace.append({'stage': 'repair', 'skipped': 'no_translation_path'})
            return generated, outcome, None
        repair_messages = [dict(m) for m in messages]
        repair_messages[0]['content'] += '\n' + REPAIR_NOTE
        # Resource stops are not eligible. Only a normal token limit or empty EOS uses a shorter retry.
        repair_reasoning = 'off' if exhausted or empty else reasoning
        if self.generator.count_tokens(repair_messages, repair_reasoning) > INPUT_BUDGET:
            trace.append({'stage': 'repair', 'skipped': 'input_budget'})
            return generated, outcome, None
        tokens = REPAIR_TOKENS if repair_reasoning == 'off' else None
        repaired = timed('repair', lambda: self.generator.generate(repair_messages, reasoning=repair_reasoning,
                                                                   max_new_tokens=tokens,
                                                                   **self._streaming('answer_repair')))
        calls.append({'stage': 'answer_repair', **{k: v for k, v in repaired.items()
                                                if k not in ('raw_answer', 'reasoning_text')}})
        repaired = self._fix_script(repaired, calls, trace)
        checked = timed('verify_repair', lambda: self._verify_answer(question, model_question, repaired, selection))
        calls.extend(checked.get('model_calls', []))
        accepted = checked['state'] == 'verified_answer' or (
            self.annotate and repaired['complete'] and bool((checked.get('review') or {}).get('blocks')))
        record = {'policy': REPAIR_POLICY[self.display_policy], 'accepted': accepted,
                  'trigger': 'output_token_limit' if exhausted else 'empty_answer' if empty else outcome['reason'],
                  'initial_complete': generated['complete'], 'initial_stop_reason': generated.get('stop_reason'),
                  'repair_reasoning': repair_reasoning,
                  'initial_answer': generated['raw_answer'],
                  'initial_verification': {k: v for k, v in outcome.items() if k not in RECORD_OMITS},
                  'repaired_answer': repaired['raw_answer'],
                  'repaired_verification': {k: v for k, v in checked.items() if k not in RECORD_OMITS}}
        trace.append({'stage': 'repair', 'accepted': accepted, 'reason': checked['reason']})
        return (repaired, checked, record) if accepted else (generated, outcome, record)

    def status(self) -> dict[str, Any]:
        chunks = self.retriever.chunks
        translation = (self.gate.contract.get('translation') or {}) if self.gate is not None else {}
        return {'generator': self.model_identity if self.generator is not None else None,
                'runtime': self.runtime_info, 'dense_retrieval': self.retriever.encoder is not None,
                'verifier_contract_passed': self.gate.contract['passed'] if self.gate is not None else None,
                'translation_contract_passed': translation.get('passed'),
                'judge_contract_passed': ((self.gate.contract.get('judge') or {}).get('passed')
                                          if self.gate is not None else None),
                'gate': self.gate_identity(),
                'router': ROUTER_VERSION if self.generator is not None else 'keyword',
                'chunks': len(chunks), 'documents': len({c['document_id'] for c in chunks}),
                'languages': dict(Counter(c['language'] for c in chunks)),
                'default_reasoning': self.default_reasoning, 'display_policy': self.display_policy}

    def route(
        self,
        question: str,
        trace: list[dict[str, Any]] | None = None,
        calls: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Keyword policy routes, then the generator's policy label when no keyword route matched.

        The model label can only add a fixed limitation message. A failed or invalid label stops the request
        with its own message instead of being read as in scope.
        """
        keyword = route_question(question)
        result = {**keyword, 'keyword_route': keyword['route'], 'model_route': None,
                  'method': ROUTER_VERSION if self.generator is not None else keyword['method']}
        if keyword['route'] or self.generator is None:
            return result
        try:
            label = self._generate_json(POLICY_SYSTEM, f'CÂU HỎI: {question}', calls, 'policy').get('route')
            if label not in POLICY_LABELS:
                raise ValueError('Invalid policy label')
        except ValueError as error:
            if trace is not None:
                trace.append({'stage': 'policy', 'fallback': str(error)[:200]})
            result.update(route='policy_unavailable', matched=['policy_unavailable'], model_route='unavailable')
            return result
        if trace is not None:
            trace.append({'stage': 'policy', 'label': label})
        result['model_route'] = label
        # These labels are defined by a specific person, a minor or a current pregnancy. The model reads the question;
        # the code checks that one is named (sensitive_context), so a general question about a dose in the documents
        # ("liều vitamin D bao nhiêu mỗi ngày") is answered from them. Any of the three counts: "cháu tôi học lớp 3"
        # names a person and is a child.
        if label in PERSON_ROUTES and sensitive_context(question) is None:
            result['person_check'] = 'no_person_named'
            if trace is not None:
                trace.append({'stage': 'policy', 'label': 'none', 'dropped': label, 'reason': 'no_person_named'})
            return result
        if label != 'none':
            result.update(route=label, matched=[label])
        return result

    def answer(
        self,
        question: str,
        mode: str = 'basic',
        method: str = 'hybrid',
        top_k: int = 8,
        reasoning: str | None = None,
        on_stage: Callable[[str, str], None] | None = None,
        on_text: Callable[[str, str], None] | None = None,
        on_event: Callable[[int, dict[str, Any], Any], None] | None = None,
    ) -> dict[str, Any]:
        """Answer one question. `on_stage(stage, state)` reports progress; `on_text(stage, text)` gets each draft
        ('answer', 'answer_repair', 'answer_revision') while it is written, hidden reasoning included, when the
        generator streams (its `streams` attribute). With full_trace, `on_event(number, event, detail)` sees each
        event of result['agent_trace'] as it happens (AgentRecorder)."""
        reasoning = reasoning or self.default_reasoning
        if not isinstance(question, str) or not question.strip() or len(question) > 3000:
            raise ValueError('Câu hỏi cần có nội dung và không quá 3.000 ký tự.')
        if mode not in MODES or reasoning not in REASONING:
            raise ValueError('Unsupported answer configuration')
        encoder = self.retriever.encoder
        if method != 'bm25' and encoder is None:
            raise ValueError('Tìm kiếm dense và hybrid cần mô hình E5; hãy chọn BM25.')
        question = question.strip()
        if method != 'bm25' and hasattr(encoder, 'query_fits') and not encoder.query_fits(question):
            raise ValueError(QUERY_TOO_LONG)
        notify = on_stage or (lambda *args: None)
        with self.busy(), self.request_memory():
            self._stream.sink = on_text
            if self.recorder is not None:
                self.recorder.start(on_event)
            try:
                result = self._answer(question, mode, method, int(top_k), reasoning, notify)
            finally:
                self._stream.sink = None
                events = self.recorder.stop() if self.recorder is not None else None
            if events is not None:
                result['agent_trace'] = agent_events(events, result['model_calls'])
            return result

    def _streaming(self, stage: str) -> dict[str, Any]:
        """generate() options that pass a draft to the caller while it is written; none when the caller did not ask or
        the generator cannot stream."""
        sink = getattr(self._stream, 'sink', None)
        if sink is None or not getattr(self.generator, 'streams', False):
            return {}
        return {'on_text': lambda text: sink(stage, text)}

    def _fix_script(
        self,
        generated: dict[str, Any],
        calls: list[dict[str, Any]],
        trace: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """The draft with each line holding characters of another script or an English phrase rewritten in Vietnamese
        (SCRIPT_SYSTEM);
        a rewrite that changes anything else is refused and the line stays, so the gate still labels it."""
        lines = generated['raw_answer'].split('\n')
        marked = [i for i, line in enumerate(lines) if needs_script_fix(line)]
        if not marked or not generated['complete']:
            return generated
        user = json.dumps({'lines': [lines[i] for i in marked]}, ensure_ascii=False)
        try:
            rewrites = self._generate_json(SCRIPT_SYSTEM, user, calls, 'script_repair').get('lines')
        except ValueError as error:
            trace.append({'stage': 'script_repair', 'lines': len(marked), 'accepted': 0, 'error': str(error)[:200]})
            return generated
        if not isinstance(rewrites, list) or len(rewrites) != len(marked):
            rewrites = [None] * len(marked)
        fixed = [i for i, rewrite in zip(marked, rewrites) if script_fixed(lines[i], rewrite)]
        for i, rewrite in zip(marked, rewrites):
            if i in fixed:
                lines[i] = rewrite
        trace.append({'stage': 'script_repair', 'lines': len(marked), 'accepted': len(fixed)})
        return {**generated, 'raw_answer': '\n'.join(lines)} if fixed else generated

    def _generate_json(
        self,
        system: str,
        user_text: str,
        calls: list[dict[str, Any]] | None = None,
        stage: str | None = None,
        max_new_tokens: int = JSON_CALL_TOKENS,
    ) -> dict[str, Any]:
        """One JSON call. The call is recorded before parsing, so a failed call still counts toward cost."""
        response = self.generator.generate([{'role': 'system', 'content': system}, {'role': 'user', 'content': user_text}],
                                           reasoning='off', max_new_tokens=max_new_tokens)
        if calls is not None:
            calls.append({'stage': stage, **{k: v for k, v in response.items() if k not in ('raw_answer', 'reasoning_text')},
                          'output': response['raw_answer']})
        if not response['complete']:
            raise ValueError('Agent JSON output was truncated')
        return parse_object(response['raw_answer'])

    def _plan(self, question: str, calls: list[dict[str, Any]], trace: list[dict[str, Any]]) -> dict[str, Any]:
        """The parts of the question, in its order (PLAN_POLICY). A failed call falls back to the parts the asking
        words mark (question_parts), so a plan always exists."""
        try:
            parts, dropped = plan_parts(self._generate_json(PLAN_SYSTEM, f'CÂU HỎI: {question}', calls, 'plan'),
                                        question)
            source = 'model'
        except ValueError as error:
            parts, dropped, source = question_parts(question)[:MAX_PLAN_PARTS], [], 'question_split'
            trace.append({'stage': 'plan', 'fallback': str(error)[:200]})
        parts = parts or [question]
        plan = {'policy': PLAN_POLICY, 'source': source, 'parts': parts, 'dropped': dropped,
                'states': ['pending'] * len(parts)}
        trace.append({'stage': 'plan', 'parts': parts, 'source': source})
        return plan

    def _fuse_parts(self, rankings: Sequence[Sequence[Mapping[str, Any]]], top_k: int) -> list[dict[str, Any]]:
        """Documents of a planned question: the fusion of the question's ranking (first) and each part's, holding the
        best PASSAGES_PER_PART passages of every part, in fused order."""
        fused = reciprocal_rank_fusion([[h['chunk_id'] for h in r] for r in rankings],
                                       top_k=max(top_k, sum(len(r) for r in rankings)))
        order = [h['chunk_id'] for h in fused]
        scores = {h['chunk_id']: h['score'] for h in fused}
        kept: list[str] = []
        for ranking in rankings[1:]:
            for hit in ranking[:PASSAGES_PER_PART]:
                if hit['chunk_id'] not in kept and len(kept) < top_k:
                    kept.append(hit['chunk_id'])
        for chunk_id in order:
            if len(kept) >= top_k:
                break
            if chunk_id not in kept:
                kept.append(chunk_id)
        kept.sort(key=order.index)
        return [document(self.retriever.by_id[c], i + 1, scores[c]) for i, c in enumerate(kept)]

    def _fuse(self, rankings: Sequence[Sequence[Mapping[str, Any]]], top_k: int) -> list[dict[str, Any]]:
        if len(rankings) == 1:
            ranked = rankings[0][:top_k]
        else:
            ranked = reciprocal_rank_fusion([[h['chunk_id'] for h in r] for r in rankings], top_k=top_k)
        return [document(self.retriever.by_id[h['chunk_id']], i + 1, h['score']) for i, h in enumerate(ranked)]

    def _unit_scores(
        self,
        question: str,
        selection: Sequence[Mapping[str, Any]],
        trace: list[dict[str, Any]],
    ) -> dict[tuple[int, int], float]:
        if self.retriever.encoder is not None:
            try:
                return verify.embedding_scores(question, selection, self.retriever.encoder)
            except ValueError as error:
                trace.append({'stage': 'unit_scores', 'fallback': str(error)})
        return verify.lexical_scores(question, selection)

    def _rewritten_round(
        self,
        question: str,
        model_question: str,
        method: str,
        top_k: int,
        rankings: list[list[dict[str, Any]]],
        trace: list[dict[str, Any]],
        calls: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Documents of one more retrieval round: the question rewritten in Vietnamese and English, fused with it.

        Each rewritten query passes stage_drift first (CHARM, arXiv:2606.04435); a drifting query is dropped and the
        round goes on with the other. Rewrites see only the question.
        """
        try:
            parsed = self._generate_json(REWRITE_SYSTEM, f'CÂU HỎI: {model_question}', calls, 'rewrite')
        except ValueError as error:
            trace.append({'stage': 'rewrite', 'fallback': str(error)})
            parsed = {}
        for target in ('vi', 'en'):
            query = parsed.get(target)
            if not isinstance(query, str) or not 1 <= len(query.strip()) <= 500:
                if parsed:
                    trace.append({'stage': 'rewrite', 'language': target, 'fallback': 'Invalid rewritten query'})
                continue
            query = query.strip()
            drift = stage_drift(model_question, query)
            if drift:
                trace.append({'stage': 'rewrite', 'language': target, 'query': query, 'dropped': drift})
                continue
            hits = self.retriever.search(question, method, top_k, query)
            trace.append({'stage': 'rewrite', 'language': target, 'query': query, 'hits': hits})
            rankings.append(hits)
        return self._fuse(rankings, top_k)

    def _similarity(self, queries: Sequence[str], passages: Sequence[str]) -> list[list[float]]:
        """Query by passage scores: E5 cosine when the encoder is loaded and every query fits it, else BM25."""
        encoder = self.retriever.encoder
        if encoder is not None and passages and all(not hasattr(encoder, 'query_fits') or encoder.query_fits(q)
                                                    for q in queries):
            try:
                vectors = encoder.encode_passages(passages)
                return [[float(x) for x in vectors @ encoder.encode_query(query)] for query in queries]
            except ValueError:
                pass
        index = BM25([{'chunk_id': str(k), 'text': text} for k, text in enumerate(passages)])
        rows = []
        for query in queries:
            found = {h['chunk_id']: h['score'] for h in index.search(query, top_k=len(passages))} if passages else {}
            rows.append([found.get(str(k), 0.0) for k in range(len(passages))])
        return rows

    def _candidates(
        self,
        question: str,
        method: str,
        docs: Sequence[dict[str, Any]],
        selection: list[dict[str, Any]],
        queries: Mapping[int, str],
        stage: str,
        trace: list[dict[str, Any]],
        shown: Mapping[int, AbstractSet[tuple[int, int]]] | None = None,
        per_query: int = 4,
    ) -> tuple[list[dict[str, Any]], dict[int, list[tuple[dict[str, Any], dict[str, Any]]]]]:
        """Documents and source units an edit may quote: one search per query, then the units nearest to it.

        `queries` maps a key (a claim index or a part index) to its text. Each is searched on its own (no model call);
        chunks the first round lacked are added, at most EXTRA_DOCUMENTS. Units in `shown[key]` (the passage the gate
        showed beside a claim) rank first, then units by similarity to the query.
        """
        held, found, field = {d['chunk_id'] for d in docs}, [], 'claim' if stage == 'claim_search' else 'part'
        encoder = self.retriever.encoder
        for key, query in queries.items():
            fits = method == 'bm25' or not hasattr(encoder, 'query_fits') or encoder.query_fits(query)
            hits = self.retriever.search(question, method if fits else 'bm25', CLAIM_SEARCH_K, query)
            trace.append({'stage': stage, field: key, 'query': query, 'hits': hits})
            seen = held | {f['chunk_id'] for f in found}
            found += [h for h in hits if h['chunk_id'] not in seen]
        # Documents left out by the input budget keep their gap in the numbering, so new ones start after the last.
        base = max((d['citation_id'] for d in docs), default=0)
        extra = [document(self.retriever.by_id[h['chunk_id']], base + k, h['score'])
                 for k, h in enumerate(found[:EXTRA_DOCUMENTS], 1)]
        pool = selection + verify.evidence_selection(extra)
        by_id = {d['citation_id']: d for d in list(docs) + extra}
        units = [(by_id[d['citation_id']], u) for d in pool for u in d['units']
                 if u['kind'] in QUOTABLE_KINDS and len(squash(u['text'])) >= 20]
        scores = self._similarity(list(queries.values()), [f"{doc['title']}\n\n{squash(u['text'])}" for doc, u in units])
        candidates = {}
        for key, row in zip(queries, scores):
            first = (shown or {}).get(key, set())

            def rank(k: int) -> tuple[bool, float]:
                return ((units[k][0]['citation_id'], units[k][1]['index']) not in first, -row[k])
            candidates[key] = [units[k] for k in sorted(range(len(units)), key=rank)[:per_query]]
        return extra, candidates

    def _claim_candidates(
        self,
        question: str,
        method: str,
        docs: Sequence[dict[str, Any]],
        selection: list[dict[str, Any]],
        outcome: Mapping[str, Any],
        targets: Sequence[int],
        trace: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], dict[int, list[tuple[dict[str, Any], dict[str, Any]]]]]:
        """Candidates of a revision: each failed claim searched with its own text, the gate's passage first."""
        claims = outcome['claims']
        shown = {}
        for index in targets:
            nearest = claims[index].get('nearest') or {}
            shown[index] = {(nearest['citation_id'], i) for i in premise_units(nearest)} if nearest else set()
        return self._candidates(question, method, docs, selection, {i: claims[i]['claim'] for i in targets},
                                'claim_search', trace, shown, CANDIDATES_PER_CLAIM)

    def _revise(
        self,
        question: str,
        model_question: str,
        method: str,
        top_k: int,
        rankings: list[list[dict[str, Any]]],
        docs: list[dict[str, Any]],
        selection: list[dict[str, Any]],
        generated: dict[str, Any],
        outcome: dict[str, Any],
        reasoning: str,
        calls: list[dict[str, Any]],
        trace: list[dict[str, Any]],
        timed: Callable[[str, Callable[[], Any]], Any],
        notify: Callable[[str, str], None],
        plan: Sequence[str] = (),
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
        """Act on what the claim gate found in the first draft, then keep the better draft.

        A draft whose claims all passed is kept as it is, so the agent then costs what basic RAG costs. Claims left
        unconfirmed or in conflict are corrected from source sentences (_revise_claims); a draft that abstained gets
        one more retrieval round and one new draft (_research). The gate judges the new draft as it judged the first.
        Returns the draft, its judgment, its documents and evidence selection, and the revision record or None.
        """
        skip = None
        repeats = {}
        if self.gate is None or not self.gate.contract['passed'] or not docs:
            skip = 'verifier_unavailable'
        elif generated.get('stop_reason') in RESOURCE_STOPS:
            skip = 'resource_stop'
        elif outcome['state'] != 'abstain':
            repeats = repeated_claims(outcome, selection)
            repeats.update(restated_claims(outcome, self._entails, repeats))
            if not revision_targets(outcome) and not repeats:
                skip = 'nothing_to_revise'
        if skip:
            trace.append({'stage': 'revise', 'skipped': skip})
            notify('revise', 'skipped')
            notify('verify_revision', 'skipped')
            return generated, outcome, docs, selection, None
        if outcome['state'] == 'abstain':
            return self._research(question, model_question, method, top_k, rankings, docs, selection, generated,
                                  outcome, reasoning, calls, trace, timed, notify, plan)
        return self._revise_claims(question, model_question, method, docs, selection, generated, outcome, calls,
                                   trace, timed, notify, repeats)

    def _apply_revision_edits(
        self,
        edits: Mapping[str, Mapping[str, Any]],
        refused: list[dict[str, Any]],
        claim_labels: Mapping[str, int],
        source_labels: Mapping[str, tuple[dict[str, Any], dict[str, Any]]],
        claims: Sequence[Mapping[str, Any]],
        docs: list[dict[str, Any]],
        extra: Sequence[dict[str, Any]],
        repeats: Mapping[int, int],
        repeated: list[dict[str, Any]],
        stated: list[str],
    ) -> dict[str, Any]:
        """Validate quote/delete edits against source units and attach any quoted extra documents.

        `unled` holds the quotes that a lead opens, without it: the revision falls back on them when the gate does not
        confirm the sentences with their leads (_revise_claims).
        """
        replacements, unled, deleted, applied = {}, {}, set(repeats), list(repeated)
        for label, edit in edits.items():
            index = claim_labels[label]
            entry = {'claim': index, 'label': label, **edit}
            if edit['action'] == 'quote':
                sentences, plain, dropped = quote_edit(edit, source_labels)
                if dropped:
                    entry['lead_refused'] = dropped
                problem = next((p for _, p, _ in sentences if p), None)
                # An unconfirmed claim that applies the question's own values answers the question; a quote without
                # those values would answer another one, so it may replace only a claim in conflict.
                if not problem and claims[index].get('status') != 'conflict' and (
                        set(claims[index].get('givens') or ()) - numbers(' '.join(text for text, _, _ in sentences))):
                    problem = 'drops_question_values'
                if problem:
                    refused.append({'edit': entry, 'reason': problem})
                    continue
                copies = plain or sentences
                if all(any(source_copy(text, other) for other in stated) for text, _, _ in copies):
                    # The answer states every quoted sentence word for word already: the claim only repeats it.
                    deleted.add(index)
                    applied.append({**entry, 'action': 'delete', 'reason': 'already_stated'})
                    continue
                stated.extend(text for text, _, _ in copies)
                replacements[index] = [(text, cid) for text, _, cid in sentences]
                if plain:
                    unled[index] = [(text, cid) for text, _, cid in plain]
                entry.update(quoted=' '.join(text for text, _, _ in sentences),
                             citations=[cid for _, _, cid in sentences])
            elif edit['action'] == 'delete':
                # Unconfirmed says the gate found no source sentence, not that the claim is wrong: only
                # a conflict, or a claim the answer already states word for word, may go.
                if claims[index].get('status') != 'conflict' and not any(
                        source_copy(claims[index]['claim'], other) for other in stated):
                    refused.append({'edit': entry, 'reason': 'delete_unconfirmed'})
                    continue
                deleted.add(index)
            applied.append(entry)
        # Only the added documents a replacement quotes join the evidence, numbered after the first round's.
        final, renumber = attach_documents(docs, extra, {cid for pairs in replacements.values() for _, cid in pairs})

        def renumbered(found: Mapping[int, Sequence[tuple[str, int]]]) -> dict[int, list[tuple[str, int]]]:
            return {i: [(text, renumber.get(cid, cid)) for text, cid in pairs] for i, pairs in found.items()}
        for entry in applied:
            if entry.get('citations'):
                entry['citations'] = [renumber.get(cid, cid) for cid in entry['citations']]
        return {'replacements': renumbered(replacements), 'unled': renumbered(unled), 'deleted': deleted,
                'applied': applied, 'refused': refused, 'documents': final}

    def _build_revision_plan(
        self,
        question: str,
        model_question: str,
        method: str,
        docs: list[dict[str, Any]],
        selection: list[dict[str, Any]],
        outcome: Mapping[str, Any],
        targets: Sequence[int],
        calls: list[dict[str, Any]],
        trace: list[dict[str, Any]],
        repeats: Mapping[int, int],
        repeated: list[dict[str, Any]],
        stated: list[str],
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Fetch per-claim candidates, run the revision JSON call within budget, and build the edit plan."""
        only_repeats = {'replacements': {}, 'unled': {}, 'deleted': set(repeats), 'applied': repeated, 'refused': [],
                        'documents': docs}
        if not targets:
            return only_repeats, None
        extra, candidates = self._claim_candidates(question, method, docs, selection, outcome, targets, trace)
        for per_claim in range(CANDIDATES_PER_CLAIM, 0, -1):
            user, claim_labels, source_labels = revision_prompt(model_question, outcome, targets, candidates,
                                                                per_claim)
            messages = [{'role': 'system', 'content': REVISE_SYSTEM}, {'role': 'user', 'content': user}]
            if self.generator.count_tokens(messages, 'off') <= REVISE_BUDGET:
                break
        else:
            return (only_repeats, None) if repeats else (None, 'input_budget')
        try:
            parsed = self._generate_json(REVISE_SYSTEM, user, calls, 'revise', REVISE_TOKENS)
            edits, refused = validate_revision(parsed, claim_labels, source_labels)
        except ValueError as error:
            return (only_repeats, None) if repeats else (None, str(error)[:200])
        plan = self._apply_revision_edits(edits, refused, claim_labels, source_labels, outcome['claims'],
                                          docs, extra, repeats, repeated, stated)
        return plan, None

    def _critique(
        self,
        question: str,
        model_question: str,
        method: str,
        docs: list[dict[str, Any]],
        selection: list[dict[str, Any]],
        generated: dict[str, Any],
        outcome: dict[str, Any],
        calls: list[dict[str, Any]],
        trace: list[dict[str, Any]],
        timed: Callable[[str, Callable[[], Any]], Any],
        notify: Callable[[str, str], None],
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
        """Debate the claims still unconfirmed or in conflict and drop every one that is not defended convincingly
        (DEBATE_POLICY). Returns the answer, its judgment and the debate record, or None when no claim failed."""
        unchanged = generated, outcome
        claims = outcome.get('claims') or []
        failed = [i for i, v in enumerate(claims) if v.get('status') in REVISE_STATUSES]
        skip = None
        if self.gate is None or not self.gate.contract['passed'] or not docs:
            skip = 'verifier_unavailable'
        elif outcome['state'] == 'abstain' or not failed:
            skip = 'nothing_to_critique'
        if skip:
            trace.append({'stage': 'critique', 'skipped': skip})
            notify('critique', 'skipped')
            notify('verify_critique', 'skipped')
            return (*unchanged, None)
        targets = revision_targets(outcome)

        def debate() -> tuple[dict[str, int], dict[str, Any], dict[int, Any], dict[int, Any], str | None]:
            _, candidates = self._claim_candidates(question, method, docs, selection, outcome, targets, trace)
            for per_claim in range(CANDIDATES_PER_CLAIM, 0, -1):
                user, claim_labels, source_labels = revision_prompt(model_question, outcome, targets, candidates,
                                                                    per_claim)
                messages = [{'role': 'system', 'content': ADVOCATE_SYSTEM}, {'role': 'user', 'content': user}]
                if self.generator.count_tokens(messages, 'off') <= REVISE_BUDGET:
                    break
            else:
                return {}, {}, {}, {}, 'input_budget'
            try:
                defences = read_defences(self._generate_json(ADVOCATE_SYSTEM, user, calls, 'advocate', REVISE_TOKENS),
                                         claim_labels)
                critic = debate_prompt(model_question, outcome, claim_labels, source_labels, defences)
                verdicts = read_verdicts(self._generate_json(CRITIQUE_SYSTEM, critic, calls, 'critique',
                                                             REVISE_TOKENS), claim_labels)
            except ValueError as error:
                return claim_labels, source_labels, {}, {}, str(error)[:200]
            return claim_labels, source_labels, defences, verdicts, None

        claim_labels, sources, defences, verdicts, failure = timed('critique', debate)
        debated = set(claim_labels.values())
        exchange, dropped = [], set()
        for index in failed:
            claim = claims[index]
            defence, verdict = defences.get(index), verdicts.get(index)
            if index in debated:
                kept, reason, checks = debate_decision(claim['claim'], model_question, defence, verdict, sources)
            else:
                kept, reason, checks = False, 'khong_duoc_tranh_luan', []
            doc, unit = sources.get((defence or {}).get('source') or '') or ({}, {})
            exchange.append({'claim': index, 'text': claim['claim'], 'status': claim.get('status'),
                             'gate_reason': claim.get('reason'), 'judge_label': (claim.get('judge') or {}).get('label'),
                             'defence': {**(defence or {'defend': False}), 'source_text': unit.get('text', ''),
                                         'source_citation': doc.get('citation_id')},
                             'verdict': verdict or {}, 'code_checks': checks, 'kept': kept, 'reason': reason})
            if not kept:
                dropped.add(index)
        record = {'policy': DEBATE_POLICY, 'targets': targets, 'exchange': exchange, 'accepted': False,
                  'before': claim_counts(outcome), 'failure': failure,
                  'dropped': [{'claim': e['text'], 'status': e['status'], 'reason': e['reason']}
                              for e in exchange if not e['kept']]}
        if not dropped:
            record['reason'] = 'all_kept'
            trace.append({'stage': 'critique', 'accepted': False, 'reason': 'all_kept', 'kept': len(exchange)})
            notify('verify_critique', 'skipped')
            return (*unchanged, record)
        kept_texts = {e['text'] for e in exchange if e['kept']}

        def judged(draft: dict[str, Any]) -> dict[str, Any]:
            checked = timed('verify_critique', lambda: self._verify_answer(question, model_question, draft, selection))
            calls.extend(checked.get('model_calls', []))
            checked['abstained_parts'] = max(checked.get('abstained_parts', 0), outcome.get('abstained_parts', 0))
            return checked

        def without(judgment: Mapping[str, Any], indices: AbstractSet[int]) -> dict[str, Any]:
            text = revised_answer(judgment, {}, indices)
            # Every claim was dropped: no claim of the draft is defended by a source, so it abstains.
            return {**generated, 'raw_answer': text if text.strip() else ABSTAIN}

        revised = without(outcome, dropped)
        checked = judged(revised)
        # A claim the shorter draft newly fails was never defended, so it leaves the answer as well.
        newly = {i for i, v in enumerate(checked.get('claims') or [])
                 if v.get('status') in REVISE_STATUSES and v['claim'] not in kept_texts}
        if newly and checked['state'] != 'abstain':
            record['second_pass'] = [checked['claims'][i]['claim'] for i in sorted(newly)]
            revised = without(checked, newly)
            checked = judged(revised)
        record.update(accepted=True, reason='dropped', after=claim_counts(checked), revised_answer=revised['raw_answer'])
        trace.append({'stage': 'critique', 'accepted': True, 'reason': 'dropped', 'dropped': len(dropped),
                      'kept': len(exchange) - len(dropped)})
        return revised, checked, record

    def _fallback_drop_repeats(
        self,
        question: str,
        model_question: str,
        docs: list[dict[str, Any]],
        selection: list[dict[str, Any]],
        generated: dict[str, Any],
        outcome: Mapping[str, Any],
        calls: list[dict[str, Any]],
        timed: Callable[[str, Callable[[], Any]], Any],
        trace: list[dict[str, Any]],
        repeats: Mapping[int, int],
        repeated: list[dict[str, Any]],
        plan: Mapping[str, Any],
        record: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]] | None:
        """When failed-claim edits did not improve the verdict, try dropping only repeated claims."""
        kept = {**generated, 'raw_answer': revised_answer(outcome, {}, set(repeats))}
        judged = timed('verify_revision', lambda: self._verify_answer(question, model_question, kept, selection))
        calls.extend(judged.get('model_calls', []))
        judged['abstained_parts'] = max(judged.get('abstained_parts', 0), outcome.get('abstained_parts', 0))
        accepted, why = revision_gain(outcome, judged, len(repeats))
        trace.append({'stage': 'revise', 'accepted': accepted, 'reason': why, 'edits': len(repeated), 'refused': 0})
        if not accepted:
            return None
        record.update(accepted=True, reason=why, after=claim_counts(judged), edits=repeated,
                      rejected_edits=[e for e in plan['applied'] if e not in repeated],
                      revised_answer=kept['raw_answer'], added_documents=[])
        return kept, judged, docs, selection, record

    def _revise_claims(
        self,
        question: str,
        model_question: str,
        method: str,
        docs: list[dict[str, Any]],
        selection: list[dict[str, Any]],
        generated: dict[str, Any],
        outcome: dict[str, Any],
        calls: list[dict[str, Any]],
        trace: list[dict[str, Any]],
        timed: Callable[[str, Callable[[], Any]], Any],
        notify: Callable[[str, str], None],
        repeats: Mapping[int, int] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        """Replace, drop or keep each failed claim in one JSON call; judge the new draft; keep it if revision_gain.

        Supported claims that only repeat another claim (`repeats`, repeated_claims and restated_claims) are dropped
        without a model call; a draft with repeats and no failed claim costs one more judgment and no generation.
        When the agent drops every claim of a draft, it found no source sentence for any of them, and the draft becomes
        an abstention: an answer whose writer cannot point to a source for a single claim is not shown.
        """
        unchanged = generated, outcome, docs, selection
        targets = revision_targets(outcome)
        claims = outcome['claims']
        repeats = repeats or {}
        # Texts the revised answer states: its supported claims, then each replacement as it is accepted.
        stated = [v['claim'] for i, v in enumerate(claims) if v.get('status') == 'supported' and i not in repeats]
        repeated = [{'claim': index, 'action': 'delete', 'reason': 'already_stated', 'stated_by': other}
                    for index, other in sorted(repeats.items())]
        plan, failure = timed('revise', lambda: self._build_revision_plan(
            question, model_question, method, docs, selection, outcome, targets, calls, trace,
            repeats, repeated, stated))
        record = {'policy': REVISION_POLICY, 'trigger': 'failed_claims' if targets else 'repeated_claims',
                  'targets': targets, 'accepted': False, 'before': claim_counts(outcome),
                  'initial_answer': generated['raw_answer']}
        if plan is None or not (plan['replacements'] or plan['deleted']):
            record.update(reason=failure or 'no_edits', **({'edits': plan['applied'], 'refused_edits': plan['refused']}
                                                          if plan else {}))
            trace.append({'stage': 'revise', 'accepted': False, 'reason': record['reason']})
            notify('verify_revision', 'skipped')
            return (*unchanged, record)
        text = revised_answer(outcome, plan['replacements'], plan['deleted'])
        # Supported claims are never deleted, so an empty text means the agent found a source for no claim at all.
        abstains = not text.strip()
        revised = {**generated, 'raw_answer': ABSTAIN if abstains else text}
        documents = plan['documents']
        evidence = verify.evidence_selection(documents)
        verify.apply_scores(evidence, self._unit_scores(model_question, evidence, trace))
        checked = timed('verify_revision', lambda: self._verify_answer(question, model_question, revised, evidence))
        calls.extend(checked.get('model_calls', []))
        # A point the first draft said it had no evidence for is still missing.
        checked['abstained_parts'] = max(checked.get('abstained_parts', 0), outcome.get('abstained_parts', 0))
        if abstains:
            accepted, why = checked['state'] == 'abstain', 'no_claim_has_a_source'
        else:
            accepted, why = revision_gain(outcome, checked, len(repeats))
        if not accepted and not abstains and plan['unled']:
            # A lead only makes a quote read as a sentence. When the gate does not confirm the draft with the leads, the
            # same quotes without them are judged once more, so a lead never costs the agent an accepted revision.
            unled = {**generated, 'raw_answer': revised_answer(outcome, {**plan['replacements'], **plan['unled']},
                                                               plan['deleted'])}
            rechecked = timed('verify_revision', lambda: self._verify_answer(question, model_question, unled, evidence))
            calls.extend(rechecked.get('model_calls', []))
            rechecked['abstained_parts'] = max(rechecked.get('abstained_parts', 0), outcome.get('abstained_parts', 0))
            gained, reason = revision_gain(outcome, rechecked, len(repeats))
            record['lead_fallback'] = {'accepted': gained, 'reason': reason, 'with_leads': why}
            if gained:
                revised, checked, accepted, why = unled, rechecked, True, reason
        record.update(accepted=accepted, reason=why, after=claim_counts(checked), edits=plan['applied'],
                      refused_edits=plan['refused'], revised_answer=revised['raw_answer'],
                      added_documents=[d['chunk_id'] for d in documents[len(docs):]])
        trace.append({'stage': 'revise', 'accepted': accepted, 'reason': why, 'edits': len(plan['applied']),
                      'refused': len(plan['refused'])})
        if accepted:
            return revised, checked, documents, evidence, record
        if repeats and not abstains and (plan['replacements'] or plan['deleted'] - set(repeats)):
            fallback = self._fallback_drop_repeats(question, model_question, docs, selection, generated, outcome,
                                                   calls, timed, trace, repeats, repeated, plan, record)
            if fallback is not None:
                return fallback
        return (*unchanged, record)

    def _research(
        self,
        question: str,
        model_question: str,
        method: str,
        top_k: int,
        rankings: list[list[dict[str, Any]]],
        docs: list[dict[str, Any]],
        selection: list[dict[str, Any]],
        generated: dict[str, Any],
        outcome: dict[str, Any],
        reasoning: str,
        calls: list[dict[str, Any]],
        trace: list[dict[str, Any]],
        timed: Callable[[str, Callable[[], Any]], Any],
        notify: Callable[[str, str], None],
        plan: Sequence[str] = (),
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        """One more retrieval round for a draft that abstained, then one draft from the new documents, with the plan
        of the first draft.

        The new draft replaces the abstention when at least one claim passed, none is in conflict and no check on the
        whole draft failed; its unconfirmed claims are then dropped and the rest judged again, so only claims the
        sources confirm replace an abstention. Where the documents cannot answer, abstaining stays right.
        """
        unchanged = generated, outcome, docs, selection
        held = {d['chunk_id'] for d in docs}

        def research() -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
            found = self._rewritten_round(question, model_question, method, top_k, rankings, trace, calls)
            if {d['chunk_id'] for d in found} <= held:
                return None

            def count(m: list[dict[str, str]]) -> int:
                return self.generator.count_tokens(m, reasoning)
            messages, kept, _ = fit_documents(model_question, found, count, INPUT_BUDGET,
                                              build=functools.partial(make_messages, plan=plan))
            if not kept:
                return None
            drafted = self.generator.generate(messages, reasoning=reasoning, **self._streaming('answer_revision'))
            calls.append({'stage': 'answer_revision', **{k: v for k, v in drafted.items()
                                                         if k not in ('raw_answer', 'reasoning_text')}})
            return drafted, kept

        found = timed('revise', research)
        record = {'policy': REVISION_POLICY, 'trigger': 'abstained', 'accepted': False,
                  'before': claim_counts(outcome), 'initial_answer': generated['raw_answer']}
        if found is None:
            record['reason'] = 'no_new_documents'
            trace.append({'stage': 'revise', 'accepted': False, 'reason': record['reason']})
            notify('verify_revision', 'skipped')
            return (*unchanged, record)
        drafted, documents = found
        evidence = verify.evidence_selection(documents)
        verify.apply_scores(evidence, self._unit_scores(model_question, evidence, trace))
        checked = timed('verify_revision', lambda: self._verify_answer(question, model_question, drafted, evidence))
        calls.extend(checked.get('model_calls', []))
        counts = claim_counts(checked)

        def usable(judged: Mapping[str, Any]) -> bool:
            return (bool(judged.get('claims')) and not (judged.get('check') or {}).get('reasons')
                    and not (judged.get('check') or {}).get('abstained'))
        record.update(after=counts, revised_answer=drafted['raw_answer'],
                      added_documents=[d['chunk_id'] for d in documents if d['chunk_id'] not in held])
        if not (drafted['complete'] and usable(checked) and counts['supported'] and not counts['conflict']):
            reason = 'conflict' if counts['conflict'] else 'no_supported_claim'
        elif counts['supported'] == len(checked['claims']):
            reason = 'all_claims_supported'
        else:
            unconfirmed = {i for i, v in enumerate(checked['claims']) if v.get('status') != 'supported'}
            kept = {**drafted, 'raw_answer': revised_answer(checked, {}, unconfirmed)}
            judged = timed('verify_revision', lambda: self._verify_answer(question, model_question, kept, evidence))
            calls.extend(judged.get('model_calls', []))
            record.update(dropped_unconfirmed=len(unconfirmed), kept_answer=kept['raw_answer'],
                          kept_counts=claim_counts(judged))
            if usable(judged) and claim_counts(judged)['supported'] == len(judged['claims']):
                drafted, checked, reason = kept, judged, 'supported_claims_kept'
            else:
                reason = 'not_all_claims_supported'
        accepted = reason in {'all_claims_supported', 'supported_claims_kept'}
        record.update(accepted=accepted, reason=reason)
        trace.append({'stage': 'revise', 'accepted': accepted, 'reason': reason})
        if accepted:
            return drafted, checked, documents, evidence, record
        return (*unchanged, record)

    def _cover(
        self,
        question: str,
        model_question: str,
        method: str,
        docs: list[dict[str, Any]],
        selection: list[dict[str, Any]],
        generated: dict[str, Any],
        outcome: dict[str, Any],
        calls: list[dict[str, Any]],
        trace: list[dict[str, Any]],
        timed: Callable[[str, Callable[[], Any]], Any],
        notify: Callable[[str, str], None],
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
        """Answer the parts of the question the judged answer left out, from source sentences.

        One JSON call lists the missing parts as follow-up questions (missing_parts); each is searched on its own and
        a second call picks a source sentence for it under the quote rules of the revision. Each sentence goes with
        its part, in the order the question asks (revised_answer), and the gate judges the whole answer again; the additions stay when cover_gain
        holds. Returns the answer, its judgment, documents and evidence selection, and the coverage record or None.
        """
        unchanged = generated, outcome, docs, selection
        skip = None
        if self.gate is None or not self.gate.contract['passed'] or not docs:
            skip = 'verifier_unavailable'
        elif generated.get('stop_reason') in RESOURCE_STOPS or not generated['complete']:
            skip = 'incomplete_draft'
        elif outcome['state'] == 'abstain' or not outcome.get('claims'):
            skip = 'no_answer'
        if skip:
            trace.append({'stage': 'cover', 'skipped': skip})
            notify('cover', 'skipped')
            notify('verify_cover', 'skipped')
            return (*unchanged, None)
        # Everything the answer states, so a part is never answered by repeating it.
        stated = [v['claim'] for v in outcome['claims']]

        def cover() -> dict[str, Any]:
            try:
                parsed = self._generate_json(COVER_SYSTEM, f"CÂU HỎI: {model_question}\n\nCÂU TRẢ LỜI:\n"
                                                           f"{generated['raw_answer']}", calls, 'cover_check')
                parts, dropped = missing_parts(parsed, model_question, generated['raw_answer'])
            except ValueError as error:
                return {'parts': [], 'dropped_parts': [], 'failure': str(error)[:200]}
            trace.extend({'stage': 'cover', 'part': d['part'], 'dropped': d['dropped']} for d in dropped)
            found = {'parts': parts, 'dropped_parts': dropped}
            if not parts:
                return found
            extra, candidates = self._candidates(question, method, docs, selection, dict(enumerate(parts)),
                                                 'cover_search', trace, per_query=CANDIDATES_PER_PART)
            for per_part in range(CANDIDATES_PER_PART, 0, -1):
                user, part_labels, source_labels = cover_prompt(model_question, generated['raw_answer'], parts,
                                                                candidates, per_part)
                messages = [{'role': 'system', 'content': ADD_SYSTEM}, {'role': 'user', 'content': user}]
                if self.generator.count_tokens(messages, 'off') <= REVISE_BUDGET:
                    break
            else:
                return {**found, 'failure': 'input_budget'}
            try:
                parsed = self._generate_json(ADD_SYSTEM, user, calls, 'cover_add', REVISE_TOKENS)
                chosen, refused = validate_additions(parsed, part_labels, source_labels)
            except ValueError as error:
                return {**found, 'failure': str(error)[:200]}
            added, unled, applied, added_parts, unled_parts = [], [], [], [], []
            for label, edit in chosen.items():
                entry = {'part': part_labels[label], 'label': label, 'sources': edit['sources'], 'text': edit['text'],
                         'lead': edit['lead']}
                sentences, plain, dropped = quote_edit(edit, source_labels)
                if dropped:
                    entry['lead_refused'] = dropped
                problem = next((p for _, p, _ in sentences if p), None)
                copies = plain or sentences
                if problem or all(any(source_copy(text, other) for other in stated) for text, _, _ in copies):
                    refused.append({'edit': entry, 'reason': problem or 'already_stated'})
                    continue
                stated.extend(text for text, _, _ in copies)
                added += [(text, cid) for text, _, cid in sentences]
                unled += [(text, cid) for text, _, cid in copies]
                # The follow-up question itself, which in_question_order places in the question; entry['part'] is its
                # index among the parts.
                added_parts += [parts[entry['part']]] * len(sentences)
                unled_parts += [parts[entry['part']]] * len(copies)
                applied.append({**entry, 'quoted': ' '.join(text for text, _, _ in sentences),
                                'citations': [cid for _, _, cid in sentences]})
            final, renumber = attach_documents(docs, extra, {cid for _, cid in added})
            for entry in applied:
                entry['citations'] = [renumber.get(cid, cid) for cid in entry['citations']]
            return {**found, 'added': [(text, renumber.get(cid, cid)) for text, cid in added],
                    'unled': [(text, renumber.get(cid, cid)) for text, cid in unled], 'applied': applied,
                    'added_parts': added_parts, 'unled_parts': unled_parts,
                    'refused': refused, 'documents': final}

        found = timed('cover', cover)
        record = {'policy': COVER_POLICY, 'accepted': False, 'before': claim_counts(outcome),
                  'parts': found['parts'], 'dropped_parts': found['dropped_parts'],
                  'additions': found.get('applied', []), 'refused_additions': found.get('refused', [])}
        if not found.get('added'):
            record['reason'] = found.get('failure') or ('no_missing_parts' if not found['parts'] else 'no_source')
            trace.append({'stage': 'cover', 'accepted': False, 'reason': record['reason']})
            notify('verify_cover', 'skipped')
            return (*unchanged, record)
        revised = {**generated, 'raw_answer': revised_answer(outcome, {}, set(), found['added'], model_question,
                                                             found['added_parts'])}
        documents = found['documents']
        evidence = verify.evidence_selection(documents)
        verify.apply_scores(evidence, self._unit_scores(model_question, evidence, trace))
        checked = timed('verify_cover', lambda: self._verify_answer(question, model_question, revised, evidence))
        calls.extend(checked.get('model_calls', []))
        accepted, why = cover_gain(outcome, checked)
        if not accepted and found['unled'] != found['added']:
            # As in _revise_claims: the additions without their leads are judged once more before they are given up.
            unled = {**generated, 'raw_answer': revised_answer(outcome, {}, set(), found['unled'], model_question,
                                                           found['unled_parts'])}
            rechecked = timed('verify_cover', lambda: self._verify_answer(question, model_question, unled, evidence))
            calls.extend(rechecked.get('model_calls', []))
            gained, reason = cover_gain(outcome, rechecked)
            record['lead_fallback'] = {'accepted': gained, 'reason': reason, 'with_leads': why}
            if gained:
                revised, checked, accepted, why = unled, rechecked, True, reason
        # A part the draft said it had no evidence for counts as answered once a source sentence answers a part.
        checked['abstained_parts'] = max(0, outcome.get('abstained_parts', 0) - len(found['applied']))
        record.update(accepted=accepted, reason=why, after=claim_counts(checked), initial_answer=generated['raw_answer'],
                      revised_answer=revised['raw_answer'],
                      added_documents=[d['chunk_id'] for d in documents[len(docs):]])
        trace.append({'stage': 'cover', 'accepted': accepted, 'reason': why, 'added': len(found['applied'])})
        if accepted:
            return revised, checked, documents, evidence, record
        return (*unchanged, record)

    def _answer(
        self,
        question: str,
        mode: str,
        method: str,
        top_k: int,
        reasoning: str,
        notify: Callable[[str, str], None],
    ) -> dict[str, Any]:
        started = time.perf_counter()
        timings: dict[str, float] = {}
        trace: list[dict[str, Any]] = StepLog(self.recorder) if self.recorder is not None else []
        calls: list[dict[str, Any]] = CallLog(self.recorder) if self.recorder is not None else []

        def timed(stage: str, function: Callable[[], Any]) -> Any:
            notify(stage, 'running')
            begin = time.perf_counter()
            try:
                value = function()
            except Exception:
                notify(stage, 'failed')
                raise
            finally:
                # A stage may run twice (the re-search judges a draft and then its confirmed claims); times add up.
                timings[stage] = round(timings.get(stage, 0.0) + time.perf_counter() - begin, 3)
            notify(stage, 'done')
            return value

        def finish(display: dict[str, Any]) -> dict[str, Any]:
            display = guard_display(question, display, result['documents'])
            if completeness is not None and display['state'] != 'scope_route':
                display['completeness'] = completeness
            result.update(display=display, review_state=display['state'], seconds=round(time.perf_counter() - started, 3))
            cited = {c for b in display.get('blocks') or [] for s in b['sentences'] for c in s['citations']}
            result['source_usage'] = {
                'retrieved_by_language': dict(Counter(d.get('language', 'unknown') for d in result['documents'])),
                'verified_citations_by_language': dict(Counter(d.get('language', 'unknown') for d in result['documents']
                                                               if d['citation_id'] in cited)),
                'translation_available': self.gate is not None and self.gate.translator is not None,
            }
            return result

        completeness = None
        result = {'question': question, 'model_question': question, 'mode': mode, 'method': method, 'top_k': top_k,
                  'reasoning': reasoning, 'route': None, 'model': self.model_identity, 'runtime': self.runtime_info,
                  'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                  'documents': [], 'retrieved_chunk_ids': [], 'omitted': [], 'trace': trace, 'model_calls': calls,
                  'timings': timings, 'raw_answer': None, 'reasoning_text': None, 'complete': True,
                  'stop_reason': None, 'citation_check': None, 'verification': None, 'revision': None,
                  'coverage': None, 'gate': self.gate_identity()}
        if mode == 'agentic':
            result['agent'] = {'policy': AGENT_POLICY}
        route = timed('route', lambda: self.route(question, trace, calls))
        result['route'] = route
        if route['route']:
            return finish({'state': 'scope_route', 'reason': route['route'], 'message': MESSAGES[route['route']]})
        model_question = neutralize_override(question) if route['override_attempt'] else question
        result['model_question'] = model_question
        plan = None
        if mode == 'agentic' and self.generator is not None:
            plan = timed('plan', lambda: self._plan(model_question, calls, trace))
            result['plan'] = plan
        asked = plan['parts'] if plan and len(plan['parts']) > 1 else []
        rankings = [timed('retrieve', lambda: self.retriever.search(question, method, top_k))]
        trace.append({'stage': 'retrieve', 'query': question, 'hits': rankings[0]})
        for index, part in enumerate(asked):
            hits = timed('retrieve', lambda part=part: self.retriever.search(part, method, top_k))
            trace.append({'stage': 'plan_search', 'part': index, 'query': part, 'hits': hits})
            rankings.append(hits)
        docs = self._fuse_parts(rankings, top_k) if asked else self._fuse(rankings, top_k)
        if not docs:
            return finish({'state': 'no_evidence', 'reason': 'no_retrieval_hits', 'message': NO_EVIDENCE})
        messages = None
        if self.generator is not None:
            def count(m: list[dict[str, str]]) -> int:
                return self.generator.count_tokens(m, reasoning)
            # The closed-book prompt holds no documents; they are still retrieved to check its draft.
            build = (closed_book_messages if mode == 'closed_book' else
                     functools.partial(make_messages, plan=asked) if asked else make_messages)
            messages, docs, result['omitted'] = fit_documents(model_question, docs, count, INPUT_BUDGET, build=build)
        result['documents'] = docs
        result['retrieved_chunk_ids'] = [d['chunk_id'] for d in docs]
        if not docs and mode != 'closed_book':
            return finish({'state': 'no_evidence', 'reason': 'evidence_exceeds_input_budget',
                           'message': NO_FITTING_EVIDENCE})
        selection = verify.evidence_selection(docs)
        verify.apply_scores(selection, self._unit_scores(model_question, selection, trace))
        if self.generator is None:
            quotes = verify.source_quotes(selection, docs)
            return finish({'state': 'retrieval_only', 'reason': 'generator_not_loaded', 'quotes': quotes,
                           'spans': quote_spans(quotes)})

        generated = timed('generate', lambda: self.generator.generate(messages, reasoning=reasoning,
                                                                      **self._streaming('answer')))
        calls.append({'stage': 'answer', **{k: v for k, v in generated.items() if k not in ('raw_answer', 'reasoning_text')}})
        generated = self._fix_script(generated, calls, trace)
        result.update(raw_answer=generated['raw_answer'], reasoning_text=generated['reasoning_text'],
                      complete=generated['complete'], stop_reason=generated['stop_reason'],
                      citation_check=citation_check(generated['raw_answer'], docs))
        if self.gate is None:
            outcome = self._unverified('verifier_not_loaded', generated)
        else:
            outcome = timed('verify', lambda: self._verify_answer(question, model_question, generated, selection))
        calls.extend(outcome.get('model_calls', []))
        recovery = None
        # A repair rewrites from the documents, which the closed-book baseline must not see.
        if mode != 'closed_book':
            generated, outcome, recovery = self._repair_answer(
                question, model_question, messages, selection, generated, outcome, calls, trace, timed, reasoning)
        if mode == 'agentic':
            generated, outcome, docs, selection, result['revision'] = self._revise(
                question, model_question, method, top_k, rankings, docs, selection, generated, outcome, reasoning,
                calls, trace, timed, notify, asked)
            generated, outcome, docs, selection, result['coverage'] = self._cover(
                question, model_question, method, docs, selection, generated, outcome, calls, trace, timed, notify)
            generated, outcome, result['critique'] = self._critique(
                question, model_question, method, docs, selection, generated, outcome, calls, trace, timed, notify)
            result.update(documents=docs, retrieved_chunk_ids=[d['chunk_id'] for d in docs])
            if plan is not None:
                # Where each part stands once the gate has judged the final draft; the demo strikes answered parts.
                plan['states'] = plan_states(plan['parts'], outcome.get('claims') or [])
                trace.append({'stage': 'plan_done', 'states': plan['states']})
        result.update(raw_answer=generated['raw_answer'], reasoning_text=generated['reasoning_text'],
                      complete=generated['complete'], stop_reason=generated['stop_reason'],
                      citation_check=citation_check(generated['raw_answer'], docs), recovery=recovery)
        result['verification'] = {k: v for k, v in outcome.items() if k not in RECORD_OMITS}
        display = self.judged_display(outcome, selection, docs)
        # A line saying one asked point lacks evidence was dropped from the draft, so the answer is partial; so is a
        # strict display that left claims out.
        if display['state'] in ANSWER_STATES and (outcome.get('abstained_parts') or display.get('omitted_claims')):
            completeness = 'partial'
        return finish(display)
