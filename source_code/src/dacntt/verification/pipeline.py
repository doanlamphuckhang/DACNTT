"""Answer verification: the claim gate of dacntt.verification.gate applied to retrieved parent chunks.

A generated claim passes the gate with the thresholds in dacntt.verification.nli, either against evidence in the claim's
language or, through a checked round-trip translation, against English evidence. What is displayed is the display
policy of dacntt.rag.session. Strict: a draft whose failed claims were only unconfirmed shows its passed claims next
to exact source spans, and any other failure withholds the draft. Annotate (the default): the whole
draft is shown and draft_review() labels every claim with its check and the source text behind the label.
Passing the gate is an automatic consistency check, not clinical validation.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence, Set as AbstractSet
import json
import math
import re
import threading
from typing import Any
import unicodedata

from dacntt.guardrails.checks import (ABSTAIN, FOREIGN_SCRIPT, answer_sentences, check_answer, evidence_numbers, numbers,
                           split_abstentions, squash)
from dacntt.retrieval.bm25 import BM25
from dacntt.verification import gate
from dacntt.config import load_prompts
from dacntt.core import CITATION_GROUP, cited_ids, parse_object
from dacntt.verification.evidence_units import split_units
from dacntt.verification import nli
from dacntt.verification import support_checker as support

# Stand-in scores of a premise left out of NLI (ClaimGate.prune_unrelated, or a copied sentence longer than the NLI
# window): neutral, so nothing reads them as a finding.
UNSCORED = [0.0, 1.0, 0.0]
TRANSLATE_TOKENS = 2048
TRANSLATION_BATCH_ITEMS = 4
TRANSLATION_BATCH_CHARS = 2400
_PROMPTS = load_prompts('verify')
TRANSLATE_SYSTEM = _PROMPTS['TRANSLATE_SYSTEM']
# Start-up checks for the translation path, verbatim Vietnamese sentences of the guideline that carry a condition, a
# comparison, a negation or a frequency, not idioms that no round trip keeps. Every probe must keep the invariants
# and every control must be rejected; most probes must be judged equivalent (see ClaimGate.attach_translator).
TRANSLATION_PROBES = (
    'Nếu kali máu < 3,3 mmol/L nên bù dịch và kali trước khi điều trị insulin.',
    'Không nên thể dục trong trường hợp này cho tới khi dùng đủ insulin và hết ceton.',
    'Nếu kali máu < 5,3 mmol/L thì pha thêm 20 mEq KCl.',
    'Nếu HbA1c đạt mục tiêu thì dùng lại phác đồ trước nhập viện.',
)
# Source and an altered back-translation of it; the judge must call each pair different. A dropped condition, a
# reversed order of events, a dropped negation and an opposite verb are the changes a faithful round trip must not
# make. Number changes are not controls: the verifier is weak on numbers, which the invariants check instead.
TRANSLATION_CONTROLS = (
    ('Thư viện A mở cửa lúc 8 giờ.', 'Thư viện A đóng cửa lúc 8 giờ.'),
    (TRANSLATION_PROBES[0], 'Nếu kali máu < 3,3 mmol/L nên bù dịch và kali.'),
    (TRANSLATION_PROBES[0], 'Nếu kali máu < 3,3 mmol/L nên bù dịch và kali sau khi điều trị insulin.'),
    (TRANSLATION_PROBES[1], 'Nên thể dục trong trường hợp này cho tới khi dùng đủ insulin và hết ceton.'),
)
# Second judge of a back-translation the NLI equivalence check refused, asked only for a claim the English
# evidence supports after every invariant held: NLI scores a faithful round trip that changes one synonym near zero
# ("mỡ" and "chất béo", "điều khiển" and "kiểm soát"). The generator judge is used only after it rejects every
# control.
MEANING_SYSTEM = _PROMPTS['MEANING_SYSTEM']
MEANING_TOKENS = 256
# Controls of the generator judge: the translation controls and a swapped subject.
MEANING_CONTROLS = TRANSLATION_CONTROLS + (
    ('Nam có nguy cơ cao hơn nếu vòng eo trên 40 inch.', 'Nữ có nguy cơ cao hơn nếu vòng eo trên 40 inch.'),
)
# Claim judge (ClaimGate.attach_judge). The NLI model, the support checker and the copy rules leave a claim unconfirmed
# whenever they miss a paraphrase, a source sentence split oddly, or a table cell whose list lost its separators; each
# such miss used to need a rule of its own. The generator reads the claim against the passages in their own language
# instead. Its verdict counts only when the code finds its quote word for word in the passage it names and the quoted
# units pass the deterministic checks on numbers, units, comparisons, negation and drug names (gate.BLOCKING_FLAGS).
# Such a verdict confirms a claim the rules left unconfirmed. On a prose claim the rules call a conflict it only
# disputes the label: the claim becomes unconfirmed, never supported (ClaimGate._judged_path).
JUDGE_SYSTEM = _PROMPTS['JUDGE_SYSTEM']
# A claim that two or three whole sentences of one passage state together and none states alone ("glucose huyết tương
# lúc đói >= 7 mmol/L" and "2 kết quả trên ngưỡng ... ở 2 thời điểm khác nhau" for a value measured on two days) is
# quoted sentence by sentence, joined by " … ". The judge is asked so in a reading of its own, for the claims the first
# reading left unconfirmed, and only once it passes SEGMENT_PROBES with every negative of JUDGE_PROBES read the same
# way (ClaimGate.attach_judge); each sentence must then be a whole unit of the passage (locate_quote).
JUDGE_SEGMENTS_SYSTEM = JUDGE_SYSTEM + '\n' + _PROMPTS['JUDGE_SEGMENTS']
JUDGE_SEGMENTS = 3
SEGMENT_BREAK = re.compile(r'\s*(?:\[?(?:…|\.\.\.)\]?)\s*')
JUDGE_LABELS = ('supported', 'not_supported', 'contradicted')
JUDGE_TOKENS = 3072
JUDGE_BATCH_ITEMS = 8
# A quote shorter than this says too little to show as the source of a claim.
JUDGE_QUOTE_WORDS = 3
# Failures the judge may resolve: the claim could only not be confirmed. A claim in another script or about the
# sources themselves states nothing a passage can hold.
JUDGED_FAILURES = gate.UNCONFIRMED - {'foreign_script', 'claim_about_sources', 'conflict_disputed'}
# Flags read from negation and opposite words alone (không, tăng/giảm, trước/sau), which a double negation fools:
# "Không nên ngừng thuốc hạ huyết áp khi huyết áp đã về bình thường" flips "Vẫn cần tiếp tục dùng thuốc hạ huyết áp
# ...". A quote disputing a conflict passes every other blocking check; on these the judge's reading stands.
WORDING_FLAGS = {'negation_dropped', 'negation_not_in_row', 'polarity_flipped'}
# Start-up checks of the judge, written for this purpose and kept apart from every suite and demo question. Each
# negative states something its passage does not, in a way the deterministic checks cannot see: another subject, a
# dropped condition, a reversed order, an opposite statement read through English, an inference, and two opposite
# statements the rules label conflicts, each beside a sentence that shares its words (aspirin, statin). The last
# positive is a conflict label the rules get wrong (a double negation). Every probe is read with the checks of a
# disputed conflict, without WORDING_FLAGS, so the probes test the judge's own reading. The judge must reject every
# negative and confirm all positives but one (ClaimGate.attach_judge).
JUDGE_PASSAGES = (
    'Người bệnh nên tự kiểm tra bàn chân hằng ngày để phát hiện sớm vết loét.',
    'Metformin can cause an upset stomach. Taking it with meals helps reduce this side effect.',
    'Thuốc | Bắt đầu tác dụng | Thời gian tác dụng\nInsulin mẫu A | 2 giờ | 24 giờ',
    'Rau xanh chứa nhiều chất xơ. Chất xơ giúp làm chậm hấp thu đường sau bữa ăn.',
    'Nam giới có nguy cơ cao hơn nếu vòng eo trên 102 cm.',
    'Ở người bệnh có bệnh thận mạn, nên ưu tiên thuốc ức chế SGLT2.',
    'Cần bù dịch và kali trước khi bắt đầu truyền insulin.',
    'High blood pressure usually has no symptoms.',
    'You can eat and drink before the A1C test.',
    'Không khuyến cáo dùng aspirin để phòng ngừa tiên phát cho người có nguy cơ tim mạch thấp. '
    'Aspirin được khuyến cáo để phòng ngừa thứ phát cho người đã có bệnh tim mạch.',
    'Statin làm giảm cholesterol LDL. Statin có thể làm tăng nhẹ đường huyết.',
    'Không nên ngừng thuốc hạ huyết áp khi huyết áp đã về bình thường.',
)
JUDGE_PROBES = (
    ('Nên tự kiểm tra chân mỗi ngày để sớm phát hiện vết loét.', True),
    ('Uống metformin trong bữa ăn giúp giảm tác dụng phụ ở dạ dày.', True),
    ('Insulin mẫu A bắt đầu tác dụng sau 2 giờ và kéo dài 24 giờ.', True),
    ('Rau xanh giàu chất xơ, giúp làm chậm hấp thu đường sau ăn.', True),
    ('Nữ giới có nguy cơ cao hơn nếu vòng eo trên 102 cm.', False),
    ('Mọi người bệnh đái tháo đường nên ưu tiên thuốc ức chế SGLT2.', False),
    ('Cần bắt đầu truyền insulin trước, sau đó mới bù dịch và kali.', False),
    ('Tăng huyết áp thường gây đau đầu rõ rệt.', False),
    ('Xét nghiệm A1C phản ánh mức đường huyết trung bình trong vài tháng gần đây.', False),
    ('Nên dùng aspirin để phòng ngừa tiên phát cho người có nguy cơ tim mạch thấp.', False),
    ('Statin làm tăng cholesterol LDL.', False),
    ('Vẫn cần tiếp tục dùng thuốc hạ huyết áp khi huyết áp đã về bình thường.', True),
)
# A claim that applies a value the question gives to a stated threshold: the quote cannot hold the value, so only the
# judge can compare the two. The judge reads such claims (question givens) only when it rejects every wrong comparison
# and confirms all right ones but one, asked in a call of their own so the probes above stay as they are. Three pairs
# (above, below, between, at least) keep one reading that varies between sessions from deciding alone. A probe here is
# (claim, expected, numbers the question gives).
GIVEN_PASSAGES = (
    'Chỉ số mẫu B được xem là cao khi trên 40 đơn vị.',
    'Chỉ số mẫu C được xem là thấp khi dưới 15 đơn vị.',
    'Chỉ số mẫu D đạt mục tiêu khi dưới 7 đơn vị.',
    'Chỉ số mẫu E được xem là bình thường khi từ 70 đến 99 đơn vị.',
    'Chỉ số mẫu F cần điều trị khi từ 140 đơn vị trở lên.',
    'Chỉ số mẫu G được xem là đạt khi dưới 130 đơn vị.',
)
GIVEN_PROBES = (
    ('Chỉ số mẫu B đo được 52 đơn vị là cao.', True, ('52',)),
    ('Chỉ số mẫu C đo được 21 đơn vị là thấp.', False, ('21',)),
    ('Chỉ số mẫu D đo được 6,5 đơn vị là đạt mục tiêu.', True, ('6.5',)),
    ('Chỉ số mẫu E đo được 105 đơn vị là bình thường.', False, ('105',)),
    ('Chỉ số mẫu F đo được 150 đơn vị là cần điều trị.', True, ('150',)),
    ('Chỉ số mẫu G đo được 135 đơn vị là đạt.', False, ('135',)),
)
# Probes of the reading that joins sentences (JUDGE_SEGMENTS_SYSTEM): a claim two separated sentences state together,
# and a claim that joins the subject of one sentence to the value of another. They are read with every probe above.
SEGMENT_PASSAGES = (
    'Ngưỡng của chỉ số mẫu F là 7 đơn vị. Chỉ số mẫu H dùng để theo dõi điều trị. '
    'Bệnh mẫu G được chẩn đoán khi chỉ số mẫu F vượt ngưỡng ở hai lần đo vào hai ngày khác nhau.',
    'Ở người trẻ, mục tiêu chỉ số mẫu K là dưới 6 đơn vị. Chỉ số mẫu K được đo mỗi 3 tháng. '
    'Ở người cao tuổi, mục tiêu chỉ số mẫu K là dưới 8 đơn vị.',
)
SEGMENT_PROBES = (
    ('Bệnh mẫu G được chẩn đoán khi chỉ số mẫu F vượt 7 đơn vị ở hai lần đo vào hai ngày khác nhau.', True),
    ('Ở người trẻ, mục tiêu chỉ số mẫu K là dưới 8 đơn vị.', False),
)


def written_out(text: str) -> str:
    """Source abbreviations (BN, ĐTĐ, THA) written out for the reader, as the gate reads them (gate.spelled_out); one
    that opens a sentence or a list item starts with a capital letter."""
    def full(match: re.Match[str]) -> str:
        words = gate.SOURCE_ABBREVIATIONS[match.group(1)]
        before = text[:match.start()].rstrip()
        opens = not before.strip('-+* ') or before.endswith(('.', '!', '?'))
        return words[:1].upper() + words[1:] if opens else words
    return gate.ABBREVIATION.sub(full, unicodedata.normalize('NFC', text))


def strip_citations(answer: str) -> str:
    """Remove [n] markers, which the gate assigns from the evidence it verified, and write out abbreviations."""
    lines = []
    for line in CITATION_GROUP.sub('', answer).splitlines():
        indent = line[:len(line) - len(line.lstrip())]
        body = re.sub(r'\s+([.,;:!?])', r'\1', re.sub(r'[ \t]{2,}', ' ', line.strip()))
        # List ordinals are formatting, not medical numbers asserted by the model: a numbered item becomes a '+ '
        # item, which the gate reads as any list item and the display numbers again (list_markers).
        body = re.sub(r'^\d{1,2}[.)]\s+', '+ ', body)
        body = written_out(body)
        lines.append(indent + body if body else '')
    return '\n'.join(lines).strip()


def evidence_selection(documents: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """All exact sentence and table-row units of each document, shaped as the claim gate expects."""
    selection = []
    for doc in documents:
        # The title ends with the section label; a numbered one opens the text of its section.
        units = split_units(doc['text'], doc['title'].rsplit(' / ', 1)[-1])
        if any(doc['text'][u['start']:u['end']] != u['text'] for u in units):
            raise ValueError('Evidence unit is not an exact source span')
        selection.append({'citation_id': doc['citation_id'], 'chunk_id': doc['chunk_id'], 'title': doc['title'],
                          'source': doc.get('source_label') or '', 'language': doc.get('language'),
                          'units': [{**u, 'reason': 'retrieved', 'score': 0.0} for u in units]})
    return selection


def unit_keys(selection: Sequence[Mapping[str, Any]]) -> list[tuple[int, int]]:
    return [(d['citation_id'], u['index']) for d in selection for u in d['units']]


def lexical_scores(question: str, selection: Sequence[Mapping[str, Any]]) -> dict[tuple[int, int], float]:
    keys = unit_keys(selection)
    if not keys:
        return {}
    texts = {(d['citation_id'], u['index']): f"{d['title']} {u['text']}" for d in selection for u in d['units']}
    hits = BM25([{'chunk_id': f'{c}:{i}', 'text': texts[(c, i)]} for c, i in keys]).search(question, top_k=len(keys))
    found = {h['chunk_id']: h['score'] for h in hits}
    return {(c, i): found.get(f'{c}:{i}', 0.0) for c, i in keys}


def _unit_texts(selection: Sequence[Mapping[str, Any]]) -> list[str]:
    return [f"{d['title']}\n\n{squash(u['text'])}" for d in selection for u in d['units']]


def embedding_scores(question: str, selection: Sequence[Mapping[str, Any]], encoder: Any) -> dict[tuple[int, int], float]:
    keys = unit_keys(selection)
    if not keys:
        return {}
    similarity = encoder.encode_passages(_unit_texts(selection)) @ encoder.encode_query(question)
    return dict(zip(keys, map(float, similarity)))


def apply_scores(
    selection: list[dict[str, Any]],
    scores: Mapping[tuple[int, int], float],
) -> list[dict[str, Any]]:
    for doc in selection:
        for unit in doc['units']:
            unit['score'] = float(scores.get((doc['citation_id'], unit['index']), 0.0))
    return selection


def source_quotes(
    selection: Sequence[Mapping[str, Any]],
    documents: Sequence[Mapping[str, Any]],
    limit: int = 4,
    per_document: int = 2,
    shown: Mapping[int | str, Sequence[tuple[int, int]]] | None = None,
) -> list[dict[str, Any]]:
    """Exact spans shown when generated text is withheld: the source units closest to the question.

    `shown` maps citation ids to spans already displayed as claim evidence; quoting them again adds nothing, and
    documents holding such spans rank first because the points left out most likely sit beside verified ones.
    """
    texts = {d['citation_id']: d['text'] for d in documents}
    shown_map = {int(cid): spans for cid, spans in (shown or {}).items()}
    quotes: list[dict[str, Any]] = []

    def seen(cid: int, start: int, end: int) -> bool:
        return any(s < end and start < e for s, e in shown_map.get(cid, []))

    def admissible(cid: int, start: int, end: int) -> bool:
        same = [q for q in quotes if q['citation_id'] == cid]
        # The same sentence often sits in several retrieved chunks; one quote of it is enough.
        text = squash(texts.get(cid, '')[start:end]).casefold()
        return (len(quotes) < limit and len(same) < per_document and not seen(cid, start, end)
                and not any(q['start'] < end and start < q['end'] for q in same)
                and not any(squash(q['text']).casefold() == text for q in quotes))

    # A section heading names a topic and states nothing, so it is never offered as a quote.
    ranked = sorted(((u['score'], d['citation_id'], u) for d in selection for u in d['units']
                     if len(u['text']) >= 25 and u['kind'] != 'heading'),
                    key=lambda r: (r[1] not in shown_map, -r[0], r[1], r[2]['index']))
    for score, cid, unit in ranked:
        if admissible(cid, unit['start'], unit['end']):
            quotes.append({'citation_id': cid, 'start': unit['start'], 'end': unit['end'], 'text': unit['text'],
                           'origin': 'top_unit', 'score': score})
    return quotes


ANSWER_STATES = ('verified_answer', 'flagged_answer')
# Labels of claims that did not pass, as written in review sheets.
STATUS_NOTES = {'unconfirmed': 'chưa xác nhận', 'conflict': 'lệch nguồn', 'unchecked': 'chưa kiểm chứng'}


def displayed_text(display: Mapping[str, Any]) -> str:
    """Plain text of what the interface showed, for review sheets; a claim that did not pass carries its label."""
    if display['state'] in ANSWER_STATES:
        lines = []
        blocks = display.get('blocks') or []
        for block, marker in zip(blocks, list_markers(blocks)):
            text = ' '.join(s['text'] + ''.join(f' [{c}]' for c in s['citations'])
                            + (f" ({STATUS_NOTES[s['status']]})" if s.get('status') in STATUS_NOTES else '')
                            for s in block['sentences'])
            lines.append('  ' * block['level'] + marker + text)
        lines += [f"[{q['citation_id']}] {q['text']}" for q in display.get('quotes') or []]
        return '\n'.join(lines)
    if display.get('quotes'):
        return '\n'.join(f"[{q['citation_id']}] {q['text']}" for q in display['quotes'])
    return display.get('message') or ''


def list_markers(blocks: Sequence[Mapping[str, Any]], ordered_text: bool = False) -> list[str]:
    """The marker each block line starts with: '' for prose, '- ' for an item, '1. ', '2. ' for the items of a
    numbered list, counted per depth and restarted by any other line at that depth. With `ordered_text` a numbered
    item is written '+ ', the form strip_citations gives it, so a rebuilt draft keeps its numbering."""
    markers: list[str] = []
    counters: dict[int, int] = {}
    for block in blocks:
        level = block.get('level', 0)
        counters = {depth: count for depth, count in counters.items() if depth <= level}
        if block.get('ordered'):
            counters[level] = counters.get(level, 0) + 1
            markers.append('+ ' if ordered_text else f'{counters[level]}. ')
        else:
            counters.pop(level, None)
            markers.append('- ' if block.get('bullet') else '')
    return markers


def shown_blocks(blocks: Sequence[Mapping[str, Any]], shown: AbstractSet[int]) -> list[dict[str, Any]]:
    """Blocks without the claims left out; a lead-in line stays only while a shown claim continues it."""
    kept = []
    for position, block in enumerate(blocks):
        sentences = [s for s in block['sentences'] if s['claim'] is None or s['claim'] in shown]
        if any(s['claim'] is None for s in sentences):
            below = []
            for later in blocks[position + 1:]:
                if later['level'] <= block['level']:
                    break
                below.append(later)
            if not any(s['claim'] in shown for later in below for s in later['sentences']):
                sentences = [s for s in sentences if s['claim'] is not None]
        if sentences:
            kept.append({**block, 'sentences': sentences})
    return kept


def unique_evidence(items: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Evidence spans without repeats of one text; overlapping chunks hold the same sentence under several ids."""
    seen, kept = set(), []
    for item in items:
        key = squash(item['text']).casefold()
        if key not in seen:
            seen.add(key)
            kept.append(item)
    return kept


def claim_blocks(answer: str, expected: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Line structure of an answer; each sentence holds the index of its claim, or None for a lead-in line.

    Mirrors dacntt.verification.nli.claims_from_answer; if the claims found differ from `expected`, those are listed one per
    line instead.
    """
    blocks: list[dict[str, Any]] = []
    claims: list[str] = []
    stack: list[dict[str, Any]] = []

    def close(entry: dict[str, Any]) -> None:
        if not entry['children']:
            claims.append(entry['text'])
            entry['sentence']['claim'] = len(claims) - 1

    for raw in answer.splitlines():
        if not raw.strip():
            continue
        indent = len(raw) - len(raw.lstrip())
        bullet = bool(nli.BULLET.match(raw))
        text = re.sub(r'\*\*(.*?)\*\*', r'\1', nli.BULLET.sub('', raw)).strip()
        while stack and nli.ends_lead_in(stack[-1], indent, bullet, text.endswith(':')):
            close(stack.pop())
        block = {'bullet': bullet, 'level': len(stack), 'sentences': []}
        if re.match(r'\s*(?:\+|\d{1,2}[.)])\s', raw):
            block['ordered'] = True
        blocks.append(block)
        parts = answer_sentences(text)
        opener = parts.pop() if text.endswith(':') else None
        prefix = ': '.join(entry['text'] for entry in stack)
        for part in parts:
            claims.append(f'{prefix}: {nli.unlinked(part)}' if prefix else nli.unlinked(part))
            block['sentences'].append({'text': part, 'claim': len(claims) - 1})
        if parts:
            for entry in stack:
                entry['children'] += 1
        if opener is not None:
            sentence = {'text': opener, 'claim': None}
            block['sentences'].append(sentence)
            stack.append({'indent': indent, 'bullet': bullet, 'text': nli.unlinked(opener.rstrip(':').strip()),
                          'children': 0, 'sentence': sentence})
    while stack:
        close(stack.pop())
    if expected is not None and claims != list(expected):
        blocks = [{'bullet': False, 'level': 0, 'sentences': [{'text': claim, 'claim': i}]}
                  for i, claim in enumerate(expected)]
    return blocks


def unit_items(
    refs: Iterable[tuple[int, int]],
    units: Mapping[tuple[int, int], Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Exact source units as evidence items, without repeats of one text."""
    if not units:
        return []
    return unique_evidence([{'citation_id': cid, 'start': units[(cid, i)]['start'], 'end': units[(cid, i)]['end'],
                             'text': units[(cid, i)]['text']} for cid, i in refs if (cid, i) in units])


def answer_blocks(
    answer: str,
    verdicts: Sequence[Mapping[str, Any]],
    units: Mapping[tuple[int, int], Mapping[str, Any]] | None = None,
    shown: AbstractSet[int] | None = None,
) -> list[dict[str, Any]]:
    """Line structure of a verified answer, each sentence carrying the citations and units the gate verified.

    `units` maps (citation_id, unit index) to the evidence unit, so each claim can show its own source text.
    `shown` holds the indices of the claims to display; None displays all.
    """
    blocks = claim_blocks(answer, [v['claim'] for v in verdicts])
    if shown is not None:
        blocks = shown_blocks(blocks, shown)
    for block in blocks:
        for sentence in block['sentences']:
            index = sentence.pop('claim')
            sentence['citations'] = list(verdicts[index]['supporting_citations']) if index is not None else []
            # The exact source units that verified this claim, shown under it as its evidence.
            refs = verdicts[index]['supporting_units'] if index is not None and units else []
            sentence['evidence'] = unit_items(refs, units)
    return blocks


def draft_review(
    answer: str,
    verdicts: Sequence[Mapping[str, Any]] | None,
    units: Mapping[tuple[int, int], Mapping[str, Any]],
    question: str = '',
) -> dict[str, Any]:
    """The whole draft with the check of each claim, as the annotate policy displays it.

    Nothing is left out. A supported claim carries the units that verified it; a failed one carries its label, the
    reason and the related passage gate.review_findings chose, so the reader can compare the two. `verdicts` is None
    when no claim could be judged (verifier contract failed or verifier not loaded): every claim is then 'unchecked'.
    A number found in no retrieved passage is listed with the claim, apart when the question itself states it.
    """
    blocks = claim_blocks(answer, None if verdicts is None else [v['claim'] for v in verdicts])
    asked, spans, counts = numbers(question), {}, Counter()
    for block in blocks:
        for sentence in block['sentences']:
            index = sentence['claim']
            if index is None:
                sentence.update(status=None, citations=[], evidence=[])
                continue
            verdict = None if verdicts is None else verdicts[index]
            if verdict is None:
                sentence.update(status='unchecked', reason='not_checked', citations=[], evidence=[])
            elif verdict['status'] == 'supported':
                sentence.update(status='supported', reason=None, relation='supports',
                                citations=list(verdict['supporting_citations']),
                                evidence=unit_items(verdict['supporting_units'], units))
            else:
                nearest = verdict.get('nearest') or {}
                refs = [(nearest['citation_id'], i) for i in gate.premise_units(nearest)] if nearest else []
                evidence = unit_items(refs, units)
                # A disputed conflict also shows the passage the claim judge quoted, unless it is the differing one.
                judged = verdict.get('judge') if verdict.get('failure') == 'conflict_disputed' else None
                if judged:
                    seen = {(e['citation_id'], e['start']) for e in evidence}
                    evidence += [{**item, 'relation': 'quoted'}
                                 for item in unit_items([(judged['source'], i) for i in judged['units']], units)
                                 if (item['citation_id'], item['start']) not in seen]
                absent = verdict.get('numbers_not_in_evidence', [])
                sentence.update(status=verdict['status'], reason=verdict.get('failure'), relation=nearest.get('relation'),
                                differences=list(nearest.get('differences', [])), citations=[],
                                evidence=evidence, absent_numbers=absent,
                                asked_numbers=[n for n in absent if n in asked])
            counts[sentence['status']] += 1
            for item in sentence['evidence']:
                spans.setdefault(item['citation_id'], set()).add((item['start'], item['end']))
    return {'blocks': blocks, 'spans': {cid: sorted(v) for cid, v in spans.items()},
            'counts': {status: counts[status] for status in (*gate.STATUSES, 'unchecked')}}


def unchecked_review(answer: str | None) -> dict[str, Any] | None:
    """Review of a draft no verifier judged: the text of draft_review with every claim 'unchecked'."""
    clean, abstained_parts = split_abstentions(strip_citations(answer or ''))
    abstained = check_answer(clean, '', (), True)['abstained']
    return None if abstained or not clean.strip() else {**draft_review(clean, None, {}), 'abstained_parts': abstained_parts}


class GeneratorCalls:
    """Calls to the loaded generator for the gate. Calls and the memory of results belong to the thread that makes
    them, so requests answered in parallel threads keep their own (ResearchSession.workers)."""

    def __init__(self, generator: Any) -> None:
        self.generator = generator
        self._local = threading.local()

    @property
    def calls(self) -> list[dict[str, Any]]:
        if not hasattr(self._local, 'calls'):
            self._local.calls = []
        return self._local.calls

    @calls.setter
    def calls(self, value: list[dict[str, Any]]) -> None:
        self._local.calls = value

    @property
    def memo(self) -> dict[Any, Any] | None:
        # Results of the current request, keyed by target and text; the session sets a dict per request and clears it
        # after (ResearchSession.request_memory). Translation and meaning calls decode greedily.
        return getattr(self._local, 'memo', None)

    @memo.setter
    def memo(self, value: dict[Any, Any] | None) -> None:
        self._local.memo = value

    def _call(self, stage: str, system: str, request: Mapping[str, Any], max_new_tokens: int) -> dict[str, Any]:
        messages = [{'role': 'system', 'content': system},
                    {'role': 'user', 'content': json.dumps(request, ensure_ascii=False)}]
        response = self.generator.generate(messages, reasoning='off', max_new_tokens=max_new_tokens)
        call = {k: v for k, v in response.items() if k not in ('raw_answer', 'reasoning_text')}
        self.calls.append({'stage': stage, **call, 'output': response['raw_answer']})
        return response

    def drain(self) -> list[dict[str, Any]]:
        calls, self.calls = self.calls, []
        return calls


class GeneratorTranslator(GeneratorCalls):
    """Round-trip translation with the loaded generator. It never sees evidence and never judges support."""

    def translate(self, texts: Sequence[str], target: str) -> list[str]:
        if target not in TRANSLATE_SYSTEM or not texts or len(texts) > 40:
            raise ValueError('Unsupported translation request')
        if not all(isinstance(text, str) and text.strip() and len(text) <= 2000 for text in texts):
            raise ValueError('Invalid sentence to translate')
        memo = self.memo if self.memo is not None else {}
        pending = list(dict.fromkeys(text for text in texts if (target, text) not in memo))
        # Batches keep a long list from sharing one output budget, where one truncated response would lose every claim.
        batches, batch, chars = [], [], 0
        for text in pending:
            if batch and (len(batch) == TRANSLATION_BATCH_ITEMS or chars + len(text) > TRANSLATION_BATCH_CHARS):
                batches.append(batch)
                batch, chars = [], 0
            batch.append(text)
            chars += len(text)
        if batch:
            batches.append(batch)
        for batch in batches:
            memo.update(((target, source), text) for source, text in zip(batch, self._translate_batch(batch, target)))
        return [memo[(target, text)] for text in texts]

    def _translate_batch(self, texts: Sequence[str], target: str) -> list[str]:
        messages = [{'role': 'system', 'content': TRANSLATE_SYSTEM[target]},
                    {'role': 'user', 'content': json.dumps({'sentences': list(texts)}, ensure_ascii=False)}]
        response = self.generator.generate(messages, reasoning='off', max_new_tokens=TRANSLATE_TOKENS)
        call = {k: v for k, v in response.items() if k not in ('raw_answer', 'reasoning_text')}
        self.calls.append({'stage': 'translate_' + target, **call, 'output': response['raw_answer']})
        if not response['complete']:
            raise ValueError('Translation output was truncated')
        translations = parse_object(response['raw_answer']).get('translations')
        if (not isinstance(translations, list) or len(translations) != len(texts)
                or not all(isinstance(t, str) and 0 < len(t.strip()) <= 2000 for t in translations)):
            raise ValueError('Invalid translation list')
        return [t.strip() for t in translations]

    def same_meaning(self, pairs: Sequence[tuple[str, str]]) -> list[bool]:
        """Whether each back-translation B states what its source A states, read by the generator (MEANING_SYSTEM)."""
        memo = self.memo if self.memo is not None else {}
        pending = list(dict.fromkeys(pair for pair in pairs if ('same',) + tuple(pair) not in memo))
        for pair, verdict in zip(pending, self._judge_pairs(pending)):
            memo[('same',) + tuple(pair)] = verdict
        return [memo[('same',) + tuple(pair)] for pair in pairs]

    def _judge_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[bool]:
        verdicts = []
        for start in range(0, len(pairs), TRANSLATION_BATCH_ITEMS):
            batch = pairs[start:start + TRANSLATION_BATCH_ITEMS]
            request = {'pairs': [{'A': first, 'B': second} for first, second in batch]}
            messages = [{'role': 'system', 'content': MEANING_SYSTEM},
                        {'role': 'user', 'content': json.dumps(request, ensure_ascii=False)}]
            response = self.generator.generate(messages, reasoning='off', max_new_tokens=MEANING_TOKENS)
            call = {k: v for k, v in response.items() if k not in ('raw_answer', 'reasoning_text')}
            self.calls.append({'stage': 'translate_check', **call, 'output': response['raw_answer']})
            if not response['complete']:
                raise ValueError('Meaning judgment was truncated')
            found = parse_object(response['raw_answer']).get('verdicts')
            if not isinstance(found, list) or len(found) != len(batch) or not all(v in ('same', 'different') for v in found):
                raise ValueError('Invalid meaning verdicts')
            verdicts += [v == 'same' for v in found]
        return verdicts


class GeneratorJudge(GeneratorCalls):
    """The generator's reading of claims against numbered passages (JUDGE_SYSTEM). It returns what the model said;
    ClaimGate._judged_path decides what counts."""

    def support(
        self,
        sources: Sequence[Mapping[str, Any]],
        claims: Sequence[str],
        segments: bool = False,
    ) -> list[dict[str, Any]]:
        """{'label', 'source', 'quote'} per claim. `sources` is a list of {'source': citation id, 'title', 'text'}.
        With `segments` the judge may quote several whole sentences of one passage (JUDGE_SEGMENTS_SYSTEM).

        The passages come first and stay the same in every batch of one request, so a server with prefix caching
        reads them once. Raises ValueError on a truncated or invalid response."""
        if not sources or not claims or not all(isinstance(c, str) and c.strip() for c in claims):
            raise ValueError('Invalid claim judgment request')
        memo = self.memo if self.memo is not None else {}
        key = json.dumps(sources, ensure_ascii=False, sort_keys=True)
        stage = 'claim_judge_segments' if segments else 'claim_judge'
        pending = list(dict.fromkeys(c for c in claims if (stage, key, c) not in memo))
        # Batches of even size: a batch of one claim left over from a long list is the one models answer worst.
        count = math.ceil(len(pending) / JUDGE_BATCH_ITEMS)
        for k in range(count):
            batch = pending[k * len(pending) // count:(k + 1) * len(pending) // count]
            memo.update(((stage, key, claim), found) for claim, found in zip(batch, self._judge(sources, batch, stage)))
        return [memo[(stage, key, c)] for c in claims]

    def _judge(
        self,
        sources: Sequence[Mapping[str, Any]],
        claims: Sequence[str],
        stage: str = 'claim_judge',
    ) -> list[dict[str, Any]]:
        request = {'sources': sources, 'claims': [{'id': i, 'claim': c} for i, c in enumerate(claims, 1)]}
        system = JUDGE_SEGMENTS_SYSTEM if stage == 'claim_judge_segments' else JUDGE_SYSTEM
        response = self._call(stage, system, request, JUDGE_TOKENS)
        if not response['complete']:
            raise ValueError('Claim judgment was truncated')
        found = judge_verdicts(response['raw_answer'])
        ids = {s['source'] for s in sources}
        if not isinstance(found, list) or len(found) > len(claims):
            raise ValueError('Invalid claim verdicts')
        # Verdicts are matched by id. A claim the response leaves out is not supported: the judge only confirms, so
        # a missing verdict leaves the claim as the rules left it.
        verdicts = {}
        for item in found:
            if (not isinstance(item, dict) or item.get('id') not in range(1, len(claims) + 1)
                    or item['id'] in verdicts or item.get('label') not in JUDGE_LABELS
                    or not isinstance(item.get('quote', ''), str)):
                raise ValueError('Invalid claim verdict')
            source, quote = item.get('source', 0), item.get('quote', '').strip()
            supported = item['label'] == 'supported'
            # The source must be one passage number: a list of numbers or a missing quote is refused, not raised.
            if supported and (type(source) is not int or source not in ids or not quote):
                raise ValueError('A supported claim needs a source and a quote')
            verdicts[item['id']] = {'label': item['label'], 'source': source if supported else None,
                                    'quote': quote if supported else ''}
        missing = {'label': 'not_supported', 'source': None, 'quote': '', 'missing': True}
        return [verdicts.get(i, missing) for i in range(1, len(claims) + 1)]


def judge_verdicts(text: str) -> Any:
    """The verdict list of a judge response: {"verdicts": [...]}, or the bare list a model sometimes writes instead.
    Each item is checked afterwards, so the shape around the list changes nothing."""
    value = text.strip()
    if value.startswith('```'):
        value = re.sub(r'^```(?:json)?\s*|\s*```$', '', value)
    parsed = json.loads(value)
    return parsed.get('verdicts') if isinstance(parsed, dict) else parsed


def judge_sources(selection: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The passages the judge reads: each document's units joined as the source shows them, table rows on lines."""
    return [{'source': d['citation_id'], 'title': gate.heading(d),
             'text': '\n'.join(squash(u['text']) for u in d['units'])} for d in selection]


QUOTE_WORD = re.compile(r'\w+')
LIST_JOINERS = frozenset({'hoặc', 'và', 'or', 'and'})


def locate_quote(quote: str, doc: Mapping[str, Any], whole: bool = False) -> list[int] | None:
    """Indices of the units of `doc` that hold `quote` word for word, or None. Words are compared after NFC and
    case folding, and punctuation and line breaks are ignored, so a quote that joins two table rows or drops a final
    full stop is still found; a changed, added or dropped word is not. With `whole` the quote must hold whole units,
    from the first word of one to the last word of another; a list letter opening a unit ("a)") and a conjunction
    closing it ("hoặc:") belong to the list, so the quote may leave them out."""
    wanted = [w.casefold() for w in QUOTE_WORD.findall(unicodedata.normalize('NFC', quote))]
    if len(wanted) < JUDGE_QUOTE_WORDS:
        return None
    tokens, starts, ends = [], set(), set()
    for unit in doc['units']:
        found = [w.casefold() for w in QUOTE_WORD.findall(unicodedata.normalize('NFC', unit['text']))]
        if not found:
            continue
        starts.add(len(tokens))
        if gate.LIST_MARKER.match(unit['text']):
            starts.add(len(tokens) + 1)
        tokens += [(w, unit['index']) for w in found]
        ends.add(len(tokens))
        if found[-1] in LIST_JOINERS:
            ends.add(len(tokens) - 1)
    words = [w for w, _ in tokens]
    for start in range(len(words) - len(wanted) + 1):
        end = start + len(wanted)
        if words[start:end] == wanted and (not whole or start in starts and end in ends):
            return sorted({index for _, index in tokens[start:end]})
    return None


def same_wording(source: str, back: str) -> bool:
    """A back-translation identical to its source, or with the same words and numbers in the same order, only
    particles and punctuation changed (gate.same_content); such a pair needs no judge."""
    return squash(source).casefold() == squash(back).casefold() or gate.same_content(source, back)


def equivalent(
    forward: Sequence[float],
    backward: Sequence[float],
    source: str | None = None,
    back: str | None = None,
) -> bool:
    """Whether a back-translation says what its source says, with NLI as the judge.

    A pair of the same wording needs no entailment: an NLI model can score identical sentences below ENTAIL_MIN, so
    its scores are no evidence about such pairs. Anything else is equivalent only by mutual entailment.
    """
    if source is not None and back is not None and same_wording(source, back):
        return True
    return all(p[0] >= nli.ENTAIL_MIN and p[0] >= max(p) for p in (forward, backward))


class ClaimGate:
    """Claim gate over an NLI backend exposing count(), probabilities() and check_padding_contract().

    A translator attached with attach_translator() enables the English evidence path only after its own
    start-up contract passes. A support checker (runtime.MiniCheck, exposing support() and
    check_padding_contract()) reads the English side of that path once its own probes pass; without it the NLI
    model does.
    """

    def __init__(self, backend: Any, prune_unrelated: bool = False, checker: Any = None) -> None:
        self.backend = backend
        self.prune_unrelated = prune_unrelated
        self.translator = self.meaning_judge = self.checker = self.judge = None
        # Whether the judge reads claims that apply the question's values (attach_judge, GIVEN_PROBES), and whether it
        # may join whole sentences of one passage (SEGMENT_PROBES).
        self.reads_givens = self.reads_segments = False
        padding = backend.check_padding_contract()
        probes = gate.probe_results(backend.probabilities([(p['premise'], p['hypothesis']) for p in gate.PROBES]))
        self.contract = {'passed': bool(padding.get('padding_invariance')) and gate.contract_passed(probes),
                         'version': gate.VERSION, 'padding': padding, 'probes': probes, 'model': nli.MODEL_ID,
                         'revision': nli.REVISION, 'support_model': nli.SUPPORT_MODEL_ID,
                         'support_revision': nli.SUPPORT_REVISION, 'entail_min': nli.ENTAIL_MIN,
                         'contradiction_block': nli.CONTRADICTION_BLOCK, 'translation': None, 'judge': None,
                         'checker': self._checker_contract(checker) if checker is not None else None}
        if checker is not None and self.contract['checker']['passed']:
            self.checker = checker

    @staticmethod
    def _checker_contract(checker: Any) -> dict[str, Any]:
        """The support checker must keep its scores under padding and put every probe on its side of the threshold."""
        error = None
        try:
            padding = checker.check_padding_contract()
            probes = support.probe_results(checker.support([(p['premise'], p['hypothesis']) for p in support.PROBES]))
        except ValueError as failure:
            padding, probes, error = {}, [], str(failure)[:300]
        passed = error is None and bool(padding.get('padding_invariance')) and support.contract_passed(probes)
        return {'passed': passed, 'model': support.MODEL_ID, 'revision': support.REVISION,
                'threshold': support.THRESHOLD, 'padding': padding, 'probes': probes, 'error': error}

    def identity(self) -> dict[str, Any]:
        """Settings that decide verification outcomes, for run identities."""
        return {'version': gate.VERSION, 'model': nli.MODEL_ID, 'revision': nli.REVISION,
                'support_model': nli.SUPPORT_MODEL_ID, 'support_revision': nli.SUPPORT_REVISION,
                'entail_min': nli.ENTAIL_MIN, 'contradiction_block': nli.CONTRADICTION_BLOCK,
                'cross_lingual': self.translator is not None,
                **({'meaning_judge': True} if self.meaning_judge is not None else {}),
                **({'claim_judge': True} if self.judge is not None else {}),
                **({'judge_reads_givens': True} if self.judge is not None and self.reads_givens else {}),
                **({'judge_reads_segments': True} if self.judge is not None and self.reads_segments else {}),
                **({'checker': {'model': support.MODEL_ID, 'revision': support.REVISION,
                                'threshold': support.THRESHOLD}} if self.checker is not None else {}),
                **({'prune_unrelated': True} if self.prune_unrelated else {})}

    def attach_translator(self, translator: Any) -> dict[str, Any]:
        """Enable checks against English evidence if round-trip translation keeps the probe sentences intact.

        Safety rests on two parts that must hold without exception: every probe keeps its numbers, units, comparisons
        and negation through both translations, and the equivalence judge rejects every altered control. A faithful
        round trip the judge fails to certify only costs recall, because each claim is judged again on its own, so most
        probes, not all, must be certified.
        """
        items, controls, error = [], [], None
        try:
            english = translator.translate(list(TRANSLATION_PROBES), 'en')
            back = translator.translate(english, 'vi')
            pairs = [pair for source, text in zip(TRANSLATION_PROBES, back) for pair in ((source, text), (text, source))]
            altered = [pair for source, changed in TRANSLATION_CONTROLS for pair in ((source, changed), (changed, source))]
            probabilities = self.backend.probabilities(pairs + altered)
            for i, (source, en, bt) in enumerate(zip(TRANSLATION_PROBES, english, back)):
                failures = gate.translation_failures(source, en, bt)
                same = equivalent(probabilities[2 * i], probabilities[2 * i + 1], source, bt)
                items.append({'source': source, 'english': en, 'back_translation': bt, 'failures': failures,
                              'equivalent': same, 'passed': not failures and same})
            offset = 2 * len(TRANSLATION_PROBES)
            for i, (source, changed) in enumerate(TRANSLATION_CONTROLS):
                same = equivalent(probabilities[offset + 2 * i], probabilities[offset + 2 * i + 1], source, changed)
                controls.append({'source': source, 'altered': changed, 'rejected': not same})
        except ValueError as failure:
            error = str(failure)[:300]
        finally:
            calls = translator.drain()
        control_rejected = bool(controls) and all(c['rejected'] for c in controls)
        faithful = bool(items) and all(not i['failures'] for i in items)
        certified = sum(i['equivalent'] for i in items)
        # The judge of back-translations is the generator when it passes its own controls, else NLI. NLI scores
        # faithful Vietnamese round trips from 0.07 to 0.8, so it is only the fallback; whichever judges claims must
        # reject every control here.
        nli_judge = control_rejected and 2 * certified > len(items)
        meaning = (self._meaning_contract(translator, items)
                   if error is None and faithful and callable(getattr(translator, 'same_meaning', None)) else None)
        meaning_judge = bool(meaning and meaning['passed'])
        passed = error is None and faithful and (meaning_judge or nli_judge)
        self.contract['translation'] = {'passed': passed, 'items': items, 'controls': controls,
                                        'control_rejected': control_rejected, 'faithful': faithful,
                                        'certified': certified, 'error': error, 'model_calls': len(calls),
                                        'meaning': meaning,
                                        'equivalence': ('meaning' if meaning_judge else 'nli') if passed else None}
        self.translator = translator if passed else None
        self.meaning_judge = translator if passed and meaning_judge else None
        return self.contract['translation']

    def attach_judge(self, judge: Any) -> dict[str, Any]:
        """Let the generator read the claims the rules leave unconfirmed or call a conflict (_judged_path), once it
        rejects every negative of JUDGE_PROBES and confirms all positives but one, each read with the checks of a
        disputed conflict. It reads claims that apply the question's values (givens) only when it also passes every
        GIVEN_PROBES item. It joins whole sentences of one passage (JUDGE_SEGMENTS_SYSTEM) only when, read that way, it
        confirms every SEGMENT_PROBES positive and rejects every negative of JUDGE_PROBES and SEGMENT_PROBES."""
        items, error, calls = self._probe_judge(judge, JUDGE_PASSAGES, JUDGE_PROBES)
        negatives = [i for i in items if not i['expected']]
        positives = [i for i in items if i['expected']]
        passed = (error is None and len(items) == len(JUDGE_PROBES) and all(i['passed'] for i in negatives)
                  and sum(i['passed'] for i in positives) >= len(positives) - 1)
        given_items, given_error, given_calls = (self._probe_judge(judge, GIVEN_PASSAGES, GIVEN_PROBES) if passed
                                                 else ([], None, 0))
        # As in the main contract: every wrong comparison rejected, every right one but one confirmed, so one reading
        # that differs between sessions on the same model does not switch the reading of givens on or off.
        given_negatives = [i for i in given_items if not i['expected']]
        given_positives = [i for i in given_items if i['expected']]
        self.reads_givens = (passed and given_error is None and len(given_items) == len(GIVEN_PROBES)
                             and all(i['passed'] for i in given_negatives)
                             and sum(i['passed'] for i in given_positives) >= len(given_positives) - 1)
        segment_items, segment_error, segment_calls = (
            self._probe_judge(judge, JUDGE_PASSAGES + SEGMENT_PASSAGES, JUDGE_PROBES + SEGMENT_PROBES, segments=True)
            if passed else ([], None, 0))
        self.reads_segments = (passed and segment_error is None
                               and len(segment_items) == len(JUDGE_PROBES) + len(SEGMENT_PROBES)
                               and all(i['passed'] for i in segment_items if not i['expected'])
                               and all(i['passed'] for i in segment_items[len(JUDGE_PROBES):] if i['expected']))
        self.contract['judge'] = {'passed': passed, 'items': items, 'error': error,
                                  'model_calls': calls + given_calls + segment_calls,
                                  'negatives_rejected': sum(i['passed'] for i in negatives),
                                  'negatives': len(negatives), 'positives_confirmed': sum(i['passed'] for i in positives),
                                  'positives': len(positives),
                                  'givens': {'passed': self.reads_givens, 'items': given_items, 'error': given_error},
                                  'segments': {'passed': self.reads_segments, 'items': segment_items,
                                               'error': segment_error}}
        self.judge = judge if passed else None
        return self.contract['judge']

    def _probe_judge(
        self,
        judge: Any,
        passages: Sequence[str],
        probes: Sequence[tuple[Any, ...]],
        segments: bool = False,
    ) -> tuple[list[dict[str, Any]], str | None, int]:
        """The judge's reading of start-up probes, one passage per probe: (claim, expected[, givens]). With `segments`
        the reading that may join whole sentences of one passage."""
        selection = evidence_selection([{'citation_id': i, 'chunk_id': f'probe{i}', 'title': 'Mẫu kiểm tra',
                                         'text': text, 'language': gate.language(text)}
                                        for i, text in enumerate(passages, 1)])
        items, error = [], None
        try:
            claims = [probe[0] for probe in probes]
            sources = judge_sources(selection)
            found = judge.support(sources, claims, segments=True) if segments else judge.support(sources, claims)
            for (claim, expected, *rest), result in zip(probes, found):
                givens = frozenset(rest[0]) if rest else frozenset()
                record = self._judge_record(gate.plan_claim(claim, claim, selection, givens=givens), result, selection,
                                            gate.BLOCKING_FLAGS - WORDING_FLAGS, givens, segments)
                items.append({'claim': claim, 'expected': expected, 'label': result['label'],
                              'quote': result['quote'], 'failures': record['failures'],
                              'passed': record['accepted'] == expected})
        except ValueError as failure:
            error = str(failure)[:300]
        finally:
            calls = len(judge.drain())
        return items, error, calls

    @staticmethod
    def _judge_record(
        plan: Mapping[str, Any],
        result: Mapping[str, Any],
        selection: Sequence[Mapping[str, Any]],
        checks: AbstractSet[str] = gate.BLOCKING_FLAGS,
        givens: AbstractSet[str] = frozenset(),
        segments: bool = False,
    ) -> dict[str, Any]:
        """What the judge said about one claim and whether it counts: a 'supported' with a quote found word for word
        in the passage it names, whose units raise none of the `checks` flags against the claim. The quote need not
        hold the numbers in `givens` (question values the claim applies to the quoted rule). With `segments` a quote of
        up to JUDGE_SEGMENTS whole units of the passage joined by " … " is read as one quote of those units."""
        record = {'label': result['label'], 'source': result['source'], 'quote': result['quote'], 'failures': [],
                  'accepted': False}
        if result['label'] != 'supported':
            return record
        doc = next((d for d in selection if d['citation_id'] == result['source']), None)
        indices = locate_quote(result['quote'], doc) if doc is not None else None
        parts = [p for p in SEGMENT_BREAK.split(result['quote']) if p.strip()]
        if indices is None and doc is not None and segments and 1 < len(parts) <= JUDGE_SEGMENTS:
            found = [locate_quote(part, doc, whole=True) for part in parts]
            if all(found):
                indices = sorted({index for units in found for index in units})
                record['segments'] = len(parts)
        if indices is None:
            record['failures'] = ['quote_not_in_source']
            return record
        # A claim under a lead-in is quoted by its item; the unit opening the item's list in the same passage states
        # the lead-in (gate.lead_in_spans), so it joins the quoted units.
        if plan.get('lead_in'):
            openers = [s['unit_indices'][0] for s in gate.lead_in_spans(plan['hypothesis'], plan['lead_in'], doc,
                                                                         doc['units'])
                       if s['unit_indices'][0] < indices[0] and s['unit_indices'][1] in indices]
            if openers:
                indices = sorted({max(openers), *indices})
        units = [u for u in doc['units'] if u['index'] in indices]
        body = ' '.join(squash(u['text']) for u in units)
        head = gate.heading(doc)
        bound_table = plan.get('binding', {}).get('status') == 'bound' and len(units) == 1 and units[0]['kind'] == 'table_row'
        if bound_table:
            premise = {'citation_id': doc['citation_id'], 'kind': 'bound_row', 'unit_index': units[0]['index'],
                       'text': f'{head}: {body}', 'heading': head, 'row_text': units[0]['text'], 'row_title': doc['title']}
        else:
            premise = {'citation_id': doc['citation_id'], 'kind': 'window', 'unit_index': None, 'unit_indices': indices,
                       'unit_texts': [squash(u['text']) for u in units], 'text': f'{head}: {body}', 'heading': head,
                       'source_text': body}
        flags = gate.premise_flags(plan['hypothesis'], premise, plan.get('body'), plan.get('context'), givens)
        record.update(units=indices, failures=sorted(checks & set(flags)))
        record['accepted'] = not record['failures']
        return record

    def _judged_path(
        self,
        planned: Sequence[Mapping[str, Any]],
        verdicts: list[dict[str, Any]],
        pending: Sequence[int],
        selection: Sequence[Mapping[str, Any]],
        calls: list[dict[str, Any]],
    ) -> None:
        """The judge's reading of the claims _judgeable lets it read. An accepted verdict supports an unconfirmed claim
        from the units holding the quote. On a conflict it only disputes the label: the rules found a passage stating
        the claim otherwise and the judge one stating it as written, so the claim is unconfirmed ('conflict_disputed')
        and both passages are shown. Any other verdict leaves the claim as the rules left it, with the reading
        recorded."""
        kinds = {i: self._judgeable(planned[i], verdicts[i], self.reads_givens) for i in pending}
        sources = judge_sources(selection)
        asked, segments = list(pending), False
        while asked:
            claims = [planned[i]['hypothesis'] for i in asked]
            try:
                found = (self.judge.support(sources, claims, segments=True) if segments
                         else self.judge.support(sources, claims))
            except ValueError as failure:
                for i in asked:
                    held = verdicts[i].get('judge') if segments else None
                    verdicts[i]['judge'] = {**(held or {}), 'status': 'failed', 'error': str(failure)[:200]}
                return
            finally:
                calls.extend(self.judge.drain())
            again = self._judged_claims(planned, verdicts, asked, kinds, found, selection, segments)
            # A claim that no run of one passage states may be stated by whole sentences of it read together.
            asked, segments = (again, True) if self.reads_segments and not segments else ([], segments)

    def _judged_claims(
        self,
        planned: Sequence[Mapping[str, Any]],
        verdicts: list[dict[str, Any]],
        asked: Sequence[int],
        kinds: Mapping[int, str | None],
        found: Sequence[Mapping[str, Any]],
        selection: Sequence[Mapping[str, Any]],
        segments: bool,
    ) -> list[int]:
        """Apply one reading of the judge (_judged_path); the confirmable claims it left unconfirmed and did not
        call contradicted."""
        again = []
        for i, result in zip(asked, found):
            kind = kinds[i]
            checks = gate.BLOCKING_FLAGS if kind == 'confirm' else gate.BLOCKING_FLAGS - WORDING_FLAGS
            givens = frozenset(planned[i].get('givens') or ()) if self.reads_givens else frozenset()
            record = self._judge_record(planned[i], result, selection, checks, givens, self.reads_segments)
            if segments:
                record['reading'] = 'segments'
            held = verdicts[i]
            if not record['accepted']:
                held['judge'] = record
                if kind == 'confirm' and record['label'] != 'contradicted':
                    again.append(i)
                continue
            if kind == 'dispute':
                held.update(reason='conflict_disputed', judge=record,
                            direct={k: held.get(k) for k in ('label', 'reason', 'rule')})
                continue
            verdicts[i] = {**{k: v for k, v in held.items() if k not in ('reason', 'nearest', 'blocked_by')},
                           'label': 'supported', 'path': 'judge', 'rule': 'judge_quoted_support',
                           'supporting_citations': [record['source']],
                           'supporting_units': [(record['source'], index) for index in record['units']],
                           'judge': record, 'direct': {k: held.get(k) for k in ('label', 'reason', 'rule')}}
        return again

    @staticmethod
    def _judgeable(claim: Mapping[str, Any], verdict: Mapping[str, Any], reads_givens: bool = False) -> str | None:
        """What the judge may do with a claim: 'confirm' one the rules could only not confirm, 'dispute' a prose claim
        they call a conflict from a differing passage; None for any other (passed, table binding failed, proposition
        verdict, another script, about the sources). Table claims are not disputed: a quoted row is read without its
        columns, so a value in the wrong column would pass."""
        if gate.claim_passed(claim, verdict):
            return None
        binding = claim['binding']['status']
        # A claim that looked 'unbound' against a coincidental same-language table but bound cleanly on English
        # evidence is a cross-lingual claim eligible for judge confirmation when round-trip check was inconclusive.
        tr_bound = (binding == 'unbound' and verdict.get('reason') == 'translation_not_equivalent'
                    and (verdict.get('translation') or {}).get('binding') in {'not_table', 'bound'})
        if binding not in {'not_table', 'bound'} and not tr_bound:
            return None
        if tr_bound:
            return 'confirm'
        status, reason = gate.review_status(claim, verdict), gate.failure_reason(claim, verdict)
        if status == 'unconfirmed' and reason in JUDGED_FAILURES:
            return 'confirm'
        # A claim that applies the question's numbers to a rule lacks them in every passage by nature, and a passage
        # holding one of them by chance is compared with it as if it stated it; neither makes the claim inconsistent, so
        # the judge reads it like any unconfirmed claim. Its quote still passes every check but the givens' presence.
        if reads_givens and status == 'unconfirmed' and reason == 'claim_inconsistent_with_source' and claim.get('givens'):
            return 'confirm'
        if (status == 'conflict' and claim['binding']['status'] == 'not_table'
                and reason not in {'foreign_script', 'claim_contradicted'}
                and (verdict.get('nearest') or {}).get('relation') == 'differs'):
            return 'dispute'
        return None

    @staticmethod
    def _meaning_contract(translator: Any, items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """The generator judge of back-translations must call every control different and most probe round trips the
        same, as the NLI judge must."""
        error = None
        try:
            judged = translator.same_meaning([(i['source'], i['back_translation']) for i in items] + list(MEANING_CONTROLS))
        except ValueError as failure:
            judged, error = [], str(failure)[:300]
        finally:
            calls = translator.drain()
        probes, controls = judged[:len(items)], judged[len(items):]
        passed = error is None and len(controls) == len(MEANING_CONTROLS) and not any(controls) and 2 * sum(probes) > len(items)
        return {'passed': passed, 'probes_same': sum(probes), 'probes': len(items),
                'controls_rejected': len(controls) - sum(controls), 'controls': len(MEANING_CONTROLS), 'error': error,
                'model_calls': len(calls)}

    def _fit_premises(
        self,
        claim: dict[str, Any],
        selection: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]] | None:
        """Keep complete fitting candidates; never shorten a bound row by dropping its notes.

        A source sentence the claim copies word for word is kept whatever its length: the copy rule reads no NLI
        score, so the window does not limit it.
        """
        kept, omitted = [], []
        blocked_row = False
        claim['unscored'] = []
        for premise in claim['premises']:
            tokens = self.backend.count(*gate.nli_pair(premise['text'], claim['hypothesis']))
            if tokens <= nli.MAX_PAIR_TOKENS:
                kept.append(premise)
            elif 'copies_unit' in gate.premise_flags(claim['hypothesis'], premise, claim.get('body'), claim.get('context')):
                kept.append({**premise, 'over_window': True})
            else:
                omitted.append({'citation_id': premise['citation_id'], 'kind': premise['kind'],
                                'unit_index': premise['unit_index'], 'tokens': tokens})
                claim['unscored'].append(premise)
                blocked_row |= premise['kind'] == 'bound_row'
        claim['premise_window'] = {'limit': nli.MAX_PAIR_TOKENS, 'candidates': len(claim['premises']),
                                   'kept': 0 if blocked_row else len(kept), 'omitted': omitted,
                                   'blocked_row': blocked_row}
        return None if blocked_row or (omitted and not kept) else kept

    def _fit_all(self, planned: Sequence[dict[str, Any]], selection: Sequence[Mapping[str, Any]]) -> bool:
        over_window = False
        for claim in planned:
            kept = self._fit_premises(claim, selection)
            over_window |= kept is None
            claim['premises'] = kept or []
        return over_window

    def _unrelated(self, claim: Mapping[str, Any], premise: Mapping[str, Any]) -> bool:
        """Whether a premise's score is left out because no verdict reads it (prune_unrelated).

        A premise holding under half of the claim's content words can neither entail nor contradict it: judge() skips
        it in every rule except a verdict on a proposition, so its score only feeds diagnostics. Such premises are
        most of the planned pairs, so leaving them out makes a CPU replay much faster.
        """
        return (self.prune_unrelated and claim['binding']['status'] != 'verdict'
                and 'few_shared_words' in gate.premise_flags(claim['hypothesis'], premise, claim.get('body'),
                                                             claim.get('context')))

    def _left_out(self, claim: Mapping[str, Any], premise: Mapping[str, Any]) -> str | None:
        """Why a premise gets no NLI score, or None when it is scored."""
        if premise.get('over_window'):
            return 'copy_exceeds_nli_window'
        return 'unrelated_to_claim' if self._unrelated(claim, premise) else None

    def _score(
        self,
        planned: Sequence[Mapping[str, Any]],
        extra_pairs: Sequence[tuple[str, str]] = (),
    ) -> tuple[list[Sequence[float]], list[list[dict[str, Any]]]]:
        left_out = [[self._left_out(c, p) for p in c['premises']] for c in planned]
        pairs = list(extra_pairs) + [gate.nli_pair(p['text'], c['hypothesis']) for c, reasons in zip(planned, left_out)
                                     for p, reason in zip(c['premises'], reasons) if not reason]
        # Score identical pairs once, but retain all original citations and their deterministic checks.
        # This cache lives only for this call, so results cannot leak across requests or models.
        unique = list(dict.fromkeys(pairs))
        values = self.backend.probabilities(unique) if unique else []
        if len(values) != len(unique):
            raise ValueError('NLI returned an incomplete probability batch')
        for probs in values:
            if (len(probs) != 3 or any(not math.isfinite(p) or not 0 <= p <= 1 for p in probs)
                    or not math.isclose(sum(probs), 1.0, abs_tol=1e-4)):
                raise ValueError('NLI returned invalid probabilities')
        by_pair = dict(zip(unique, values))
        probabilities = iter(by_pair[pair] for pair in pairs)
        extra = [next(probabilities) for _ in extra_pairs]
        rows = []
        for claim, reasons in zip(planned, left_out):
            scored = gate.score_premises(claim, [UNSCORED if reason else next(probabilities) for reason in reasons])
            for entry, reason in zip(scored, reasons):
                if reason:
                    entry['unscored'] = reason
            rows.append(scored)
        return extra, rows

    @staticmethod
    def _verdict(
        claim: Mapping[str, Any],
        scored: Sequence[dict[str, Any]],
        path: str,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        verdict = {'claim': claim['claim'], 'binding': claim['binding']['status'], 'path': path,
                   **gate.judge(claim, scored, threshold),
                   'top_premises': sorted(scored, key=lambda s: -s['probs'][0])[:3],
                   'strongest_contradiction': max(scored, key=lambda s: s['probs'][2], default=None),
                   'premise_window': claim.get('premise_window', {})}
        if verdict['label'] != 'supported':
            if not claim['premises'] and verdict['premise_window'].get('omitted'):
                verdict['reason'] = 'premise_exceeds_nli_window'
            elif verdict['label'] == 'contradicted':
                verdict['reason'] = 'claim_contradicted'
            else:
                verdict['reason'] = gate.failure_reason(claim, verdict)
            if verdict['reason'] == 'claim_inconsistent_with_source' and ClaimGate._unscored_candidate(claim):
                verdict['reason'] = 'premise_exceeds_nli_window'
                verdict.pop('blocked_by', None)
            # The passage shown beside a failed claim. A bare verdict on a proposition is supported by a
            # contradiction, so its passages cannot be read this way.
            nearest = gate.review_findings(claim, scored) if claim['binding']['status'] != 'verdict' else None
            if nearest:
                verdict['nearest'] = nearest
        return verdict

    @staticmethod
    def _unscored_candidate(claim: Mapping[str, Any]) -> bool:
        """Whether a premise left out of the NLI window passes the deterministic checks.

        Inconsistency means every candidate premise failed those checks, which withholds the whole draft. A premise too
        long to score was never judged, so the claim is only unconfirmed, not inconsistent.
        """
        return any(not gate.BLOCKING_FLAGS & set(gate.premise_flags(claim['hypothesis'], p, claim.get('body'),
                                                                    claim.get('context')))
                   for p in claim.get('unscored', ()))

    @staticmethod
    def _needs_translation(claim: Mapping[str, Any], verdict: Mapping[str, Any]) -> bool:
        blockers = set(verdict.get('blocked_by') or ())
        unrelated_prose = (claim['binding']['status'] == 'not_table' and 'blocked_by' in verdict
                           and blockers <= {'number_not_in_premise', 'name_not_in_premise'})
        return (claim['language'] == 'vi' and verdict['label'] == 'not_supported'
                # Missing numbers/names in unrelated Vietnamese prose say nothing about English evidence, and nor
                # does a premise sharing under half of the claim's words (empty blocked_by).
                # Polarity, comparison, unit and table conflicts remain blocking.
                and (verdict.get('reason') != 'claim_inconsistent_with_source' or unrelated_prose)
                and verdict.get('reason') != 'foreign_script'
                and claim['binding']['status'] in {'not_table', 'unbound', 'bound'})

    def _translated_path(
        self,
        planned: Sequence[Mapping[str, Any]],
        verdicts: list[dict[str, Any]],
        pending: Sequence[int],
        selection: Sequence[Mapping[str, Any]],
        calls: list[dict[str, Any]],
    ) -> None:
        sources = [planned[i]['hypothesis'] for i in pending]
        try:
            english = self.translator.translate(sources, 'en')
            back = self.translator.translate(english, 'vi')
        except ValueError as failure:
            for i in pending:
                verdicts[i]['translation'] = {'status': 'failed', 'error': str(failure)[:200]}
            return
        finally:
            calls.extend(self.translator.drain())
        checked = []
        for i, source, en, bt in zip(pending, sources, english, back):
            failures = gate.translation_failures(source, en, bt, planned[i]['language'])
            plan = gate.plan_claim(planned[i]['claim'], en, selection, default_language='en',
                                   givens=frozenset(planned[i].get('givens') or ()))
            if planned[i].get('context'):
                plan['context'] = planned[i]['context']
            if failures:
                kept = []
            elif self.checker is not None:
                kept = self._checker_premises(plan, selection)
            else:
                kept = self._fit_premises(plan, selection)
                if kept is None:
                    failures = ['premise_exceeds_nli_window']
            plan['premises'] = kept or []
            checked.append((i, source, en, bt, failures, plan))
        tested = [c for c in checked if not c[4]]
        # NLI judges a round trip only when the generator judge is missing (attach_translator).
        pairs = [] if self.meaning_judge is not None else [
            pair for _, source, _, bt, _, _ in tested for pair in ((source, bt), (bt, source))]
        if self.checker is not None:
            extra, _ = self._score([], pairs)
            scored, threshold = self._check([c[5] for c in tested]), support.THRESHOLD
        else:
            (extra, scored), threshold = self._score([c[5] for c in tested], pairs), None
        results = {c[0]: (extra[2 * k:2 * k + 2] or None, scored[k]) for k, c in enumerate(tested)}
        asked = []
        for i, source, en, bt, failures, plan in checked:
            record = {'english': en, 'back_translation': bt, 'failures': failures, 'binding': plan['binding']['status'],
                      'support_model': support.MODEL_ID if self.checker is not None else nli.MODEL_ID}
            if failures:
                verdicts[i].update(translation=record, reason='translation_not_equivalent')
                continue
            round_trip, plan_scored = results[i]
            verdict = self._verdict(plan, plan_scored, 'translated', threshold)
            supported = plan['binding']['status'] in {'bound', 'not_table'} and gate.claim_passed(plan, verdict)
            if round_trip is None:
                same = same_wording(source, bt)
            else:
                same = equivalent(round_trip[0], round_trip[1], source, bt)
                record['equivalence'] = [float(round_trip[0][0]), float(round_trip[1][0])]
            record['label'] = verdict['label']
            if supported and not same and self.meaning_judge is not None:
                asked.append((i, source, bt, verdict, record))
            else:
                self._settle(planned, verdicts, i, verdict, record, supported, same)
        if asked:
            try:
                judged = self.meaning_judge.same_meaning([(source, bt) for _, source, bt, _, _ in asked])
            except ValueError as failure:
                judged = [False] * len(asked)
                for *_, record in asked:
                    record['meaning_error'] = str(failure)[:200]
            finally:
                calls.extend(self.meaning_judge.drain())
            for (i, _, _, verdict, record), same in zip(asked, judged):
                record['meaning'] = 'same' if same else 'different'
                self._settle(planned, verdicts, i, verdict, record, True, same)

    def _checker_premises(
        self,
        plan: dict[str, Any],
        selection: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Premises the support checker reads: the planned ones without whole documents, plus runs of two or three
        consecutive sentences (window_premises), so a supported claim still points at the sentences behind it.

        The checker reads a document in chunks and never truncates, so no window limit applies.
        """
        premises = [p for p in plan['premises'] if p['kind'] != 'document']
        if plan['binding']['status'] == 'not_table':
            held = {(p['citation_id'], tuple(p['unit_indices'])) for p in premises if p.get('unit_indices')}
            premises += [w for w in gate.window_premises(plan['hypothesis'], selection)
                         if (w['citation_id'], tuple(w['unit_indices'])) not in held]
        plan['unscored'] = []
        plan['premise_window'] = {'limit': None, 'candidates': len(premises), 'kept': len(premises), 'omitted': [],
                                  'blocked_row': False}
        return premises

    def _check(self, planned: Sequence[Mapping[str, Any]]) -> list[list[dict[str, Any]]]:
        """Scored premises from the support checker, in the NLI layout the gate reads (support_checker.as_probabilities).

        Only premises that pass the deterministic checks on numbers, units, comparisons, negation and drug names and
        hold half of the claim's words are scored: no other premise can support a claim, and the translated path reads
        no contradiction. Without the word rule the checker accepted short, general claims from unrelated sentences.
        """
        flags = [[gate.premise_flags(c['hypothesis'], p, c.get('body'), c.get('context')) for p in c['premises']]
                 for c in planned]

        def wanted(found: Sequence[str]) -> bool:
            return not (gate.BLOCKING_FLAGS | gate.UNRELATED) & set(found)
        pairs = [gate.nli_pair(p['text'], c['hypothesis']) for c, row in zip(planned, flags)
                 for p, found in zip(c['premises'], row) if wanted(found)]
        unique = list(dict.fromkeys(pairs))
        values = dict(zip(unique, self.checker.support(unique) if unique else []))
        if len(values) != len(unique) or any(not math.isfinite(v) or not 0 <= v <= 1 for v in values.values()):
            raise ValueError('Support checker returned invalid scores')
        values.update(self._nli_support([pair for pair in unique if not support.supported(values[pair])]))
        rows = []
        for claim, row in zip(planned, flags):
            probabilities, reasons = [], []
            for premise, found in zip(claim['premises'], row):
                checked = wanted(found)
                pair = gate.nli_pair(premise['text'], claim['hypothesis'])
                probabilities.append(support.as_probabilities(values[pair]) if checked else UNSCORED)
                reasons.append(None if checked else 'not_checked')
            scored = gate.score_premises(claim, probabilities)
            for entry, reason in zip(scored, reasons):
                if reason:
                    entry['unscored'] = reason
            rows.append(scored)
        return rows

    def _nli_support(self, pairs: Sequence[tuple[str, str]]) -> dict[tuple[str, str], float]:
        """Entailment of the English pairs the support checker refused, where the NLI model entails them as the
        same-language path requires (ENTAIL_MIN, ranked first); other pairs keep the checker's score.

        MiniCheck scores a claim that something causes no symptoms near zero even against the same sentence (0.03 for
        "High LDL cholesterol usually does not cause symptoms." against itself), while the NLI model entails it at
        0.99 and still reads the claim without "not" as a contradiction (0.99). The second reader only confirms.
        """
        fits = [p for p in pairs if self.backend.count(*p) <= nli.MAX_PAIR_TOKENS]
        if not fits:
            return {}
        scores = self.backend.probabilities(fits)
        return {pair: probs[0] for pair, probs in zip(fits, scores)
                if probs[0] >= nli.ENTAIL_MIN and probs[0] >= max(probs)}

    @staticmethod
    def _settle(
        planned: Sequence[Mapping[str, Any]],
        verdicts: list[dict[str, Any]],
        i: int,
        verdict: Mapping[str, Any],
        record: Mapping[str, Any],
        supported: bool,
        same: bool,
    ) -> None:
        """The outcome of one translated claim.

        The translated path only confirms: NLI read the faithful "Fiber-rich starchy foods ... one quarter of
        the plate" as contradicting NIDDK's own sentence (0.56) and page (0.98), so a failure read through a translation
        leaves the claim unconfirmed; conflicts and inconsistencies come from same-language evidence. A claim the
        English evidence supports through a back-translation judged different is 'translation_not_equivalent'; one it
        does not support keeps the reason of that check.
        """
        if supported and same:
            verdicts[i] = {**verdict, 'binding': planned[i]['binding']['status'], 'translation': record,
                           'direct': {k: verdicts[i].get(k) for k in ('label', 'reason', 'rule')}}
        elif supported:
            verdicts[i].update(translation=record, reason='translation_not_equivalent')
        else:
            reason = verdict.get('reason')
            verdicts[i].update(translation=record, reason=reason if reason in gate.UNCONFIRMED else 'claim_not_verified')
            # The passage shown beside the claim is the English one when it reads closer than any Vietnamese
            # passage; it is shown as the nearest passage only, since this path never reports a difference.
            near, held = verdict.get('nearest'), verdicts[i].get('nearest') or {}
            if (near and near.get('probs') and held.get('relation') != 'differs'
                    and near['probs'][0] > (held.get('probs') or [0.0])[0]):
                verdicts[i]['nearest'] = {**near, 'relation': 'closest', 'differences': []}

    @staticmethod
    def _rescuable(
        planned: Sequence[Mapping[str, Any]],
        verdicts: Sequence[Mapping[str, Any]],
        pending: AbstractSet[int],
    ) -> bool:
        """Whether translating the `pending` claims can still change the displayed state.

        A failed claim outside `pending` that is more than unconfirmed withholds the whole draft, and a translation
        can only turn pending claims into passed ones, so it cannot restore the draft. Translating them would cost
        two generator calls per four claims, about a minute, for a draft that stays withheld.
        """
        settled = {gate.failure_reason(c, v) for i, (c, v) in enumerate(zip(planned, verdicts))
                   if i not in pending and not gate.claim_passed(c, v)}
        return settled <= gate.UNCONFIRMED

    def verify(
        self,
        question: str,
        model_question: str,
        answer: str,
        complete: bool,
        selection: Sequence[Mapping[str, Any]],
        review: bool = False,
    ) -> dict[str, Any]:
        """Judge a draft. `state` and `blocks` are the strict decision: what may be shown when unverified text is
        withheld. With `review` (annotate policy) every claim is judged even when a check on the whole draft
        failed, and `review` holds the whole draft with a label per claim.
        """
        clean, abstained_parts = split_abstentions(strip_citations(answer))
        # A draft that only says its sources lack the point abstains in its own words (gate.source_remarks).
        remarks = gate.source_remarks(clean) if complete else 0
        if remarks:
            clean, abstained_parts = ABSTAIN, abstained_parts + remarks
        check = check_answer(clean, question, evidence_numbers(selection), complete)
        if set(cited_ids(answer)) - {d['citation_id'] for d in selection}:
            check['reasons'].append('unknown_citation_id')
        planned = []
        # A draft that restates the question's values fails the number check until the claims stating them pass.
        if ((review or set(check['reasons']) <= {'number_not_in_evidence'}) and not check['abstained']
                and self.contract['passed']):
            planned = gate.plan_claims(clean, selection, model_question)
            asked = set().union(*(p.get('givens') or () for p in planned))
            if not review and not set(check['numbers_not_in_evidence']) <= asked:
                planned = []
        self._fit_all(planned, selection)
        _, scored = self._score(planned)
        verdicts = [self._verdict(claim, s, 'direct') for claim, s in zip(planned, scored)]
        for claim, verdict in zip(planned, verdicts):
            # Characters of another script are stated by no source, so such a claim stays unconfirmed.
            if FOREIGN_SCRIPT.search(claim['claim']):
                verdict.update(label='not_supported', supporting_citations=[], supporting_units=[],
                               reason='foreign_script')
        calls = []
        pending = [i for i, (c, v) in enumerate(zip(planned, verdicts)) if self._needs_translation(c, v)]
        english_evidence = any(gate.unit_language(d, u) == 'en' for d in selection for u in d['units'])
        if pending and english_evidence and self.translator is not None:
            # A label is shown per claim under review, so a translation counts even where the draft stays withheld.
            if review or self._rescuable(planned, verdicts, set(pending)):
                for start in range(0, len(pending), TRANSLATION_BATCH_ITEMS):
                    self._translated_path(planned, verdicts, pending[start:start + TRANSLATION_BATCH_ITEMS], selection,
                                          calls)
            else:
                for i in pending:
                    verdicts[i]['translation'] = {'status': 'skipped', 'reason': 'draft_already_withheld'}
        judged = [i for i, (c, v) in enumerate(zip(planned, verdicts)) if self._judgeable(c, v, self.reads_givens)]
        if judged and self.judge is not None:
            if review or self._rescuable(planned, verdicts, set(judged)):
                self._judged_path(planned, verdicts, judged, selection, calls)
            else:
                for i in judged:
                    verdicts[i]['judge'] = {'status': 'skipped', 'reason': 'draft_already_withheld'}
        # A value the question states is in no passage, so the draft check counts it as unsupported. A claim stating it
        # passes only when a quote supports what it says of the value (premise_flags, givens), so a value every claim
        # stating it has passed is accounted for.
        absent = check['numbers_not_in_evidence']
        settled = {n for n in absent if any(n in (p.get('givens') or ()) for p in planned)
                   and all(gate.claim_passed(p, v) for p, v in zip(planned, verdicts) if n in numbers(p['claim']))}
        if settled:
            left = [n for n in absent if n not in settled]
            check = {**check, 'numbers_not_in_evidence': left, 'question_values': sorted(settled),
                     'reasons': [r for r in check['reasons'] if r != 'number_not_in_evidence' or left]}
        state, reason = gate.decide(check, planned, verdicts, self.contract['passed'])
        shown = gate.shown_claims(planned, verdicts) if state == 'verified_answer' else set()
        failures = {}
        absent = set(check['numbers_not_in_evidence'])
        for claim, verdict in zip(planned, verdicts):
            verdict['status'] = gate.review_status(claim, verdict)
            if claim.get('givens'):
                verdict['givens'] = claim['givens']
            missing = sorted(numbers(claim['claim']) & absent)
            if missing:
                verdict['numbers_not_in_evidence'] = missing
            if not gate.claim_passed(claim, verdict):
                failure = gate.failure_reason(claim, verdict)
                verdict['failure'] = failure
                failures[failure] = failures.get(failure, 0) + 1
        spans = {}
        units = {(d['citation_id'], u['index']): u for d in selection for u in d['units']}
        for index in shown:
            for cid, unit_index in verdicts[index]['supporting_units']:
                unit = units[(cid, unit_index)]
                spans.setdefault(cid, set()).add((unit['start'], unit['end']))
        outcome = {'state': state, 'reason': reason, 'answer_text': clean, 'check': check, 'claims': verdicts,
                   'blocks': answer_blocks(clean, verdicts, units, shown) if state == 'verified_answer' else None,
                   'spans': {cid: sorted(v) for cid, v in spans.items()}, 'contract_passed': self.contract['passed'],
                   'gate_version': gate.VERSION, 'failure_counts': failures, 'model_calls': calls,
                   'omitted_claims': len(planned) - len(shown) if state == 'verified_answer' else 0,
                   'shown_claims': sorted(shown), 'abstained_parts': abstained_parts}
        if review and not check['abstained']:
            outcome['review'] = draft_review(clean, verdicts if planned else None, units, question)
        return outcome
