"""Multilingual NLI of the claim gate: whether an exact evidence unit entails or contradicts a claim.

Two pinned encoders (MIT) read each pair, and the gate sees one probability triple per pair (entailment, neutral,
contradiction):
- support model, MoritzLaurer/bge-m3-zeroshot-v2.0 @ 9abf1c8: the entailment probability. It is trained to tell
  entailment from not-entailment, so it has no contradiction label.
- verifier, MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 @ b5113eb: the contradiction probability. Its
  card reports XNLI vi accuracy 0.793 and machine translated training data.

The verifier alone read Vietnamese guideline sentences poorly: 5 of 40 pairs of a sentence with itself reached 0.85. An
audit of 440 controlled pairs from the Bộ Y tế guidelines (copies, attributions, lead-ins, long windows and synonyms
against changed numbers, comparisons, negations, swapped scopes and unrelated sentences) and 36 hand-labelled claims of
an earlier benchmark run, at no more than 2% entailment on the negatives, accepted 88% of the positive pairs and 86% of
the labelled true claims with the support model, against 30% and 14% with the verifier. ENTAIL_MIN 0.70 sits above the
0.50 that audit allowed, as a margin for its small labelled set. Probes are fixed before any measurement run.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import math
import re
from typing import Any

from dacntt.config import load_experiment_config
from dacntt.guardrails.checks import answer_parts
from dacntt.schemas import ClaimRecord

_EXP = load_experiment_config()['models']
MODEL_ID = _EXP['nli_contradiction']['repo']
REVISION = _EXP['nli_contradiction']['revision']
# Pinned file checksums live beside the revision in configs/experiment.json, so a new revision brings its own.
SHA256 = dict(_EXP['nli_contradiction']['sha256'])
SUPPORT_MODEL_ID = _EXP['nli_support']['repo']
SUPPORT_REVISION = _EXP['nli_support']['revision']
SUPPORT_SHA256 = dict(_EXP['nli_support']['sha256'])
SUPPORT_LABELS = ('entailment', 'not_entailment')
LABELS = ('entailment', 'neutral', 'contradiction')
ENTAIL_MIN = float(_EXP['nli_support']['entail_min'])
CONTRADICTION_BLOCK = float(_EXP['nli_contradiction']['contradiction_block'])
MAX_PAIR_TOKENS = 512

# Synthetic, non-medical probes. Gating probes must all pass; numeric presence is already
# enforced deterministically, so the number-swap probe is diagnostic only.
PROBES = [
    {'premise': 'Thư viện A mở cửa từ 8 giờ đến 17 giờ vào ngày thường.',
     'hypothesis': 'Vào ngày thường, thư viện A mở cửa lúc 8 giờ.', 'expected': 'supported', 'gating': True},
    {'premise': 'Thư viện A mở cửa từ 8 giờ đến 17 giờ vào ngày thường.',
     'hypothesis': 'Thư viện A đóng cửa cả ngày vào ngày thường.', 'expected': 'not_supported', 'gating': True},
    {'premise': 'Thư viện A mở cửa từ 8 giờ đến 17 giờ vào ngày thường.',
     'hypothesis': 'Thư viện A cho mượn tối đa 5 cuốn sách mỗi lần.', 'expected': 'not_supported', 'gating': True},
    {'premise': 'Visitors must show a valid membership card to enter reading room B.',
     'hypothesis': 'Muốn vào phòng đọc B phải xuất trình thẻ thành viên còn hạn.', 'expected': 'supported', 'gating': True},
    {'premise': 'Visitors must show a valid membership card to enter reading room B.',
     'hypothesis': 'Phòng đọc B không yêu cầu thẻ thành viên.', 'expected': 'not_supported', 'gating': True},
    {'premise': 'Nhóm khách: Trẻ em | Giá vé: 10 nghìn đồng',
     'hypothesis': 'Vé cho người lớn có giá 10 nghìn đồng.', 'expected': 'not_supported', 'gating': True},
    {'premise': 'Thư viện A mở cửa từ 8 giờ đến 17 giờ vào ngày thường.',
     'hypothesis': 'Vào ngày thường, thư viện A mở cửa từ 9 giờ đến 17 giờ.', 'expected': 'not_supported', 'gating': False},
]

BULLET = re.compile(r'^\s*(?:[-*•+]|\d{1,2}[.)])\s+')
# Openers that only link a sentence to the one before it, for an answer that reads as connected prose. They assert
# nothing, so every claim is checked, and every shown sentence graded, without them (unlinked): a linking word never
# changes a label or a benchmark score. Openers of cause, contrast or time ("Do đó", "Tuy nhiên", "Sau đó") stay,
# since they say how two statements relate and the sentence is checked with them.
LINKING = re.compile(r'^(?:ngoài ra|bên cạnh đó|hơn nữa|thêm vào đó|đồng thời|cụ thể)\s*,\s*', re.I)


def unlinked(text: str) -> str:
    """A sentence without its linking opener ("Ngoài ra, metformin ..." reads "Metformin ...")."""
    rest = LINKING.sub('', text, count=1)
    return rest[:1].upper() + rest[1:] if rest != text else text


def claims_from_answer(answer: str) -> list[str]:
    """Standalone claims: bullet items inherit their lead-in lines; a lead-in without items is a claim."""
    return [f'{lead_in}: {body}' if lead_in else body for lead_in, body in claim_parts(answer)]


def claim_parts(answer: str) -> list[tuple[str, str]]:
    """(lead-in, body) of each claim of claims_from_answer; the lead-in is '' when the claim has none."""
    return [(claim['lead_in'], claim['body']) for claim in claim_details(answer)]


def ends_lead_in(entry: Mapping[str, Any], indent: int, bullet: bool, lead_in: bool) -> bool:
    """Whether a new line ends the open lead-in `entry`.

    A shallower line does. At the same depth a plain line does, and so does a bullet that is itself a lead-in
    after a bullet lead-in. Other bullets at that depth are its items: a model often writes "- Metformin:" and then
    its items without indenting them, and read as separate lines they lost the drug they are about.
    """
    if entry['indent'] != indent:
        return entry['indent'] > indent
    return not bullet or (entry['bullet'] and lead_in)


def claim_details(answer: str) -> list[ClaimRecord]:
    """Each claim as {'lead_in', 'body', 'continues'}; `continues` marks a part after a semicolon in its sentence."""
    claims: list[ClaimRecord] = []
    stack: list[dict[str, Any]] = []

    def close(entry: dict[str, Any]) -> None:
        if not entry['children']:
            claims.append({'lead_in': '', 'body': entry['text'], 'continues': False})

    for raw in answer.splitlines():
        if not raw.strip():
            continue
        indent = len(raw) - len(raw.lstrip())
        bullet = bool(BULLET.match(raw))
        text = re.sub(r'\*\*(.*?)\*\*', r'\1', BULLET.sub('', raw)).strip()
        while stack and ends_lead_in(stack[-1], indent, bullet, text.endswith(':')):
            close(stack.pop())
        parts = answer_parts(text)
        # Only the last sentence of a line ending in a colon opens what follows; the sentences before it are claims.
        opener = parts.pop()[0] if text.endswith(':') else None
        prefix = ': '.join(entry['text'] for entry in stack)
        for sentence, continues in parts:
            claims.append({'lead_in': prefix, 'body': unlinked(sentence), 'continues': continues})
        if parts:
            for entry in stack:
                entry['children'] += 1
        if opener is not None:
            stack.append({'indent': indent, 'bullet': bullet, 'text': unlinked(opener.rstrip(':').strip()),
                          'children': 0})
    while stack:
        close(stack.pop())
    return [c for c in claims if (f"{c['lead_in']}: {c['body']}" if c['lead_in'] else c['body']).strip()]


def judge_claim(scored: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """scored: [{'citation_id', 'probs': [entailment, neutral, contradiction]}]."""
    best_entailment = max((s['probs'][0] for s in scored), default=0.0)
    max_contradiction = max((s['probs'][2] for s in scored), default=0.0)
    support = sorted({s['citation_id'] for s in scored
                      if s['probs'][0] >= ENTAIL_MIN and s['probs'][0] >= max(s['probs'])})
    if max_contradiction >= CONTRADICTION_BLOCK:
        label = 'contradicted'
    elif support:
        label = 'supported'
    else:
        label = 'not_supported'
    return {'label': label, 'supporting_citations': support,
            'best_entailment': best_entailment, 'max_contradiction': max_contradiction}


def probe_results(
    probabilities: Iterable[Sequence[float]],
    probes: Sequence[Mapping[str, Any]] = PROBES,
) -> list[dict[str, Any]]:
    """Malformed or partial backend output must never enable verification."""
    prob_list = list(probabilities)
    if len(prob_list) != len(probes):
        return []
    results = []
    for probe, probs in zip(probes, prob_list):
        try:
            probs = [float(p) for p in probs]
        except (TypeError, ValueError, OverflowError):
            return []
        if (len(probs) != 3 or any(not math.isfinite(p) or not 0 <= p <= 1 for p in probs)
                or not math.isclose(sum(probs), 1.0, abs_tol=1e-4)):
            return []
        label = judge_claim([{'citation_id': 1, 'probs': probs}])['label']
        results.append({**probe, 'probs': probs, 'label': label,
                        'correct': (label == 'supported') == (probe['expected'] == 'supported')})
    return results


def contract_passed(
    results: Sequence[Mapping[str, Any]],
    probes: Sequence[Mapping[str, Any]] = PROBES,
) -> bool:
    if len(results) != len(probes) or not any(p['gating'] for p in probes):
        return False
    for result, probe in zip(results, probes):
        if any(result.get(key) != probe[key] for key in ('premise', 'hypothesis', 'expected', 'gating')):
            return False
        label = result.get('label')
        if label not in {'supported', 'not_supported', 'contradicted'}:
            return False
        if probe['gating'] and (label == 'supported') != (probe['expected'] == 'supported'):
            return False
    return True

