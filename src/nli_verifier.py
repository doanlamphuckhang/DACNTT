"""Multilingual NLI gate: every displayed claim must be entailed by one exact evidence unit.

Model: MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 @ b5113eb (MIT), downloaded
with user approval. Its card reports XNLI vi accuracy 0.793, ANLI about 0.5, and machine
translated training data; it is not validated on medical tables. Thresholds and probes are
fixed before any development run and are not tuned on it.
"""
import math
import re

from answer_checks import answer_parts

MODEL_ID = 'MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7'
REVISION = 'b5113eb38ab63efdd7f280f8c144ea8b13f978ce'
SHA256 = {'model.safetensors': '7c8e29f1115986d032e92b0fbaa0bdef1062a46f658b08705f237c05014a8541',
          'spm.model': '13c8d666d62a7bc4ac8f040aab68e942c861f93303156cc28f5c7e885d86d6e3',
          'tokenizer.json': 'e23095eb61ba944c7be3a5d3e8ec19e37ce7ced0daa03550bde03e83c21b3f8a'}
LABELS = ('entailment', 'neutral', 'contradiction')
ENTAIL_MIN = 0.85
CONTRADICTION_BLOCK = 0.80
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


def claims_from_answer(answer):
    """Standalone claims: bullet items inherit their lead-in lines; a lead-in without items is a claim."""
    return [f'{lead_in}: {body}' if lead_in else body for lead_in, body in claim_parts(answer)]


def claim_parts(answer):
    """(lead-in, body) of each claim of claims_from_answer; the lead-in is '' when the claim has none."""
    return [(claim['lead_in'], claim['body']) for claim in claim_details(answer)]


def ends_lead_in(entry, indent, bullet, lead_in):
    """Whether a new line ends the open lead-in `entry`.

    A shallower line does. At the same depth a plain line does, and so does a bullet that is itself a lead-in
    after a bullet lead-in. Other bullets at that depth are its items: a model often writes "- Metformin:" and then
    its items without indenting them, and read as separate lines they lost the drug they are about.
    """
    if entry['indent'] != indent:
        return entry['indent'] > indent
    return not bullet or (entry['bullet'] and lead_in)


def claim_details(answer):
    """Each claim as {'lead_in', 'body', 'continues'}; `continues` marks a part after a semicolon in its sentence."""
    claims, stack = [], []

    def close(entry):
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
        if text.endswith(':'):
            stack.append({'indent': indent, 'bullet': bullet, 'text': text.rstrip(':').strip(), 'children': 0})
            continue
        prefix = ': '.join(entry['text'] for entry in stack)
        for sentence, continues in answer_parts(text):
            claims.append({'lead_in': prefix, 'body': sentence, 'continues': continues})
        for entry in stack:
            entry['children'] += 1
    while stack:
        close(stack.pop())
    return [c for c in claims if (f"{c['lead_in']}: {c['body']}" if c['lead_in'] else c['body']).strip()]


def judge_claim(scored):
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


def probe_results(probabilities, probes=PROBES):
    """Malformed or partial backend output must never enable verification."""
    probabilities = list(probabilities)
    if len(probabilities) != len(probes):
        return []
    results = []
    for probe, probs in zip(probes, probabilities):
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


def contract_passed(results, probes=PROBES):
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

