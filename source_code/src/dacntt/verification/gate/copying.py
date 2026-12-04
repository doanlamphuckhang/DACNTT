"""Minimal verbatim quote matching, verified source-attribution stripping, and back-translation wording check."""
from __future__ import annotations

from collections.abc import Mapping
import re
from typing import Any

from dacntt.config import load_domain_lexicon
from dacntt.guardrails.checks import canonical, numbers
from .polarity import uncovered_words
from .text import LIST_MARKER, spelled_out

_LEXICON = load_domain_lexicon()

ATTRIBUTION = re.compile(r'^(?:theo|according to)\s+([^,]{1,80}),\s*', re.I)
SOURCE_NOUNS = frozenset({'trang', 'page', 'website', 'site', 'web', 'mục', 'phần', 'section', 'bài', 'article'})
YEAR_LABEL = re.compile(r'(?<![^\W\d_])năm\s+(?=\d{4}(?!\d))', re.I)

BULLET_MARK = re.compile(r'^\s*(?:[-•*+]\s*)+')
# Additive/note openers that do not alter what the sentence itself asserts (causal/conditional openers stay).
CONNECTIVE = re.compile(
    r'^(?:(?:đặc biệt|ngoài ra|bên cạnh đó|hơn nữa|đồng thời|tuy nhiên|ngược lại|còn)(?![^\W\d_])\s*,?'
    r'|(?:lưu ý|chú ý|chú thích|ghi chú)\s*:)\s*',
    re.I,
)

SAME_WORDING = tuple((re.compile(pat, re.I), repl) for pat, repl in _LEXICON['same_wording'])
UNIT_TOKEN = re.compile(r'\d+(?:[.,]\d+)?|[^\W\d_]+|[%<>\u2264\u2265=+\u00b1\u00d7/~\u2248-]')
DASHES = re.compile(r'[\u2010-\u2015\u2212]')

# Vietnamese grammatical particles a faithful round-trip translation may insert or drop without altering meaning.
PARTICLES = frozenset({'thì', 'mà', 'là', 'của', 'các', 'những', 'việc', 'vào'})


def plain_attribution(text: str) -> str:
    """Normalize 'Theo Bộ Y tế năm 2020, ...' -> 'Theo Bộ Y tế 2020, ...' while keeping the year checked."""
    match = ATTRIBUTION.match(text)
    return YEAR_LABEL.sub('', match.group()) + text[match.end():] if match else text


def without_attribution(text: str, heading_text: str) -> str:
    """Strip an opening 'Theo <source>, ' attribution only when all its words and numbers appear in `heading_text`."""
    form = plain_attribution(text)
    match = ATTRIBUTION.match(form)
    if (not match or set(uncovered_words(match.group(1), heading_text)) - SOURCE_NOUNS
            or not numbers(match.group(1)) <= numbers(heading_text)):
        return text
    return form[match.end():]


def without_opening(text: str) -> str:
    """Strip leading list letter, bullet marker, and optional additive/note opener."""
    return CONNECTIVE.sub('', BULLET_MARK.sub('', LIST_MARKER.sub('', text)).lstrip(), count=1)


def plain_wording(text: str) -> str:
    """Expand source abbreviations and normalize config-defined equivalent phrasing."""
    text = spelled_out(text)
    for pattern, word in SAME_WORDING:
        text = pattern.sub(word, text)
    return text


def copy_tokens(text: str) -> list[str]:
    """Canonical sequence of words, numbers, and semantic operators for exact verbatim comparison.

    Spacing, punctuation, list markers, and PDF-duplicated consecutive words ('so với với giả dược') are normalized;
    semantic signs (-, /, %, <, >, <=, >=, =, +, +/-, x, ~, approx) are preserved so '-2,5' != '2,5' and '130/80' != '130 80'.
    """
    text = BULLET_MARK.sub('', LIST_MARKER.sub('', plain_wording(text)))
    found: list[str] = []
    for token in UNIT_TOKEN.findall(DASHES.sub('-', text.casefold())):
        token = canonical(token) if token[0].isdigit() else token
        if not (found and token == found[-1] and token.isalpha()):
            found.append(token)
    return found


def same_content(first: str, second: str) -> bool:
    """Whether two sentences share identical words, numbers, and signs in order up to `PARTICLES`."""
    core = [w for w in copy_tokens(first) if w not in PARTICLES]
    return bool(core) and core == [w for w in copy_tokens(second) if w not in PARTICLES]


def copies(hypothesis: str, premise: Mapping[str, Any]) -> bool:
    """Whether `hypothesis` is an exact verbatim copy of a single unit or contiguous window premise,
    allowing only verified heading attribution and optional leading bullet/connective removal."""
    if premise.get('kind') == 'unit' and 'unit_text' in premise:
        raw = premise['unit_text']
        targets = [t for t in (copy_tokens(raw), copy_tokens(without_opening(raw))) if t]
    elif premise.get('kind') == 'window' and premise.get('unit_texts'):
        texts = premise['unit_texts']
        full = [w for text in texts for w in copy_tokens(text)]
        stripped = copy_tokens(without_opening(texts[0])) + [w for text in texts[1:] for w in copy_tokens(text)]
        targets = [t for t in (full, stripped) if t]
    else:
        return False
    if not targets:
        return False
    if copy_tokens(hypothesis) in targets:
        return True
    head = premise.get('heading') or ''
    if not head and 'unit_text' in premise and premise.get('text', '').endswith(premise['unit_text']):
        head = premise['text'][:-len(premise['unit_text'])]
    rest = without_attribution(hypothesis, head)
    return rest != hypothesis and copy_tokens(rest) in targets
