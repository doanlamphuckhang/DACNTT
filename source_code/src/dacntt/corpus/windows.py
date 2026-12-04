"""Index windows: the passages E5 embeds for each chunk.

A chunk that fits the encoder's window is one window. A longer chunk is cut into runs of whole lines and sentences
that overlap by one unit, so no window starts or ends inside a sentence. The cut is pure text work: the caller passes
the token counter of the encoder, and no model is loaded here.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
import re
from typing import Any

from dacntt.config import load_experiment_config

# Encoder window of the frozen index (configs/experiment.json, corpus.window_tokens).
WINDOW_TOKENS = int(load_experiment_config()['corpus']['window_tokens'])


def units(text: str) -> list[tuple[int, int]]:
    """Line and sentence spans of a chunk, as (start, end)."""
    spans = []
    for line in re.finditer(r'[^\n]+', text):
        start = line.start()
        for end in [m.end() for m in re.finditer(r'[.!?;](?=\s)', line.group())] + [len(line.group())]:
            if line.start() + end > start:
                spans.append((start, line.start() + end))
                start = line.start() + end
    return spans


def windows_of(
    chunk: Mapping[str, Any],
    count: Callable[[str], int],
    limit: int = WINDOW_TOKENS,
) -> list[dict[str, Any]]:
    """E5 windows of one chunk: the whole chunk when it fits `limit` tokens, else runs of whole lines and sentences
    that overlap by one unit, as the frozen index cut long chunks."""
    text = chunk['text']
    tokens = count(text)
    if tokens <= limit:
        return [{'chunk_id': chunk['chunk_id'], 'start': 0, 'end': len(text), 'text': text, 'embedding_text': text,
                 'title': '', 'tokens': tokens, 'end_reason': 'parent_end'}]
    spans, found, first = units(text), [], 0
    while first < len(spans):
        last = first
        while last + 1 < len(spans) and count(text[spans[first][0]:spans[last + 1][1]]) <= limit:
            last += 1
        start, end = spans[first][0], spans[last][1]
        piece = text[start:end]
        found.append({'chunk_id': chunk['chunk_id'], 'start': start, 'end': end, 'text': piece, 'embedding_text': piece,
                      'title': '', 'tokens': count(piece),
                      'end_reason': 'parent_end' if last == len(spans) - 1 else 'sentence_or_line'})
        if last == len(spans) - 1:
            break
        first = max(last, first + 1)
    return found
