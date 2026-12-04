"""Typed data-model schemas shared across corpus, retrieval, verification, and evaluation layers."""
from __future__ import annotations

from typing import Literal, NotRequired, TypedDict

UnitKind = Literal["heading", "sentence", "table_row", "caption", "note"]
ReviewStatus = Literal["supported", "unconfirmed", "conflict"]
DisplayPolicy = Literal["annotate", "strict"]


class EvidenceUnit(TypedDict):
    """Exact verbatim substring span inside a retrieved parent chunk."""

    index: int
    start: int
    end: int
    text: str
    kind: UnitKind


class ChunkRecord(TypedDict):
    """Reviewed corpus chunk stored in `data/chunks/<release>/chunks.jsonl`."""

    chunk_id: str
    document_id: str
    text: str
    word_count: int
    language: Literal["vi", "en"]
    section_path: list[str]
    review_method: NotRequired[str]
    heading: NotRequired[str | None]


class RetrievedDocument(TypedDict):
    """Retrieved parent chunk with citation ID and pre-split atomic evidence units."""

    citation_id: int
    chunk_id: str
    document_id: str
    title: str
    source: NotRequired[str]
    language: NotRequired[Literal["vi", "en"]]
    units: list[EvidenceUnit]


class ClaimRecord(TypedDict):
    """Atomic claim extracted from a generated answer draft."""

    lead_in: str
    body: str
    continues: bool


class ScoredPremise(TypedDict):
    """Single candidate premise with NLI/checker probabilities and deterministic gate flags."""

    citation_id: int
    chunk_id: NotRequired[str]
    premise: str
    unit_text: NotRequired[str]
    unit_texts: NotRequired[list[str]]
    unit_kind: NotRequired[str]
    kind: NotRequired[str]
    probs: list[float]
    flags: NotRequired[list[str]]


class ClaimVerdict(TypedDict):
    """Gate adjudication output for a single atomic claim."""

    label: Literal["supported", "not_supported", "contradicted"]
    best_entailment: float
    max_contradiction: float
    flags: list[str]
    supporting_citations: NotRequired[list[int]]
    reason: NotRequired[str | None]


class GateDecision(TypedDict):
    """Draft-level strict display decision produced by `dacntt.verification.gate.decide`."""

    state: str
    shown_indices: list[int]
    reasons: list[str]


class BenchmarkSummary(TypedDict, total=False):
    """Aggregated evaluation metrics returned by `dacntt.evaluation.benchmark_metrics.summarize`."""

    questions: int
    answerable: int
    unanswerable: int
    truthfulness: float | None
    rubric_recall: float | None
    contradiction_rate: float | None
    citation_f1: float | None
    aurc: float | None
