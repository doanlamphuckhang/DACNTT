"""Claim gate: deterministic checks around neural verification of each claim of a draft.

Paraphrase, cross-lingual meaning and inference are left to the NLI pair (bge-m3-zeroshot entailment, mDeBERTa
contradiction), MiniCheck on English evidence and the quote-checked claim judge. The deterministic part checks five
kinds of invariant that those models blur. Each kind is implemented by regular expressions and word lists written
for the Vietnamese guidelines and the English NIDDK and NHLBI pages of the corpus (configs/domain_lexicon.json holds
the domain words), so a new specialty or source style needs its own review of these rules:

1. Numeric & dimensional fidelity (`numeric.py`): every clinical number (excluding heading/name/scope identifiers)
   must appear in the supporting premise with compatible canonical unit and comparison operator.
2. Drug entity identity (`polarity.py`): drugs named in the claim must appear in the supporting premise; passages
   about other drugs neither support nor refute it.
3. Polarity & topicality (`polarity.py`): opposite direction words or clause-level negation flips are flagged
   (prose conflicts may be disputed by the Claim Judge on double negations), and unrelated passages are excluded.
4. Table row & column binding (`tables.py`): numeric table claims bind to their row via leading key cells, verify
   column alignment and cell negation, and emit per-column premises for long multi-column rows.
5. Exact verbatim copy & round-trip translation invariants (`copying.py`, `adjudicator.py`): verbatim quotes of a
   source unit/window bypass NLI (including over-window units), and round-trip translations preserve language,
   numbers, units, comparisons, and negation.
"""
from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
from pathlib import Path
from typing import Any

from dacntt.config import config_dir, load_json_config
from dacntt.guardrails.checks import VI_LETTERS, canonical, numbers, squash

from .adjudicator import (
    BLOCKING_FLAGS,
    CONFLICT_FLAGS,
    MISSING_FLAGS,
    PROBES,
    REASON_ORDER,
    STATUSES,
    UNCONFIRMED,
    blocked_by,
    claim_passed,
    contract_passed,
    decide,
    failure_reason,
    judge,
    other_entries,
    premise_flags,
    premise_units,
    probe_results,
    review_findings,
    review_status,
    score_premises,
    shortest_spans,
    shown_claims,
    translation_failures,
)
from .copying import (
    ATTRIBUTION,
    BULLET_MARK,
    CONNECTIVE,
    DASHES,
    PARTICLES,
    SAME_WORDING,
    SOURCE_NOUNS,
    UNIT_TOKEN,
    YEAR_LABEL,
    copies,
    copy_tokens,
    plain_attribution,
    plain_wording,
    same_content,
    without_attribution,
    without_opening,
)
from .numeric import (
    AGE_BEFORE,
    COMPARISON_WORDS,
    DIRECTION,
    DURATION_AFTER,
    EQUIVALENT_GAP,
    FLOATING,
    FLOATING_GAP,
    LEADING,
    MM_HG,
    OCLOCK,
    OVER_AT_END,
    RANGE_AFTER,
    RANGE_BEFORE,
    SLASH,
    TRAILING,
    UNIT_HEAD,
    UNIT_NAMES,
    UNIT_TAIL,
    UNIT_WORD,
    WEIGHT_WORDS,
    implicit_one_units,
    number_unit_pairs,
    number_units,
    quantities,
    relation_conflicts,
    relation_differs,
    relation_gaps,
    relations,
    unit_conflicts,
)
from .polarity import (
    ASKED_CLAUSE,
    CONFLICT_SHARED_WORDS,
    DRUG_ALIASES,
    DRUG_NAMES,
    FUNCTION_WORDS,
    MIN_SHARED_WORDS,
    NEGATED_COMPARISON,
    NEGATED_PHRASE,
    NEGATION,
    NEGATORS,
    NOT_NEGATION,
    OPPOSITE,
    OTHER_SUBJECT,
    SAME_NEGATION,
    SCOPE_BREAK,
    UNRELATED,
    content_count,
    drug_names,
    negation_words,
    outside_title,
    phrase_marks,
    polarity_flipped,
    related_flip,
    same_statement,
    shared_words,
    uncovered_words,
    value_binding_conflicts,
    without_false_negations,
)
from .premises import (
    MAX_JOINED_UNITS,
    MAX_LIST_RUN,
    WINDOW_SIZES,
    bind_claim,
    claim_premises,
    lead_in_spans,
    plan_claim,
    plan_claims,
    source_runs,
    window_premises,
)
from .tables import (
    CELL_PIECE_BREAK,
    alignment_flags,
    cell_pieces,
    cell_values,
    columns_named,
    label_unit,
    labeled_cells,
    mentioned_cells,
    named_row,
    row_cell_premises,
    row_flags,
    row_key_words,
    row_pairs,
    table_rows,
    used_pieces,
)
from .text import (
    ABBREVIATION,
    ABOUT_SOURCES,
    ANAPHOR,
    CANNOT,
    CLAUSE_BREAK,
    CONTRACTION,
    CONTRACTION_STEMS,
    DIABETES_TYPE,
    GENERIC,
    LIST_MARKER,
    NAME_HYPHEN,
    NUMBER,
    PROPOSITION,
    QUALIFIER,
    RESPECTIVELY,
    SCOPE_TYPE,
    SCOPE_TYPE_TEXT,
    SENTENCE_BREAK,
    SOURCE_ABBREVIATIONS,
    TERMS,
    TYPE_WORDS,
    VERDICT,
    WORD,
    WORD_BEFORE,
    expanded,
    heading,
    language,
    nli_pair,
    number_names,
    premise_body,
    source_remarks,
    spelled_out,
    stated_values,
    tokens,
    unit_language,
    whole_terms,
)

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(__file__).resolve().parents[4]
GATE_FILES = (
    'src/dacntt/verification/gate/__init__.py',
    'src/dacntt/verification/gate/text.py',
    'src/dacntt/verification/gate/numeric.py',
    'src/dacntt/verification/gate/polarity.py',
    'src/dacntt/verification/gate/copying.py',
    'src/dacntt/verification/gate/tables.py',
    'src/dacntt/verification/gate/premises.py',
    'src/dacntt/verification/gate/adjudicator.py',
    'src/dacntt/guardrails/checks.py',
    'src/dacntt/verification/evidence_units.py',
    'src/dacntt/verification/nli.py',
    'src/dacntt/verification/support_checker.py',
)
GATE_LEXICON = 'domain_lexicon.json'
GATE_SETTINGS = ('nli_support', 'nli_contradiction', 'english_support_checker')


def gate_settings(folder: str | Path | None = None) -> dict[str, Any]:
    """Verifier models, revisions and thresholds of the active experiment config."""
    models = load_json_config('experiment.json', str(Path(folder) if folder else config_dir()))['models']
    return {name: models[name] for name in GATE_SETTINGS}


def code_fingerprint(
    folder: str | Path = PROJECT_ROOT,
    names: Sequence[str] = GATE_FILES,
    config_folder: str | Path | None = None,
) -> str:
    """Deterministic identity of the gate computed from its source files, lexicon, and thresholds."""
    checksum = hashlib.sha256()
    for name in names:
        path = Path(folder) / name
        if path.is_file():
            checksum.update(name.encode() + b'\0' + path.read_bytes().replace(b'\r\n', b'\n') + b'\0')
    configs = Path(config_folder) if config_folder else config_dir()
    lexicon = (configs / GATE_LEXICON).read_bytes().replace(b'\r\n', b'\n')
    settings = json.dumps(gate_settings(configs), sort_keys=True, ensure_ascii=False).encode('utf-8')
    checksum.update(GATE_LEXICON.encode() + b'\0' + lexicon + b'\0' + b'settings\0' + settings + b'\0')
    return checksum.hexdigest()[:12]


VERSION = code_fingerprint()

__all__ = [
    'ABBREVIATION', 'ABOUT_SOURCES', 'AGE_BEFORE', 'ANAPHOR', 'ASKED_CLAUSE', 'ATTRIBUTION',
    'BLOCKING_FLAGS', 'BULLET_MARK', 'CANNOT', 'CELL_PIECE_BREAK', 'CLAUSE_BREAK',
    'COMPARISON_WORDS', 'CONFLICT_FLAGS', 'CONFLICT_SHARED_WORDS', 'CONNECTIVE', 'CONTRACTION',
    'CONTRACTION_STEMS', 'DASHES', 'DIABETES_TYPE', 'DIRECTION', 'DRUG_ALIASES', 'DRUG_NAMES',
    'DURATION_AFTER', 'EQUIVALENT_GAP', 'FLOATING', 'FLOATING_GAP', 'FUNCTION_WORDS',
    'GATE_FILES', 'GATE_LEXICON', 'GATE_SETTINGS', 'GENERIC', 'LEADING', 'LIST_MARKER',
    'MAX_JOINED_UNITS', 'MAX_LIST_RUN', 'MIN_SHARED_WORDS', 'MISSING_FLAGS', 'MM_HG',
    'NAME_HYPHEN', 'NEGATED_COMPARISON', 'NEGATED_PHRASE', 'NEGATION', 'NEGATORS',
    'NOT_NEGATION', 'NUMBER', 'OCLOCK', 'OPPOSITE', 'OTHER_SUBJECT', 'OVER_AT_END',
    'PACKAGE_ROOT', 'PARTICLES', 'PROBES', 'PROPOSITION', 'QUALIFIER', 'RANGE_AFTER',
    'RANGE_BEFORE', 'REASON_ORDER', 'RESPECTIVELY', 'SAME_NEGATION', 'SAME_WORDING',
    'SCOPE_BREAK', 'SCOPE_TYPE', 'SCOPE_TYPE_TEXT', 'SENTENCE_BREAK', 'SLASH',
    'SOURCE_ABBREVIATIONS', 'SOURCE_NOUNS', 'STATUSES', 'TERMS', 'TRAILING', 'TYPE_WORDS',
    'UNCONFIRMED', 'UNIT_HEAD', 'UNIT_NAMES', 'UNIT_TAIL', 'UNIT_TOKEN', 'UNIT_WORD',
    'UNRELATED', 'VERDICT', 'VERSION', 'VI_LETTERS', 'WEIGHT_WORDS', 'WINDOW_SIZES', 'WORD',
    'WORD_BEFORE', 'YEAR_LABEL',
    'alignment_flags', 'bind_claim', 'blocked_by', 'canonical', 'cell_pieces', 'cell_values',
    'claim_passed', 'claim_premises', 'code_fingerprint', 'columns_named', 'content_count',
    'contract_passed', 'copies', 'copy_tokens', 'decide', 'drug_names', 'expanded',
    'failure_reason', 'gate_settings', 'heading', 'implicit_one_units', 'judge', 'label_unit', 'labeled_cells',
    'language', 'lead_in_spans', 'mentioned_cells', 'named_row', 'negation_words', 'nli_pair',
    'number_names', 'number_unit_pairs', 'number_units', 'numbers', 'other_entries',
    'outside_title', 'phrase_marks', 'plain_attribution', 'plain_wording', 'plan_claim',
    'plan_claims', 'polarity_flipped', 'premise_body', 'premise_flags', 'premise_units',
    'probe_results', 'quantities', 'related_flip', 'relation_conflicts', 'relation_differs',
    'relation_gaps', 'relations', 'review_findings', 'review_status', 'row_cell_premises',
    'row_flags', 'row_key_words', 'row_pairs', 'same_content', 'same_statement',
    'score_premises', 'shared_words', 'shortest_spans', 'shown_claims', 'source_remarks',
    'source_runs', 'spelled_out', 'squash', 'stated_values', 'table_rows', 'tokens',
    'translation_failures', 'uncovered_words', 'unit_conflicts', 'unit_language',
    'used_pieces', 'value_binding_conflicts', 'whole_terms', 'window_premises', 'without_attribution',
    'without_false_negations', 'without_opening',
]
