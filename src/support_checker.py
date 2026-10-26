"""Grounded fact-checker for English evidence: MiniCheck-Flan-T5-Large.

Tang, Laban, Durrett, "MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents", EMNLP 2024
(arXiv:2404.10774). On LLM-AggreFact it reaches 74.7 balanced accuracy against 61-68 for sentence NLI models and 75.3
for GPT-4. The translated path reads a claim's English translation against English source text with it instead of
the XNLI model, which judged faithful translations of NIDDK sentences as unsupported or contradicted.

This module holds what can be tested without the model: the pinned files, the decision rule, the document chunks
and the start-up probes. colab/runtime.py loads the model.
"""
import re

MODEL_ID = 'lytang/MiniCheck-Flan-T5-Large'
REVISION = '96eafd01cee2d16cf81aaa2fb226b14f422a37b3'
LICENSE = 'MIT'
SHA256 = {
    'pytorch_model.bin': '41291881e13c6235ed47149cec903bee9493e45d9d7325587a9fa2e266c526c0',
    'spiece.model': 'd60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86',
}
# The decision rule of the reference implementation: supported when the probability exceeds 0.5. Not tuned here.
THRESHOLD = 0.5
# Reference settings for flan-t5-large: documents in chunks of at most 500 words, the score of a document is the
# highest score of its chunks, and an input may hold 2048 tokens.
CHUNK_WORDS = 500
MAX_TOKENS = 2048
PREFIX = 'predict: '
# Vocabulary ids whose first decoder step logits give the label: no support, support.
LABEL_TOKENS = (3, 209)
SENTENCE_END = re.compile(r'(?<=[.!?;:])\s+')

# Start-up probes written for this check, not taken from the corpus or the question sets. Each must fall on its side
# of THRESHOLD, or the translated path keeps the XNLI model.
PROBES = [
    {'name': 'paraphrase', 'expected': True,
     'premise': 'Regular physical activity helps the body use insulin better and can lower blood glucose levels.',
     'hypothesis': 'Physical activity can lower blood glucose levels.'},
    {'name': 'two_sentences', 'expected': True,
     'premise': 'Metformin is usually the first medicine prescribed for type 2 diabetes. It lowers the amount of '
                'glucose the liver makes.',
     'hypothesis': 'Metformin, often the first medicine for type 2 diabetes, lowers the glucose the liver makes.'},
    {'name': 'opposite_direction', 'expected': False,
     'premise': 'Regular physical activity helps the body use insulin better and can lower blood glucose levels.',
     'hypothesis': 'Physical activity raises blood glucose levels.'},
    {'name': 'changed_number', 'expected': False,
     'premise': 'Adults should aim for at least 150 minutes of moderate physical activity each week.',
     'hypothesis': 'Adults should aim for at least 300 minutes of moderate physical activity each week.'},
    {'name': 'dropped_negation', 'expected': False,
     'premise': 'Do not drive when your blood glucose is low.',
     'hypothesis': 'You may drive when your blood glucose is low.'},
    {'name': 'unrelated', 'expected': False,
     'premise': 'The city library opens at 8 a.m. on weekdays and closes at noon on Saturdays.',
     'hypothesis': 'Insulin should be stored in a refrigerator before it is opened.'},
]


def chunks(text, size=CHUNK_WORDS):
    """Sentences of `text` grouped into chunks of at most `size` words; a longer sentence is a chunk of its own."""
    found, current, count = [], [], 0
    for sentence in SENTENCE_END.split(' '.join(text.split())):
        words = len(sentence.split())
        if current and count + words > size:
            found.append(' '.join(current))
            current, count = [], 0
        current.append(sentence)
        count += words
    if current:
        found.append(' '.join(current))
    return found or ['']


def supported(probability):
    return probability > THRESHOLD


def as_probabilities(probability):
    """A support probability in the gate's NLI layout: entailment, neutral, contradiction.

    The checker scores support only, and the translated path never reads a contradiction from it, so the
    contradiction column stays zero.
    """
    return [probability, 1.0 - probability, 0.0]


def probe_results(probabilities):
    return [{'name': p['name'], 'expected': p['expected'], 'probability': float(value),
             'passed': supported(value) == p['expected']} for p, value in zip(PROBES, probabilities)]


def contract_passed(results):
    return len(results) == len(PROBES) and all(r['passed'] for r in results)
