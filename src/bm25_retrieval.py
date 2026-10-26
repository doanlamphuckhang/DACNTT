"""Deterministic, in-memory BM25 over audited passage text; standard library only."""
from collections import Counter, defaultdict
import math
import re
import unicodedata


def tokenize(text):
    text = unicodedata.normalize('NFC', text).casefold()
    return re.findall(r'\d+(?:[.,]\d+)*|[^\W\d_]+', text, flags=re.UNICODE)


class BM25:
    def __init__(self, chunks, k1=1.2, b=0.75):
        if not math.isfinite(k1) or k1 <= 0 or not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError('Invalid BM25 parameters')
        self.k1, self.b = k1, b
        self.ids = [c['chunk_id'] for c in chunks]
        if len(set(self.ids)) != len(self.ids):
            raise ValueError('Duplicate chunk IDs')
        self.postings = defaultdict(list)
        self.lengths = []
        for i, chunk in enumerate(chunks):
            counts = Counter(tokenize(chunk['text']))
            self.lengths.append(sum(counts.values()))
            for term, frequency in counts.items():
                self.postings[term].append((i, frequency))
        self.average_length = sum(self.lengths) / len(self.ids) if self.ids else 0

    def search(self, question, top_k=10):
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError('top_k must be a positive integer')
        scores = defaultdict(float)
        if not self.average_length:
            return []
        # Unique query terms: repetition cannot amplify a query term.
        for term in sorted(set(tokenize(question))):
            postings = self.postings.get(term, ())
            idf = math.log(1 + (len(self.ids) - len(postings) + 0.5) / (len(postings) + 0.5))
            for i, frequency in postings:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.average_length)
                scores[i] += idf * frequency * (self.k1 + 1) / (frequency + norm)
        ranked = sorted(scores, key=lambda i: (-scores[i], self.ids[i]))[:top_k]
        return [{'chunk_id': self.ids[i], 'score': scores[i]} for i in ranked]
