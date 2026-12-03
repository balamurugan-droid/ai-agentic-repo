"""BM25 keyword search, written out (Okapi BM25, k1=1.5, b=0.75). About 40 lines; no library.

Why it's here: embeddings blur exact identifiers ("MS-VLV-0200" looks like any other code to a vector),
while BM25 rewards rare exact tokens. The tokenizer keeps SKU/order-ID shapes whole AND emits their parts,
so "MS-VLV-0200" matches as one rare token, and "vlv" or "0200" still match on their own.
"""
from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9₹]+(?:[-.,][a-z0-9]+)*")
_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have how i if in is it its of on or our the their this to "
    "was we what when where which who whom why will with you your".split()
)


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for token in _TOKEN.findall(text.lower()):
        if token in _STOPWORDS:
            continue
        out.append(token)
        if "-" in token:  # "ms-vlv-0200" -> also "ms", "vlv", "0200"
            out.extend(part for part in token.split("-") if part and part not in _STOPWORDS)
    return out


class BM25:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.term_counts = [Counter(tokenize(doc)) for doc in documents]
        self.lengths = [sum(counts.values()) for counts in self.term_counts]
        self.mean_length = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        document_frequency: Counter[str] = Counter()
        for counts in self.term_counts:
            document_frequency.update(counts.keys())
        total = len(documents)
        # BM25+-style floor keeps idf positive even for terms in most documents
        self.idf = {term: math.log(1 + (total - df + 0.5) / (df + 0.5)) for term, df in document_frequency.items()}

    def scores(self, query: str) -> list[float]:
        probe = tokenize(query)
        tallies = []
        for counts, length in zip(self.term_counts, self.lengths):
            total = 0.0
            for term in probe:
                tf = counts.get(term, 0)
                if tf:
                    norm = 1 - self.b + self.b * length / (self.mean_length or 1)
                    total += self.idf[term] * tf * (self.k1 + 1) / (tf + self.k1 * norm)
            tallies.append(total)
        return tallies

    def top(self, query: str, n: int) -> list[tuple[int, float]]:
        ranked = sorted(enumerate(self.scores(query)), key=lambda pair: pair[1], reverse=True)
        return [(pos, score) for pos, score in ranked[:n] if score > 0]
