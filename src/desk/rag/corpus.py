"""A searchable corpus: chunks + their vectors (FAISS) + a BM25 keyword index over the same chunks.

Row N of `chunks`, row N of the FAISS index and document N of BM25 always describe the same chunk.
Built in memory (the evaluator builds one per chunking strategy) or loaded from / saved to index/.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import faiss
import numpy as np

from .bm25 import BM25
from .chunking import Chunk
from .embeddings import CachingEmbedder


@dataclass
class Hit:
    score: float
    chunk: Chunk
    pos: int = -1  # row in the corpus (lets later stages look up the chunk's vector)
    trail: list[str] = field(default_factory=list)  # how this hit got here, for --debug


class Corpus:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder: CachingEmbedder) -> None:
        if len(chunks) != vectors.shape[0]:
            raise RuntimeError(f"{len(chunks)} chunks but {vectors.shape[0]} vectors")
        self.chunks = chunks
        self.vectors = vectors
        self.embedder = embedder
        self.vault = faiss.IndexFlatIP(vectors.shape[1])
        self.vault.add(vectors)
        self.keyword_index = BM25([chunk.text for chunk in chunks])

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: CachingEmbedder) -> "Corpus":
        return cls(chunks, embedder.embed([chunk.text for chunk in chunks], kind="document"), embedder)

    def dense(self, query: str, n: int) -> list[Hit]:
        probe = self.embedder.embed([query], kind="query")
        scores, positions = self.vault.search(probe, min(n, self.vault.ntotal))
        return [Hit(float(s), self.chunks[p], int(p), [f"dense {s:.3f}"])
                for s, p in zip(scores[0], positions[0]) if p >= 0]

    def sparse(self, query: str, n: int) -> list[Hit]:
        return [Hit(score, self.chunks[pos], pos, [f"bm25 {score:.2f}"]) for pos, score in self.keyword_index.top(query, n)]

    def similarity(self, pos_a: int, pos_b: int) -> float:
        return float(np.dot(self.vectors[pos_a], self.vectors[pos_b]))
