"""Challenge 5 retrieval pipeline. Every technique is a switch on a Recipe so the ablation can add them one at a time:

  query  --(rewrite: follow-up + history -> standalone query, LLM)-->
  dense top-N  (+ hybrid: BM25 top-N, merged by reciprocal rank fusion)
  --(rerank: local cross-encoder over 20 candidates)-->  top-k
  --(prefer_latest: when two documents cover the same thing, put the newer effective date first)-->  hits
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, replace
from typing import Callable

from .corpus import Corpus, Hit

RRF_K = 60  # standard reciprocal-rank-fusion constant
CANDIDATE_POOL = 20  # how many candidates rerank / fusion look at
SAME_TOPIC_SIMILARITY = float(os.getenv("DESK_SUPERSEDE_SIM", "0.80"))
RERANK_MODEL = os.getenv("DESK_RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")


@dataclass(frozen=True)
class Recipe:
    chunking: str = "structured"  # "fixed" | "structured"
    hybrid: bool = True
    rerank: bool = True
    rewrite: bool = True
    # Off by default: in the ablation, retrieval-side reordering by effective date left recall@5 unchanged
    # (0.972) and LOWERED MRR (0.901 -> 0.868) by promoting an irrelevant newer section. The answer-side
    # conflict rule (answer.CONFLICT_RULE) handles contradictory documents instead.
    prefer_latest: bool = False
    k: int = 5
    label: str = "kept"


# The ablation ladder: each step adds one technique to the previous one.
ABLATION_LADDER: list[Recipe] = [
    Recipe("fixed", False, False, False, False, label="0 baseline (fixed 500-token chunks, dense only)"),
    Recipe("structured", False, False, False, False, label="1 + structure-aware chunking"),
    Recipe("structured", True, False, False, False, label="2 + hybrid BM25 (RRF)"),
    Recipe("structured", True, True, False, False, label="3 + rerank (cross-encoder 20 -> 5)"),
    Recipe("structured", True, True, True, False, label="4 + query rewriting"),
    Recipe("structured", True, True, True, True, label="5 + prefer latest effective date"),
]


@dataclass
class RetrievalTrace:
    question: str
    query: str  # what was actually searched (differs when rewritten)
    hits: list[Hit]
    notes: list[str] = field(default_factory=list)


def reciprocal_rank_fusion(*rankings: list[Hit]) -> list[Hit]:
    merged: dict[int, Hit] = {}
    totals: dict[int, float] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, 1):
            totals[hit.pos] = totals.get(hit.pos, 0.0) + 1.0 / (RRF_K + rank)
            if hit.pos in merged:
                merged[hit.pos].trail.extend(hit.trail)
            else:
                merged[hit.pos] = Hit(0.0, hit.chunk, hit.pos, list(hit.trail))
    fused = sorted(merged.values(), key=lambda h: totals[h.pos], reverse=True)
    for hit in fused:
        hit.score = totals[hit.pos]
        hit.trail.append(f"rrf {hit.score:.4f}")
    return fused


class CrossEncoderReranker:
    """Local cross-encoder (fastembed ONNX). Scores (query, chunk) pairs jointly, unlike bi-encoder embeddings."""

    def __init__(self, model_name: str = RERANK_MODEL) -> None:
        self.model_name = model_name
        self._engine = None

    def _load(self):
        if self._engine is None:
            from pathlib import Path

            from fastembed.rerank.cross_encoder import TextCrossEncoder

            store = Path(os.getenv("DESK_FASTEMBED_CACHE", Path.home() / ".cache" / "fastembed"))
            self._engine = TextCrossEncoder(model_name=self.model_name, cache_dir=str(store))
        return self._engine

    def rerank(self, query: str, candidates: list[Hit]) -> list[Hit]:
        if not candidates:
            return candidates
        scores = list(self._load().rerank(query, [hit.chunk.text for hit in candidates]))
        rescored = [Hit(float(s), hit.chunk, hit.pos, hit.trail + [f"rerank {float(s):.2f}"])
                    for s, hit in zip(scores, candidates)]
        return sorted(rescored, key=lambda h: h.score, reverse=True)


REWRITE_BRIEF = """You turn the latest message of a support conversation into ONE standalone search query for \
Meridian Supply Co.'s policy documents and product catalog. Resolve pronouns and vague references ("that", \
"it", "for bulk", "the second one") using the conversation. Keep SKUs, order numbers, quantities and product \
names. Output only the query text, no quotes, no explanation."""


def make_llm_rewriter(provider, model: str, timeout: float = 60.0) -> Callable[[str, list[dict]], str]:
    from ..retry import call_with_retry

    def rewrite(question: str, history: list[dict]) -> str:
        recent = history[-6:]  # last 3 exchanges are plenty for resolving a follow-up
        transcript = "\n".join(f"{m['role']}: {m['content'][:600]}" for m in recent)
        reply, _ = call_with_retry(lambda: provider.complete(
            system=REWRITE_BRIEF,
            user=f"Conversation so far:\n{transcript}\n\nLatest message: {question}\n\nStandalone search query:",
            model=model, temperature=None, max_tokens=120, timeout=timeout,
        ))
        rewritten = reply.text.strip().strip('"').splitlines()[0].strip() if reply.text.strip() else ""
        rewrite.tokens = getattr(rewrite, "tokens", (0, 0))
        rewrite.tokens = (rewrite.tokens[0] + reply.input_tokens, rewrite.tokens[1] + reply.output_tokens)
        return rewritten or question

    return rewrite


def prefer_latest_effective(hits: list[Hit], corpus: Corpus, threshold: float = SAME_TOPIC_SIMILARITY) -> tuple[list[Hit], list[str]]:
    """Metadata step: if an older document's chunk ranks above a newer document's chunk about the same thing
    (cosine >= threshold between the two chunks), move the newer one ahead and mark the older as possibly superseded."""
    ordered = list(hits)
    notes: list[str] = []
    changed = True
    rounds = 0
    while changed and rounds < len(ordered):
        changed, rounds = False, rounds + 1
        for upper in range(len(ordered)):
            for lower in range(upper + 1, len(ordered)):
                older, newer = ordered[upper].chunk, ordered[lower].chunk
                if (older.source == newer.source or not older.effective_date or not newer.effective_date
                        or older.effective_date >= newer.effective_date):
                    continue
                closeness = corpus.similarity(ordered[upper].pos, ordered[lower].pos)
                if closeness < threshold:
                    continue
                promoted = ordered.pop(lower)
                ordered.insert(upper, promoted)
                ordered[upper + 1].trail.append(f"possibly superseded by {newer.source} ({newer.effective_date})")
                notes.append(f"{newer.chunk_id} ({newer.effective_date}) moved above {older.chunk_id} "
                             f"({older.effective_date}), similarity {closeness:.2f}")
                changed = True
                break
            if changed:
                break
    return ordered, notes


class Retriever:
    def __init__(self, corpus: Corpus, recipe: Recipe, *, rewriter=None, reranker: CrossEncoderReranker | None = None):
        self.corpus = corpus
        self.recipe = recipe
        self.rewriter = rewriter
        self.reranker = reranker or (CrossEncoderReranker() if recipe.rerank else None)

    def search(self, question: str, history: list[dict] | None = None) -> RetrievalTrace:
        plan = self.recipe
        query = question
        notes: list[str] = []
        if plan.rewrite and history and self.rewriter is not None:
            query = self.rewriter(question, history)
            notes.append(f"rewrote {question!r} -> {query!r}")

        pool = CANDIDATE_POOL if (plan.rerank or plan.hybrid) else plan.k
        candidates = self.corpus.dense(query, pool)
        if plan.hybrid:
            candidates = reciprocal_rank_fusion(candidates, self.corpus.sparse(query, pool))[:pool]
        if plan.rerank and self.reranker is not None:
            candidates = self.reranker.rerank(query, candidates)
        hits = candidates[: plan.k]
        if plan.prefer_latest:
            hits, moved = prefer_latest_effective(hits, self.corpus)
            notes.extend(moved)
        return RetrievalTrace(question, query, hits, notes)


def recipe_from_flags(args) -> Recipe:
    """CLI: the kept steps are on by default (--no-hybrid / --no-rerank / --no-rewrite switch them off);
    the dropped step can be switched back on with --prefer-latest."""
    return replace(
        Recipe(),
        hybrid=not getattr(args, "no_hybrid", False),
        rerank=not getattr(args, "no_rerank", False),
        rewrite=not getattr(args, "no_rewrite", False),
        prefer_latest=getattr(args, "prefer_latest", False),
        k=getattr(args, "top_k", 5) or 5,
        label="cli",
    )


def print_trace(trace: RetrievalTrace) -> None:
    for note in trace.notes:
        print(f"[debug] {note}", file=sys.stderr)
    print("[debug] retrieved chunks:", file=sys.stderr)
    for rank, hit in enumerate(trace.hits, 1):
        preview = " ".join(hit.chunk.text.split("\n\n", 1)[-1].split())[:90]
        print(f"[debug] {rank}. {hit.chunk.chunk_id:<38} {' | '.join(hit.trail)}\n[debug]      {preview}", file=sys.stderr)
