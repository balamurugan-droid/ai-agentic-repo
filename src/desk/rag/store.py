"""Persisting the corpus to index/ for `desk ask` / `desk chat --rag`.

  index/policies.faiss      IndexFlatIP over unit vectors (exact cosine similarity)
  index/chunks.jsonl        one row per vector: chunk_id, source, section, effective_date, text, ...
  index/manifest.json       what was built, from what, with which settings
  index/embed_cache.jsonl   embedding cache (see embeddings.py)

Idempotency: every ingest rebuilds from policies/ (+ catalog.csv) and atomically replaces the files.
Nothing is ever appended to an existing index, so duplicates are impossible by construction; the cache
means unchanged chunks cost no embedding calls.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np

from .chunking import CHUNK_TOKENS, OVERLAP_TOKENS, Chunk, build_chunks
from .corpus import Corpus, Hit  # noqa: F401  (Hit re-exported for older imports)
from .embeddings import make_embedder

INDEX_DIR = Path(os.getenv("DESK_INDEX_DIR", "index"))
VECTORS_FILE = "policies.faiss"
SIDECAR_FILE = "chunks.jsonl"
MANIFEST_FILE = "manifest.json"
CACHE_FILE = "embed_cache.jsonl"


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    staging = target.with_suffix(target.suffix + ".tmp")
    staging.write_bytes(payload)
    staging.replace(target)


def ingest(policies_dir: Path, index_dir: Path = INDEX_DIR, chunk_tokens: int = CHUNK_TOKENS,
           overlap_tokens: int = OVERLAP_TOKENS, chunking: str = "structured",
           catalog_path: Path | None = Path("catalog.csv")) -> int:
    clock_start = time.perf_counter()
    if catalog_path is not None and not catalog_path.exists():
        print(f"warning: {catalog_path} not found; indexing policies only", file=sys.stderr)
        catalog_path = None
    shelf = build_chunks(policies_dir, catalog_path, chunking, chunk_tokens, overlap_tokens)
    if not shelf:
        print(f"error: nothing to index in {policies_dir}", file=sys.stderr)
        return 1
    index_dir.mkdir(parents=True, exist_ok=True)
    embedder = make_embedder(cache_path=index_dir / CACHE_FILE)
    corpus = Corpus.build(shelf, embedder)

    manifest_path = index_dir / MANIFEST_FILE
    previous_count = json.loads(manifest_path.read_text(encoding="utf-8")).get("chunks") if manifest_path.exists() else None
    inputs = sorted(policies_dir.glob("*.md")) + ([catalog_path] if catalog_path else [])
    manifest = {
        "embed_model": embedder.model_id,
        "dimensions": int(corpus.vectors.shape[1]),
        "chunking": chunking,
        "chunk_tokens": chunk_tokens if chunking == "fixed" else None,
        "overlap_tokens": overlap_tokens if chunking == "fixed" else None,
        "includes_catalog": catalog_path is not None,
        "chunks": len(shelf),
        "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in inputs},
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    sidecar = "".join(json.dumps(asdict(piece), ensure_ascii=False) + "\n" for piece in shelf)
    _atomic_write_bytes(index_dir / VECTORS_FILE, faiss.serialize_index(corpus.vault).tobytes())
    _atomic_write_bytes(index_dir / SIDECAR_FILE, sidecar.encode("utf-8"))
    _atomic_write_bytes(manifest_path, (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))

    per_doc: dict[str, int] = {}
    for piece in shelf:
        per_doc[piece.source] = per_doc.get(piece.source, 0) + 1
    for source, count in per_doc.items():
        print(f"  {source:<40} {count} chunk(s)", file=sys.stderr)
    change = "first build" if previous_count is None else f"previous index had {previous_count}"
    price = 0.0 if embedder.model_id.startswith("local:") else float(os.getenv("DESK_EMBED_PRICE_PER_M", "0.02"))
    print(
        f"--- ingested {len(per_doc)} sources -> {len(shelf)} chunks [{chunking}] ({change}) | {embedder.model_id}"
        f" | embed calls {embedder.api_calls}, cache hits {embedder.cache_hits} | {embedder.tokens_billed} tokens"
        f" ~${embedder.tokens_billed / 1e6 * price:.5f} | {time.perf_counter() - clock_start:.1f}s | {index_dir}/ ---",
        file=sys.stderr,
    )
    return 0


def load_corpus(index_dir: Path = INDEX_DIR) -> tuple[Corpus, dict]:
    vectors_path = index_dir / VECTORS_FILE
    if not vectors_path.exists():
        raise FileNotFoundError(f"no index at {vectors_path}; run `desk ingest` first")
    vault = faiss.deserialize_index(np.frombuffer(vectors_path.read_bytes(), dtype="uint8"))
    rows = (index_dir / SIDECAR_FILE).read_text(encoding="utf-8").splitlines()
    chunks = [Chunk(**json.loads(row)) for row in rows if row.strip()]
    manifest = json.loads((index_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    # Queries must be embedded with the same model the index was built with.
    corpus = Corpus(chunks, vault.reconstruct_n(0, vault.ntotal), make_embedder(model_id=manifest["embed_model"]))
    return corpus, manifest


class PolicyIndex:
    """Dense-only search over the saved index (kept for scripts/ch04_retrieval_probe.py)."""

    def __init__(self, index_dir: Path = INDEX_DIR) -> None:
        self.corpus, self.manifest = load_corpus(index_dir)

    def search(self, question: str, k: int = 4) -> list[Hit]:
        return self.corpus.dense(question, k)
