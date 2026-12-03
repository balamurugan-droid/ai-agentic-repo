"""FAISS vector store for policy chunks.

FAISS stores only vectors, so chunk text + metadata live in a sidecar file whose row N matches vector N:
  index/policies.faiss      IndexFlatIP over unit vectors (exact cosine similarity)
  index/chunks.jsonl        one row per vector: chunk_id, source, ordinal, title, effective_date, text
  index/manifest.json       what was built, from what, with which settings
  index/embed_cache.jsonl   embedding cache (see embeddings.py)

Idempotency: every ingest rebuilds the index from policies/ and atomically replaces the old files.
Same inputs -> same chunks -> same index, and the cache means no repeat embedding calls. Nothing is ever
appended to an existing index, so duplicates are impossible by construction.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import faiss
import numpy as np

from .chunking import CHUNK_TOKENS, OVERLAP_TOKENS, Chunk, chunk_folder
from .embeddings import make_embedder

INDEX_DIR = Path(os.getenv("DESK_INDEX_DIR", "index"))
VECTORS_FILE = "policies.faiss"
SIDECAR_FILE = "chunks.jsonl"
MANIFEST_FILE = "manifest.json"
CACHE_FILE = "embed_cache.jsonl"


@dataclass
class Hit:
    score: float
    chunk: Chunk


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    staging = target.with_suffix(target.suffix + ".tmp")
    staging.write_bytes(payload)
    staging.replace(target)


def ingest(policies_dir: Path, index_dir: Path = INDEX_DIR, chunk_tokens: int = CHUNK_TOKENS,
           overlap_tokens: int = OVERLAP_TOKENS) -> int:
    clock_start = time.perf_counter()
    shelf = chunk_folder(policies_dir, chunk_tokens, overlap_tokens)
    if not shelf:
        print(f"error: no .md files in {policies_dir}", file=sys.stderr)
        return 1
    index_dir.mkdir(parents=True, exist_ok=True)
    embedder = make_embedder(cache_path=index_dir / CACHE_FILE)
    matrix = embedder.embed([piece.text for piece in shelf], kind="document")

    vault = faiss.IndexFlatIP(matrix.shape[1])
    vault.add(matrix)

    previous_count = None
    manifest_path = index_dir / MANIFEST_FILE
    if manifest_path.exists():
        previous_count = json.loads(manifest_path.read_text(encoding="utf-8")).get("chunks")

    sidecar = "".join(json.dumps(asdict(piece), ensure_ascii=False) + "\n" for piece in shelf)
    source_digest = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(policies_dir.glob("*.md"))
    }
    manifest = {
        "embed_model": embedder.model_id,
        "dimensions": int(matrix.shape[1]),
        "chunk_tokens": chunk_tokens,
        "overlap_tokens": overlap_tokens,
        "documents": len(source_digest),
        "chunks": vault.ntotal,
        "sources": source_digest,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    _atomic_write_bytes(index_dir / VECTORS_FILE, faiss.serialize_index(vault).tobytes())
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
        f"--- ingested {len(per_doc)} docs -> {vault.ntotal} chunks ({change}) | {embedder.model_id}"
        f" | embed calls {embedder.api_calls},"
        f" cache hits {embedder.cache_hits} | {embedder.tokens_billed} tokens ~${embedder.tokens_billed / 1e6 * price:.5f}"
        f" | {time.perf_counter() - clock_start:.1f}s | {index_dir}/ ---",
        file=sys.stderr,
    )
    return 0


class PolicyIndex:
    def __init__(self, index_dir: Path = INDEX_DIR) -> None:
        vectors_path = index_dir / VECTORS_FILE
        if not vectors_path.exists():
            raise FileNotFoundError(f"no index at {vectors_path}; run `desk ingest` first")
        self.vault = faiss.deserialize_index(np.frombuffer(vectors_path.read_bytes(), dtype="uint8"))
        rows = (index_dir / SIDECAR_FILE).read_text(encoding="utf-8").splitlines()
        self.chunks = [Chunk(**json.loads(row)) for row in rows if row.strip()]
        if len(self.chunks) != self.vault.ntotal:
            raise RuntimeError(f"index has {self.vault.ntotal} vectors but {len(self.chunks)} chunk rows; re-run ingest")
        self.manifest = json.loads((index_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
        # Queries must be embedded with the same model the index was built with.
        self.embedder = make_embedder(model_id=self.manifest["embed_model"])

    def search(self, question: str, k: int = 4) -> list[Hit]:
        probe = self.embedder.embed([question], kind="query")
        scores, positions = self.vault.search(probe, min(k, self.vault.ntotal))
        return [Hit(float(score), self.chunks[pos]) for score, pos in zip(scores[0], positions[0]) if pos >= 0]
