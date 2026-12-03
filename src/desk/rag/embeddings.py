"""Embedding backends for RAG.

DESK_EMBED_MODEL selects the backend:
  local:BAAI/bge-small-en-v1.5    (default) runs on CPU via fastembed/ONNX. No API calls, no cost.
                                  Used because the hackathon IAM user is denied bedrock:InvokeModel on every
                                  Bedrock embeddings model (see scripts/ch04_embed_probe.py).
  amazon.titan-embed-text-v2:0    Bedrock Titan V2 (1024 dims), if access is granted later
  cohere.embed-english-v3 / ...   Bedrock Cohere (v3 or v4, incl. us./global. profiles)

All vectors are L2-normalised float32, so FAISS inner product == cosine similarity.
A content-addressed cache (sha256 of model id + kind + text) means re-ingesting unchanged text costs nothing,
which is also how `desk ingest` proves it is idempotent (second run: 0 embed calls).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

DEFAULT_EMBED_MODEL = "local:BAAI/bge-small-en-v1.5"
TITAN_DIMS = 1024


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype("float32")


def extract_vector(parsed: dict) -> list[float]:
    """Titan: {"embedding": [...]}. Cohere with embedding_types: {"embeddings": {"float": [[...]]}}. Cohere plain: {"embeddings": [[...]]}."""
    if "embedding" in parsed:
        return parsed["embedding"]
    bundle = parsed["embeddings"]
    return bundle["float"][0] if isinstance(bundle, dict) else bundle[0]


class CachingEmbedder:
    """Shared caching and bookkeeping. Subclasses implement `_invoke(text, kind)` for one text."""

    def __init__(self, model_id: str, cache_path: Path | None = None) -> None:
        self.model_id = model_id
        self.cache_path = cache_path
        self._memo: dict[str, list[float]] = {}
        self.api_calls = 0  # backend invocations (API calls for Bedrock, local model runs for fastembed)
        self.cache_hits = 0
        self.tokens_billed = 0
        if cache_path and cache_path.exists():
            for row in cache_path.read_text(encoding="utf-8").splitlines():
                if row.strip():
                    entry = json.loads(row)
                    self._memo[entry["key"]] = entry["vector"]

    def _fingerprint(self, text: str, kind: str) -> str:
        return hashlib.sha256(f"{self.model_id}\n{kind}\n{text}".encode("utf-8")).hexdigest()

    def _invoke(self, text: str, kind: str) -> list[float]:
        raise NotImplementedError

    def embed(self, texts: list[str], kind: str = "document") -> np.ndarray:
        """kind: 'document' for chunks, 'query' for questions (some models embed the two differently)."""
        rows = []
        fresh: list[tuple[str, list[float]]] = []
        for text in texts:
            key = self._fingerprint(text, kind)
            if key in self._memo:
                self.cache_hits += 1
                rows.append(self._memo[key])
                continue
            vector = [float(v) for v in self._invoke(text, kind)]
            self.api_calls += 1
            self._memo[key] = vector
            fresh.append((key, vector))
            rows.append(vector)
        if fresh and self.cache_path and kind == "document":
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as cache_sink:
                for key, vector in fresh:
                    cache_sink.write(json.dumps({"key": key, "vector": vector}) + "\n")
        return _unit_rows(np.array(rows, dtype="float32"))


class LocalEmbedder(CachingEmbedder):
    """fastembed (ONNX on CPU). The model downloads once into ~/.cache/fastembed."""

    def __init__(self, model_id: str, cache_path: Path | None = None) -> None:
        super().__init__(model_id, cache_path)
        self._model_name = model_id.split(":", 1)[1]
        self._engine = None  # loaded lazily: a fully cached re-ingest never needs the model at all

    def _load(self):
        if self._engine is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as e:
                from ..providers import FatalError

                raise FatalError("local embeddings need fastembed: pip install fastembed") from e
            store = Path(os.getenv("DESK_FASTEMBED_CACHE", Path.home() / ".cache" / "fastembed"))
            self._engine = TextEmbedding(model_name=self._model_name, cache_dir=str(store))
        return self._engine

    def _invoke(self, text: str, kind: str) -> list[float]:
        engine = self._load()
        # bge models expect an instruction prefix on queries; fastembed's query_embed adds it.
        produced = engine.query_embed([text]) if kind == "query" else engine.embed([text])
        return list(next(iter(produced)))


class BedrockEmbedder(CachingEmbedder):
    def __init__(self, model_id: str, cache_path: Path | None = None) -> None:
        super().__init__(model_id, cache_path)
        import boto3
        from botocore.config import Config

        self._client = boto3.client(
            "bedrock-runtime", region_name=os.getenv("AWS_DEFAULT_REGION", "us-east-1"),
            config=Config(read_timeout=60, connect_timeout=10, retries={"max_attempts": 1, "mode": "standard"}),
        )

    def _invoke(self, text: str, kind: str) -> list[float]:
        from ..providers.bedrock import _BOTO_ERRORS, _map_error
        from ..retry import call_with_retry

        if "cohere." in self.model_id:  # cohere.embed-*-v3, cohere.embed-v4:0 and us./global. profiles of them
            body = {"texts": [text], "input_type": "search_query" if kind == "query" else "search_document",
                    "embedding_types": ["float"], "truncate": "END"}
        else:
            body = {"inputText": text, "dimensions": TITAN_DIMS, "normalize": True}

        def call():
            try:
                resp = self._client.invoke_model(modelId=self.model_id, body=json.dumps(body))
            except _BOTO_ERRORS as e:
                raise _map_error(e) from e
            return json.loads(resp["body"].read())

        parsed, _ = call_with_retry(call)
        self.tokens_billed += int(parsed.get("inputTextTokenCount") or 0)
        return extract_vector(parsed)


def make_embedder(model_id: str | None = None, cache_path: Path | None = None) -> CachingEmbedder:
    chosen = model_id or os.getenv("DESK_EMBED_MODEL", DEFAULT_EMBED_MODEL)
    if chosen.startswith("local:"):
        return LocalEmbedder(chosen, cache_path)
    return BedrockEmbedder(chosen, cache_path)
