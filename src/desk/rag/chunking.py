"""Fixed-size chunking: ~500 tokens per chunk with ~50 tokens of overlap (the naive baseline).

Deliberately structure-blind: it cuts wherever the word budget runs out, even mid-table or mid-section.
That is one of the failures Challenge 5 measures and fixes.

Tokens are approximated by words (~0.75 words per token), so 500 tokens ~= 375 words. We slice the
ORIGINAL text between word boundaries, so line breaks and markdown tables survive inside a chunk.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

WORDS_PER_TOKEN = 0.75
CHUNK_TOKENS = 500
OVERLAP_TOKENS = 50

_WORD = re.compile(r"\S+")
_TITLE = re.compile(r"^#\s+(.+)$", re.MULTILINE)
_EFFECTIVE = re.compile(r"\*\*Effective date:\*\*\s*(\d{4}-\d{2}-\d{2})")


@dataclass
class Chunk:
    chunk_id: str  # citation label, e.g. "returns.md#2"
    source: str  # file name
    ordinal: int  # 1-based position within the file
    text: str
    title: str
    effective_date: str | None
    approx_tokens: int


def chunk_document(doc_path: Path, chunk_tokens: int = CHUNK_TOKENS, overlap_tokens: int = OVERLAP_TOKENS) -> list[Chunk]:
    body = doc_path.read_text(encoding="utf-8")
    title_hit = _TITLE.search(body)
    date_hit = _EFFECTIVE.search(body)
    span_words = max(1, round(chunk_tokens * WORDS_PER_TOKEN))
    stride = max(1, span_words - round(overlap_tokens * WORDS_PER_TOKEN))
    word_spans = [m.span() for m in _WORD.finditer(body)]

    pieces: list[Chunk] = []
    cursor = 0
    while cursor < len(word_spans):
        window = word_spans[cursor : cursor + span_words]
        excerpt = body[window[0][0] : window[-1][1]]
        ordinal = len(pieces) + 1
        pieces.append(Chunk(
            chunk_id=f"{doc_path.name}#{ordinal}",
            source=doc_path.name,
            ordinal=ordinal,
            text=excerpt,
            title=title_hit.group(1).strip() if title_hit else doc_path.stem,
            effective_date=date_hit.group(1) if date_hit else None,
            approx_tokens=round(len(window) / WORDS_PER_TOKEN),
        ))
        if cursor + span_words >= len(word_spans):
            break
        cursor += stride
    return pieces


def chunk_folder(folder: Path, chunk_tokens: int = CHUNK_TOKENS, overlap_tokens: int = OVERLAP_TOKENS) -> list[Chunk]:
    shelf: list[Chunk] = []
    for doc_path in sorted(folder.glob("*.md")):
        shelf.extend(chunk_document(doc_path, chunk_tokens, overlap_tokens))
    return shelf
