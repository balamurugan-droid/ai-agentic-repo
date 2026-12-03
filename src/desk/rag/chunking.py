"""Chunking strategies.

fixed       (Challenge 4 baseline) ~500 tokens with ~50 overlap, cut wherever the word budget runs out,
            even mid-table or mid-section. Applied to policies AND to the raw catalog.csv text.
structured  (Challenge 5) split policies on `##` headings, keep tables and numbered clauses whole, and prepend
            a context header (document title, file, section, effective date) to every chunk. The catalog
            becomes one chunk per product row, so an exact SKU has a chunk of its own.

Tokens are approximated by words (~0.75 words per token). We slice the ORIGINAL text, so line breaks and
markdown tables survive inside a chunk.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

WORDS_PER_TOKEN = 0.75
CHUNK_TOKENS = 500
OVERLAP_TOKENS = 50
SECTION_TOKENS = 400  # structured: pack whole blocks of one section up to this size

_WORD = re.compile(r"\S+")
_TITLE = re.compile(r"^#\s+(.+)$", re.MULTILINE)
_EFFECTIVE = re.compile(r"\*\*Effective date:\*\*\s*(\d{4}-\d{2}-\d{2})")


@dataclass
class Chunk:
    chunk_id: str  # citation label, e.g. "returns.md#2" or "catalog.csv#MS-VLV-0200"
    source: str  # file name
    ordinal: int  # 1-based position within the file
    text: str  # exactly what is embedded, searched and shown to the model
    title: str
    effective_date: str | None
    approx_tokens: int
    section: str = ""
    kind: str = "policy"  # "policy" | "catalog"


def _approx_tokens(text: str) -> int:
    return round(len(_WORD.findall(text)) / WORDS_PER_TOKEN)


# --------------------------------------------------------------------------------------------- fixed (baseline)
def chunk_text_fixed(source: str, body: str, *, title: str, effective_date: str | None, kind: str,
                     chunk_tokens: int = CHUNK_TOKENS, overlap_tokens: int = OVERLAP_TOKENS) -> list[Chunk]:
    span_words = max(1, round(chunk_tokens * WORDS_PER_TOKEN))
    stride = max(1, span_words - round(overlap_tokens * WORDS_PER_TOKEN))
    word_spans = [m.span() for m in _WORD.finditer(body)]
    pieces: list[Chunk] = []
    cursor = 0
    while cursor < len(word_spans):
        window = word_spans[cursor : cursor + span_words]
        ordinal = len(pieces) + 1
        pieces.append(Chunk(f"{source}#{ordinal}", source, ordinal, body[window[0][0] : window[-1][1]], title,
                            effective_date, round(len(window) / WORDS_PER_TOKEN), "", kind))
        if cursor + span_words >= len(word_spans):
            break
        cursor += stride
    return pieces


def chunk_document(doc_path: Path, chunk_tokens: int = CHUNK_TOKENS, overlap_tokens: int = OVERLAP_TOKENS) -> list[Chunk]:
    body = doc_path.read_text(encoding="utf-8")
    title_hit, date_hit = _TITLE.search(body), _EFFECTIVE.search(body)
    return chunk_text_fixed(doc_path.name, body, title=title_hit.group(1).strip() if title_hit else doc_path.stem,
                            effective_date=date_hit.group(1) if date_hit else None, kind="policy",
                            chunk_tokens=chunk_tokens, overlap_tokens=overlap_tokens)


def chunk_folder(folder: Path, chunk_tokens: int = CHUNK_TOKENS, overlap_tokens: int = OVERLAP_TOKENS) -> list[Chunk]:
    shelf: list[Chunk] = []
    for doc_path in sorted(folder.glob("*.md")):
        shelf.extend(chunk_document(doc_path, chunk_tokens, overlap_tokens))
    return shelf


def chunk_catalog_fixed(catalog_path: Path, chunk_tokens: int = CHUNK_TOKENS,
                        overlap_tokens: int = OVERLAP_TOKENS) -> list[Chunk]:
    """Naive: treat the CSV as plain text. Only the first chunk carries the header row."""
    return chunk_text_fixed(catalog_path.name, catalog_path.read_text(encoding="utf-8"), title="Product catalog",
                            effective_date=None, kind="catalog", chunk_tokens=chunk_tokens,
                            overlap_tokens=overlap_tokens)


# --------------------------------------------------------------------------------------------- structured
def _blocks(section_lines: list[str]) -> list[str]:
    """Split a section into atomic blocks: a whole markdown table, or a paragraph/clause between blank lines."""
    blocks: list[str] = []
    gathered: list[str] = []
    in_table = False
    for line in section_lines:
        is_table_row = line.lstrip().startswith("|")
        if gathered and (not line.strip() or is_table_row != in_table):
            blocks.append("\n".join(gathered).strip())
            gathered = []
        if line.strip():
            gathered.append(line)
            in_table = is_table_row
    if gathered:
        blocks.append("\n".join(gathered).strip())
    return [b for b in blocks if b]


def chunk_document_structured(doc_path: Path, section_tokens: int = SECTION_TOKENS) -> list[Chunk]:
    body = doc_path.read_text(encoding="utf-8")
    title_hit, date_hit = _TITLE.search(body), _EFFECTIVE.search(body)
    title = title_hit.group(1).strip() if title_hit else doc_path.stem
    effective = date_hit.group(1) if date_hit else None

    sections: list[tuple[str, list[str]]] = []
    for line in body.splitlines():
        if line.startswith("## "):
            sections.append((line[3:].strip(), []))
        elif sections:
            sections[-1][1].append(line)
        # lines before the first "##" (title, document ID, effective date, owner) go into every header instead

    pieces: list[Chunk] = []

    def emit(heading: str, packed: list[str]) -> None:
        header = f"Document: {title} ({doc_path.name}) | Section: {heading} | Effective date: {effective or 'unknown'}"
        text = f"{header}\n\n## {heading}\n" + "\n\n".join(packed)
        ordinal = len(pieces) + 1
        pieces.append(Chunk(f"{doc_path.name}#{ordinal}", doc_path.name, ordinal, text, title, effective,
                            _approx_tokens(text), heading, "policy"))

    for heading, lines in sections:
        packed: list[str] = []
        budget = 0
        for block in _blocks(lines):
            cost = _approx_tokens(block)
            if packed and budget + cost > section_tokens:  # never split a block; start a new chunk instead
                emit(heading, packed)
                packed, budget = [], 0
            packed.append(block)
            budget += cost
        if packed:
            emit(heading, packed)
    return pieces


def chunk_folder_structured(folder: Path, section_tokens: int = SECTION_TOKENS) -> list[Chunk]:
    shelf: list[Chunk] = []
    for doc_path in sorted(folder.glob("*.md")):
        shelf.extend(chunk_document_structured(doc_path, section_tokens))
    return shelf


def chunk_catalog_structured(catalog_path: Path) -> list[Chunk]:
    """One chunk per product, written as a sentence so both BM25 and embeddings see SKU, name and attributes."""
    pieces: list[Chunk] = []
    with catalog_path.open(encoding="utf-8") as catalog_file:
        for ordinal, row in enumerate(csv.DictReader(catalog_file), 1):
            text = (
                f"Document: Product catalog ({catalog_path.name}) | Item: {row['sku']}\n\n"
                f"Catalog item {row['sku']}: {row['name']}. Category: {row['category']}. "
                f"List price: ₹{row['unit_price_inr']} per {row['uom']}. Stock: {row['stock']} units. "
                f"Hazardous: {row['hazmat']}. Specs: {row['specs']}."
            )
            pieces.append(Chunk(f"{catalog_path.name}#{row['sku']}", catalog_path.name, ordinal, text,
                                "Product catalog", None, _approx_tokens(text), row["sku"], "catalog"))
    return pieces


def build_chunks(policies_dir: Path, catalog_path: Path | None, chunking: str,
                 chunk_tokens: int = CHUNK_TOKENS, overlap_tokens: int = OVERLAP_TOKENS) -> list[Chunk]:
    if chunking == "fixed":
        shelf = chunk_folder(policies_dir, chunk_tokens, overlap_tokens)
        if catalog_path:
            shelf += chunk_catalog_fixed(catalog_path, chunk_tokens, overlap_tokens)
    elif chunking == "structured":
        shelf = chunk_folder_structured(policies_dir)
        if catalog_path:
            shelf += chunk_catalog_structured(catalog_path)
    else:
        raise ValueError(f"unknown chunking {chunking!r}; use 'fixed' or 'structured'")
    return shelf
