"""Grounded answering: put the top-k chunks in the prompt, answer only from them, cite every claim."""
from __future__ import annotations

import re
import sys

from .store import Hit

NOT_FOUND = "not in the documents"

GROUNDED_BRIEF = f"""You are Desk, the customer-operations assistant for Meridian Supply Co., a B2B distributor of \
industrial supplies. You answer staff questions using ONLY the policy excerpts provided in <context>.

Rules:
- Use only facts stated in the excerpts. No outside knowledge, no general industry practice, no guesses.
- After every sentence that states a fact, cite the excerpt it came from using its exact id in square brackets, \
e.g. [returns.md#2]. Cite several if needed: [warranty.md#1][returns.md#2].
- If the excerpts do not contain the answer, reply with exactly: {NOT_FOUND}
- If the excerpts contain only part of the answer, give that part with citations, then say what is \
{NOT_FOUND}.
- Be concise and professional."""

_CITATION = re.compile(r"\[([A-Za-z0-9_.-]+\.md#\d+)\]")


def render_context(hits: list[Hit]) -> str:
    return "\n\n".join(f'<excerpt id="{hit.chunk.chunk_id}">\n{hit.chunk.text}\n</excerpt>' for hit in hits)


def grounded_prompt(question: str, hits: list[Hit]) -> str:
    return f"<context>\n{render_context(hits)}\n</context>\n\nQuestion: {question}"


def citations_in(answer: str) -> list[str]:
    seen: list[str] = []
    for label in _CITATION.findall(answer):
        if label not in seen:
            seen.append(label)
    return seen


def audit_citations(answer: str, hits: list[Hit]) -> tuple[list[str], list[str]]:
    """Return (cited ids that were in the context, cited ids that were NOT, i.e. fabricated citations)."""
    offered = {hit.chunk.chunk_id for hit in hits}
    cited = citations_in(answer)
    return [c for c in cited if c in offered], [c for c in cited if c not in offered]


def print_debug(hits: list[Hit]) -> None:
    print("[debug] retrieved chunks (cosine similarity):", file=sys.stderr)
    for rank, hit in enumerate(hits, 1):
        preview = " ".join(hit.chunk.text.split())[:110]
        print(f"[debug] {rank}. {hit.score:.3f}  {hit.chunk.chunk_id:<38} {preview}", file=sys.stderr)
