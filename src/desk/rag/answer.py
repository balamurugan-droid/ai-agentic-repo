"""Grounded answering: put the retrieved chunks in the prompt, answer only from them, cite every claim."""
from __future__ import annotations

import re
import sys

from .corpus import Hit

NOT_FOUND = "not in the documents"

GROUNDED_BRIEF = f"""You are Desk, the customer-operations assistant for Meridian Supply Co., a B2B distributor of \
industrial supplies. You answer staff questions using ONLY the excerpts provided in <context> (policy documents \
and product catalog entries).

Rules:
- Use only facts stated in the excerpts. No outside knowledge, no general industry practice, no guesses.
- After every sentence that states a fact, cite the excerpt it came from using its exact id in square brackets, \
e.g. [returns.md#2] or [catalog.csv#MS-VLV-0200]. Cite several if needed.
- If the excerpts do not contain the answer, reply with exactly: {NOT_FOUND}
- If the excerpts contain only part of the answer, give that part with citations, then say what is \
{NOT_FOUND}.
- Be concise and professional."""

# Challenge 5 house rule for contradictory documents. Worded as OUR rule, not as a fact in the documents:
# the first version ("state that it supersedes the older one") made the model assert supersession as if a
# document said so, and the faithfulness judge rightly flagged that as an unsupported claim.
CONFLICT_RULE = """- Only if two excerpts from DIFFERENT documents actually give conflicting answers to the question: \
answer from the document with the later effective date, and say that you did so, e.g. "The two documents conflict; \
following the later one (X, effective YYYY-MM-DD) rather than Y (effective YYYY-MM-DD)." Do not claim that a \
document replaces or supersedes another; the documents do not say that. Do not refuse to choose. \
If the documents agree, or only one document is relevant, don't mention effective dates at all."""

_CITATION = re.compile(r"\[([A-Za-z0-9_.-]+\.(?:md|csv)#[A-Za-z0-9-]+)\]")


def answer_brief(conflict_rule: bool = True) -> str:
    """The answer-side conflict rule is independent of retrieval reordering (Recipe.prefer_latest), which the
    ablation showed doesn't help; the rule is what makes contradictory-policy answers come from the newer doc."""
    return GROUNDED_BRIEF + ("\n" + CONFLICT_RULE if conflict_rule else "")


def render_context(hits: list[Hit]) -> str:
    rendered = []
    for hit in hits:
        piece = hit.chunk
        dated = f' effective="{piece.effective_date}"' if piece.effective_date else ""
        rendered.append(f'<excerpt id="{piece.chunk_id}" document="{piece.title}"{dated}>\n{piece.text}\n</excerpt>')
    return "\n\n".join(rendered)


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
