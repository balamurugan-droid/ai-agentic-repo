"""Challenge 5 measurement: golden set -> recall@5 / MRR per recipe, the ablation table, and LLM-judged faithfulness.

Golden labels are (source file, short quote) pairs, NOT chunk ids, so they stay valid when the chunking changes.
A retrieved chunk is relevant to an expected passage if it comes from that file and contains the quote
(after normalising case, whitespace and markdown emphasis). Each question lists one or more expected
passages ("groups"); a group may accept alternatives (e.g. the same rule in two documents).
  recall@k = fraction of a question's groups satisfied by the top-k chunks (averaged over answerable questions)
  MRR      = mean of 1 / rank of the first relevant chunk (0 if none in the top-k)
Unanswerable questions are excluded from recall/MRR and scored on the answer instead ("not in the documents").
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable

from .answer import NOT_FOUND, answer_brief, audit_citations, citations_in, grounded_prompt
from .chunking import build_chunks
from .corpus import Corpus, Hit
from .embeddings import make_embedder
from .retrieval import ABLATION_LADDER, CrossEncoderReranker, Recipe, Retriever, make_llm_rewriter

GOLDEN_PATH = Path("eval/rag_golden.jsonl")
OUT_DIR = Path("eval/out")


def normalise(text: str) -> str:
    text = text.replace("**", "").replace("`", "").replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\s+", " ", text.lower()).strip()


def load_golden(path: Path = GOLDEN_PATH) -> list[dict]:
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines() if row.strip()]


def satisfies(hit: Hit, group: list[dict]) -> bool:
    flat = normalise(hit.chunk.text)
    return any(hit.chunk.source == alt["source"] and normalise(alt["quote"]) in flat for alt in group)


# --------------------------------------------------------------------------------------------- golden check
def check_golden(policies_dir: Path, catalog_path: Path, golden: list[dict]) -> int:
    """Every quote must exist in its source file, and (structured) fit inside a single chunk."""
    problems = []
    structured = build_chunks(policies_dir, catalog_path, "structured")
    for item in golden:
        for group in item["expect"]:
            for alt in group:
                source_path = (catalog_path if alt["source"] == catalog_path.name else policies_dir / alt["source"])
                if not source_path.exists():
                    problems.append(f"{item['id']}: missing file {alt['source']}")
                    continue
                if normalise(alt["quote"]) not in normalise(source_path.read_text(encoding="utf-8")):
                    problems.append(f"{item['id']}: quote not found in {alt['source']}: {alt['quote']!r}")
                elif not any(c.source == alt["source"] and normalise(alt["quote"]) in normalise(c.text) for c in structured):
                    problems.append(f"{item['id']}: quote spans a structured chunk boundary: {alt['quote']!r}")
    answerable = sum(1 for g in golden if g["expect"])
    by_category: dict[str, int] = {}
    for g in golden:
        by_category[g["category"]] = by_category.get(g["category"], 0) + 1
    print(f"golden set: {len(golden)} questions ({answerable} answerable) | " +
          ", ".join(f"{k} {v}" for k, v in sorted(by_category.items())))
    for problem in problems:
        print("PROBLEM:", problem)
    print("golden set OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


# --------------------------------------------------------------------------------------------- retrieval metrics
def score_retrieval(retriever: Retriever, golden: list[dict]) -> dict:
    per_question = []
    for item in golden:
        if not item["expect"]:
            continue
        trace = retriever.search(item["question"], item.get("history"))
        groups = item["expect"]
        satisfied = sum(1 for group in groups if any(satisfies(hit, group) for hit in trace.hits))
        first_rank = next((rank for rank, hit in enumerate(trace.hits, 1) if any(satisfies(hit, g) for g in groups)), None)
        per_question.append({
            "id": item["id"], "category": item["category"], "recall": satisfied / len(groups),
            "rr": 1.0 / first_rank if first_rank else 0.0, "rank": first_rank, "query": trace.query,
            "retrieved": [hit.chunk.chunk_id for hit in trace.hits],
        })
    categories: dict[str, list[float]] = {}
    for row in per_question:
        categories.setdefault(row["category"], []).append(row["recall"])
    return {
        "recall": sum(r["recall"] for r in per_question) / len(per_question),
        "mrr": sum(r["rr"] for r in per_question) / len(per_question),
        "by_category": {cat: sum(vals) / len(vals) for cat, vals in categories.items()},
        "questions": per_question,
    }


def _corpora(policies_dir: Path, catalog_path: Path, cache_path: Path, chunkings: set[str]) -> dict[str, Corpus]:
    embedder = make_embedder(cache_path=cache_path)
    built = {}
    for chunking in sorted(chunkings):
        built[chunking] = Corpus.build(build_chunks(policies_dir, catalog_path, chunking), embedder)
        print(f"  corpus [{chunking}]: {len(built[chunking].chunks)} chunks", file=sys.stderr)
    return built


def run_ablation(provider, model: str, policies_dir: Path, catalog_path: Path, cache_path: Path,
                 golden: list[dict], price_of: Callable[[int, int], float], verbose: bool) -> int:
    clock_start = time.perf_counter()
    corpora = _corpora(policies_dir, catalog_path, cache_path, {r.chunking for r in ABLATION_LADDER})
    reranker = CrossEncoderReranker()
    rewriter = make_llm_rewriter(provider, model)
    categories = ["general", "table", "sku", "catalog", "followup", "contradiction", "multi"]
    rows = []
    previous = None
    for recipe in ABLATION_LADDER:
        retriever = Retriever(corpora[recipe.chunking], recipe, rewriter=rewriter, reranker=reranker)
        outcome = score_retrieval(retriever, golden)
        rows.append((recipe, outcome))
        delta = "" if previous is None else f" ({outcome['recall'] - previous:+.3f})"
        print(f"  {recipe.label:<52} recall@5 {outcome['recall']:.3f}{delta}  MRR {outcome['mrr']:.3f}", file=sys.stderr)
        previous = outcome["recall"]

    head = "| step | recall@5 | MRR | " + " | ".join(categories) + " |"
    rule = "|---|---|---|" + "---|" * len(categories)
    lines = [head, rule]
    for recipe, outcome in rows:
        cells = [f"{outcome['by_category'].get(c, float('nan')):.2f}" for c in categories]
        lines.append(f"| {recipe.label} | {outcome['recall']:.3f} | {outcome['mrr']:.3f} | " + " | ".join(cells) + " |")
    rewrite_in, rewrite_out = getattr(rewriter, "tokens", (0, 0))
    footer = (f"\n{sum(1 for g in golden if g['expect'])} answerable questions, k=5. Category columns are recall@5. "
              f"Query-rewrite LLM cost: in={rewrite_in} out={rewrite_out} ~${price_of(rewrite_in, rewrite_out):.4f}. "
              f"Run time {time.perf_counter() - clock_start:.0f}s.")
    table = "\n".join(lines) + "\n" + footer
    print("\n" + table)

    final_recipe, final_outcome = rows[-1]
    misses = [q for q in final_outcome["questions"] if q["recall"] < 1]
    detail = ["", f"Misses in the final step ({final_recipe.label}):"] + [
        f"- {q['id']} [{q['category']}] recall {q['recall']:.2f}, query {q['query']!r}, retrieved {q['retrieved']}"
        for q in misses] if misses else ["", "No misses in the final step."]
    if verbose:
        for recipe, outcome in rows:
            print(f"\n## {recipe.label}")
            for q in outcome["questions"]:
                mark = "ok  " if q["recall"] == 1 else "MISS"
                print(f"  {mark} {q['id']} rank={q['rank']} query={q['query']!r} -> {q['retrieved']}")
    print("\n".join(detail))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "ablation.md").write_text("# Challenge 5 ablation\n\n" + table + "\n" + "\n".join(detail) + "\n",
                                         encoding="utf-8")
    print(f"\nwrote {OUT_DIR / 'ablation.md'}")
    return 0


# --------------------------------------------------------------------------------------------- answers + judge
JUDGE_BRIEF = """You grade one answer from a retrieval-augmented assistant against the excerpts it was given. \
Use ONLY the excerpts as ground truth; ignore your own knowledge.
- faithful: true if every factual claim in the answer is supported by the excerpts (paraphrase is fine) and each \
citation points to an excerpt that supports the claim it is attached to. false if any claim is unsupported, \
contradicts the excerpts, or cites an excerpt that doesn't support it. A reply that says the answer is "not in the \
documents" is faithful.
- answers_question: true if it addresses the question, or correctly says "not in the documents" when the excerpts \
really lack the answer.
- unsupported_claims: quote each unsupported claim (empty list if none).
- reason: one or two sentences.
House rule (not a claim needing support): when two documents conflict, the assistant is instructed to follow the one \
with the later effective date and to say it is doing so. A statement like "following the later document (effective \
...)" is allowed. Claiming that a document "supersedes" or "replaces" another IS a factual claim and needs support.
If a <conversation> is given, facts the user stated there (e.g. "8 days late") may be used without excerpt support."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "faithful": {"type": "boolean"},
        "answers_question": {"type": "boolean"},
        "unsupported_claims": {"type": "array", "items": {"type": "string"}},
        "reason": {"type": "string"},
    },
    "required": ["faithful", "answers_question", "unsupported_claims", "reason"],
    "additionalProperties": False,
}


def run_answers(provider, model: str, recipe: Recipe, policies_dir: Path, catalog_path: Path, cache_path: Path,
                golden: list[dict], price_of: Callable[[int, int], float], max_tokens: int = 700) -> int:
    from ..retry import call_with_retry

    corpus = _corpora(policies_dir, catalog_path, cache_path, {recipe.chunking})[recipe.chunking]
    retriever = Retriever(corpus, recipe, rewriter=make_llm_rewriter(provider, model))
    spend_in = spend_out = 0
    ledger = []
    for item in golden:
        trace = retriever.search(item["question"], item.get("history"))
        prompt = grounded_prompt(item["question"], trace.hits)
        if item.get("history"):
            transcript = "\n".join(f"{m['role']}: {m['content']}" for m in item["history"])
            prompt = f"Conversation so far:\n{transcript}\n\n{prompt}"
        reply, _ = call_with_retry(lambda: provider.complete(
            system=answer_brief(), user=prompt, model=model, temperature=None,
            max_tokens=max_tokens, timeout=90))
        spend_in += reply.input_tokens
        spend_out += reply.output_tokens
        backed, phantom = audit_citations(reply.text, trace.hits)
        record = {"id": item["id"], "category": item["category"], "question": item["question"],
                  "query": trace.query, "retrieved": [h.chunk.chunk_id for h in trace.hits],
                  "answer": reply.text, "cited": backed, "phantom_citations": phantom}
        said_not_found = NOT_FOUND in reply.text.lower()
        if not item["expect"]:
            record["no_answer_correct"] = said_not_found and not citations_in(reply.text)
        else:
            # The judge must see the same conversation the answerer saw (the first version didn't, so facts from
            # the chat history looked invented).
            conversation = ("<conversation>\n" + "\n".join(f"{m['role']}: {m['content']}" for m in item["history"])
                            + "\n</conversation>\n\n") if item.get("history") else ""
            verdict, _ = call_with_retry(lambda: provider.structured(
                system=JUDGE_BRIEF, messages=[{"role": "user", "content":
                    f"{conversation}<excerpts>\n{grounded_prompt(item['question'], trace.hits)}\n</excerpts>\n\n"
                    f"<answer>\n{reply.text}\n</answer>"}],
                model=model, schema_name="faithfulness_verdict", schema_description="Grade one RAG answer.",
                json_schema=JUDGE_SCHEMA, max_tokens=600, timeout=150))
            spend_in += verdict.input_tokens
            spend_out += verdict.output_tokens
            record["judge"] = verdict.payload or {"faithful": None, "reason": f"judge returned no JSON: {verdict.stray_text[:120]}"}
        if item["category"] == "contradiction" or item["id"] == "q29":
            # Pass = the answer relies on the newer document, and IF it also cites the older one it says it chose
            # the newer (only one document in context means there is no conflict to mention).
            cites_newer = any(c.startswith("returns-and-exchanges-2026.md#") for c in backed)
            cites_older = any(c.startswith("returns.md#") for c in backed)
            says_so = bool(re.search(r"2026-07-01|later|newer|latest", reply.text, re.I))
            record["newer_doc_and_says_so"] = cites_newer and (says_so or not cites_older)
        ledger.append(record)
        mark = record.get("judge", {}).get("faithful", record.get("no_answer_correct"))
        print(f"  {item['id']} [{item['category']}] {'ok' if mark else 'FLAG'} | cited {backed or '-'}", file=sys.stderr)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "answers.jsonl"
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ledger), encoding="utf-8")

    judged = [r for r in ledger if "judge" in r and r["judge"].get("faithful") is not None]
    unjudged = [r["id"] for r in ledger if "judge" in r and r["judge"].get("faithful") is None]
    if unjudged:
        print(f"judge returned no verdict for: {unjudged} (excluded from the faithfulness rate)")
    faithful = sum(1 for r in judged if r["judge"]["faithful"])
    on_point = sum(1 for r in judged if r["judge"].get("answers_question"))
    unanswerable = [r for r in ledger if "no_answer_correct" in r]
    conflicts = [r for r in ledger if "newer_doc_and_says_so" in r]
    print(f"\nrecipe: {recipe}")
    print(f"faithfulness (LLM judge): {faithful}/{len(judged)} = {faithful / max(1, len(judged)):.0%}"
          f" | answers the question: {on_point}/{len(judged)}")
    print(f"unanswerable -> 'not in the documents': {sum(r['no_answer_correct'] for r in unanswerable)}/{len(unanswerable)}")
    print(f"contradiction answered from newer doc AND says so: {sum(r['newer_doc_and_says_so'] for r in conflicts)}/{len(conflicts)}"
          f" ({', '.join(r['id'] + ('=ok' if r['newer_doc_and_says_so'] else '=NO') for r in conflicts)})")
    print(f"phantom citations (cited ids not in context): {sum(len(r['phantom_citations']) for r in ledger)}")
    print(f"cost: in={spend_in} out={spend_out} ~${price_of(spend_in, spend_out):.4f}")
    for r in judged:
        if not r["judge"]["faithful"]:
            print(f"  UNFAITHFUL {r['id']}: {r['judge'].get('reason')} {r['judge'].get('unsupported_claims')}")
    sample = random.Random(5).sample([r["id"] for r in judged], k=min(6, len(judged)))
    print(f"\nwrote {out_path}. Manual spot check: read these answers and record whether you agree with the judge: {sample}")
    return 0


def recipe_by_label(steps: str) -> Recipe:
    """'kept' (steps 0-4: what the ablation kept), 'final' (all 6 steps) or a ladder index ('0'..'5')."""
    if steps == "kept":
        return replace(ABLATION_LADDER[4], label="kept: structured + hybrid + rerank + rewrite")
    if steps in ("final", "full"):
        return ABLATION_LADDER[-1]
    return ABLATION_LADDER[int(steps)]


__all__ = ["check_golden", "run_ablation", "run_answers", "load_golden", "recipe_by_label", "replace"]
