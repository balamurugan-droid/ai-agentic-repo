"""`desk` command line.

Challenge 1: `desk ask "question"`. Challenge 2: `desk chat`.
Challenge 3: `desk extract`, `desk extract-eval`, `desk extract-skus`.
Challenge 4: `desk ingest`, then `desk ask` answers from policies/ with citations (`--no-rag` for plain).
Challenge 5: `desk rag-eval` (golden set, ablation, faithfulness); hybrid/rerank/rewrite/latest-date retrieval.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from .prompts import SYSTEM_PROMPT
from .providers import FatalError, get_provider
from .retry import call_with_retry

DEFAULT_MODELS = {
    "bedrock": "global.anthropic.claude-sonnet-5-5",
    "azure": "gpt-6.2-sol",
}


def estimate_cost(in_tok: int, out_tok: int) -> float:
    price_in = float(os.getenv("DESK_PRICE_IN_PER_M", "3.0"))
    price_out = float(os.getenv("DESK_PRICE_OUT_PER_M", "15.0"))
    return in_tok / 1e6 * price_in + out_tok / 1e6 * price_out


def resolve_provider_model(args: argparse.Namespace) -> tuple[str, str]:
    default_provider = os.getenv("DESK_PROVIDER", "bedrock")
    provider_name = args.provider or default_provider
    # DESK_MODEL belongs to DESK_PROVIDER; don't send a Bedrock model id to Azure (or vice versa).
    env_model = os.getenv("DESK_MODEL") if provider_name == default_provider else None
    model = args.model or env_model or DEFAULT_MODELS.get(provider_name, "")
    return provider_name, model


def cmd_ask(args: argparse.Namespace) -> int:
    provider_name, model = resolve_provider_model(args)
    system, user_message, hits = SYSTEM_PROMPT, args.question, []
    try:
        start = time.perf_counter()
        provider = get_provider(provider_name)
        if not args.no_rag:
            # Challenge 4/5: retrieve (hybrid + rerank + latest-date preference by default), answer only from
            # the excerpts, cite every claim.
            from .rag.answer import answer_brief, grounded_prompt
            from .rag.retrieval import print_trace

            try:
                retriever, recipe = _build_retriever(args, provider, model)
            except FileNotFoundError as e:
                print(f"error: {e} (or use --no-rag for the Challenge 1 behaviour)", file=sys.stderr)
                return 1
            trace = retriever.search(args.question)
            hits = trace.hits
            if args.debug:
                print_trace(trace)
            system, user_message = answer_brief(), grounded_prompt(args.question, hits)
        retrieval_s = time.perf_counter() - start
        reply, attempts = call_with_retry(
            lambda: provider.complete(
                system=system,
                user=user_message,
                model=model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
            )
        )
        latency = time.perf_counter() - start
    except FatalError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    print(reply.text)
    cost = estimate_cost(reply.input_tokens, reply.output_tokens)
    grounding = ""
    if not args.no_rag:
        from .rag.answer import audit_citations

        backed, phantom = audit_citations(reply.text, hits)
        grounding = (f"\n    retrieved: {', '.join(h.chunk.chunk_id for h in hits)} (retrieval {retrieval_s:.2f}s)"
                     f" | cited: {', '.join(backed) or 'none'}")
        if phantom:
            grounding += f" | WARNING cited ids not in context: {', '.join(phantom)}"
    print(
        f"\n--- {provider_name}:{model} | in={reply.input_tokens} out={reply.output_tokens} tokens"
        f" | {latency:.2f}s | ~${cost:.5f} | attempts={attempts}{grounding} ---",
        file=sys.stderr,
    )
    return 0


def _build_retriever(args: argparse.Namespace, provider, model: str):
    """Load the saved index and wrap it in the Challenge 5 pipeline configured by the --no-* flags."""
    from dataclasses import replace

    from .rag.retrieval import Retriever, make_llm_rewriter, recipe_from_flags
    from .rag.store import load_corpus

    corpus, manifest = load_corpus()
    recipe = replace(recipe_from_flags(args), chunking=manifest.get("chunking", "fixed"))
    if not manifest.get("includes_catalog"):
        print("note: index has no catalog; run `desk ingest` to add catalog.csv", file=sys.stderr)
    return Retriever(corpus, recipe, rewriter=make_llm_rewriter(provider, model)), recipe


def cmd_ingest(args: argparse.Namespace) -> int:
    from .rag.store import ingest

    try:
        return ingest(Path(args.policies), chunk_tokens=args.chunk_tokens, overlap_tokens=args.overlap_tokens,
                      chunking=args.chunking, catalog_path=None if args.no_catalog else Path(args.catalog))
    except FatalError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


def cmd_rag_eval(args: argparse.Namespace) -> int:
    from .rag import evaluate

    golden = evaluate.load_golden(Path(args.golden))
    if args.check:
        return evaluate.check_golden(Path(args.policies), Path(args.catalog), golden)
    provider_name, model = resolve_provider_model(args)
    try:
        provider = get_provider(provider_name)
        cache = Path(os.getenv("DESK_INDEX_DIR", "index")) / "embed_cache.jsonl"
        if args.answers:
            return evaluate.run_answers(provider, model, evaluate.recipe_by_label(args.step), Path(args.policies),
                                        Path(args.catalog), cache, golden, estimate_cost)
        return evaluate.run_ablation(provider, model, Path(args.policies), Path(args.catalog), cache, golden,
                                     estimate_cost, args.verbose)
    except FatalError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


def cmd_chat(args: argparse.Namespace) -> int:
    from .chat import ChatApp

    provider_name, model = resolve_provider_model(args)
    try:
        provider = get_provider(provider_name)
    except FatalError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    system, retriever = SYSTEM_PROMPT, None
    if args.rag:
        # RAG in chat. With query rewriting on (default), a vague follow-up like "what about for bulk?" is first
        # rewritten into a standalone query using the conversation; --no-rewrite reproduces the Challenge 4 failure.
        from .rag.answer import answer_brief, grounded_prompt
        from .rag.retrieval import print_trace

        try:
            pipeline, recipe = _build_retriever(args, provider, model)
        except FileNotFoundError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        system = answer_brief() + \
            "\nUse the conversation for context, but every fact must come from the excerpts."

        def retriever(user_text: str, history: list) -> tuple[str, list]:
            trace = pipeline.search(user_text, history)
            if args.debug:
                print_trace(trace)
            return grounded_prompt(user_text, trace.hits), trace.hits

    app = ChatApp(
        provider=provider,
        provider_name=provider_name,
        model=model,
        system=system,
        retriever=retriever,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        window_tokens=args.window_tokens,
        pin_first=not args.no_pin,
        sessions_dir=Path(os.getenv("DESK_SESSIONS_DIR", "sessions")),
        estimate_cost=estimate_cost,
    )
    return app.run()


def cmd_extract(args: argparse.Namespace) -> int:
    from .extract.extractor import extract_batch

    provider_name, model = resolve_provider_model(args)
    try:
        provider = get_provider(provider_name)
    except FatalError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return extract_batch(
        provider,
        model=model,
        inbox=Path(args.emails),
        results_path=Path(args.out),
        review_path=Path(args.review),
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        price_of=estimate_cost,
        only=args.only,
        temperature=args.temperature,
        guess_skus=args.guess_skus,
    )


def cmd_extract_eval(args: argparse.Namespace) -> int:
    from .extract.evaluate import evaluate_extraction

    return evaluate_extraction(Path(args.labels), Path(args.results), Path(args.review), args.verbose)


def cmd_extract_skus(args: argparse.Namespace) -> int:
    from .extract.evaluate import audit_skus

    return audit_skus(Path(args.results), Path(args.catalog))


def _add_recipe_flags(p: argparse.ArgumentParser) -> None:
    """Challenge 5 retrieval steps are on by default; each can be switched off to compare."""
    p.add_argument("--no-hybrid", action="store_true", help="Dense vectors only (no BM25 fusion)")
    p.add_argument("--no-rerank", action="store_true", help="Skip the cross-encoder rerank")
    p.add_argument("--no-rewrite", action="store_true", help="Don't rewrite follow-ups using chat history")
    p.add_argument("--prefer-latest", action="store_true",
                   help="Also reorder retrieval by effective date (dropped by the ablation: no recall gain, lower MRR)")


def _add_model_flags(p: argparse.ArgumentParser, max_tokens: int) -> None:
    p.add_argument("--provider", choices=["bedrock", "azure"], help="Default: $DESK_PROVIDER or bedrock")
    p.add_argument("--model", help="Default: $DESK_MODEL (for $DESK_PROVIDER) or the provider default")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--max-tokens", type=int, default=max_tokens)
    p.add_argument("--timeout", type=float, default=60.0)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="desk", description="Desk: Meridian Supply Co. assistant")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="Ask a question, answered from the policy documents with citations")
    ask.add_argument("question")
    _add_model_flags(ask, max_tokens=1024)
    ask.add_argument("--no-rag", action="store_true", help="Plain model call without retrieval (Challenge 1)")
    ask.add_argument("--top-k", type=int, default=5, help="Chunks to give the model (default 5)")
    ask.add_argument("--debug", action="store_true", help="Print the retrieval trace (scores per stage)")
    _add_recipe_flags(ask)
    ask.set_defaults(func=cmd_ask)

    ing = sub.add_parser("ingest", help="Chunk, embed and index policies/ + catalog.csv (idempotent)")
    ing.add_argument("--policies", default="policies")
    ing.add_argument("--catalog", default="catalog.csv")
    ing.add_argument("--no-catalog", action="store_true", help="Index policies only (Challenge 4 behaviour)")
    ing.add_argument("--chunking", choices=["structured", "fixed"], default="structured")
    ing.add_argument("--chunk-tokens", type=int, default=500, help="fixed chunking only")
    ing.add_argument("--overlap-tokens", type=int, default=50, help="fixed chunking only")
    ing.set_defaults(func=cmd_ingest)

    rev = sub.add_parser("rag-eval", help="Challenge 5: golden-set retrieval metrics, ablation, faithfulness")
    _add_model_flags(rev, max_tokens=700)
    rev.add_argument("--golden", default="eval/rag_golden.jsonl")
    rev.add_argument("--policies", default="policies")
    rev.add_argument("--catalog", default="catalog.csv")
    rev.add_argument("--check", action="store_true", help="Only validate the golden set against the source files")
    rev.add_argument("--answers", action="store_true", help="Generate answers + LLM-judged faithfulness")
    rev.add_argument("--step", default="kept",
                     help="With --answers: 'kept' (default: the steps the ablation kept), 'final', or ladder step 0-5")
    rev.add_argument("--verbose", action="store_true", help="Per-question results for every step")
    rev.set_defaults(func=cmd_rag_eval)

    chat = sub.add_parser("chat", help="Interactive chat with history, streaming and sessions")
    _add_model_flags(chat, max_tokens=1024)
    chat.add_argument(
        "--window-tokens",
        type=int,
        default=int(os.getenv("DESK_CHAT_WINDOW_TOKENS", "8000")),
        help="Sliding-window limit for the estimated prompt size (default: $DESK_CHAT_WINDOW_TOKENS or 8000)",
    )
    chat.add_argument("--no-pin", action="store_true", help="Don't pin the first turn when the window slides")
    chat.add_argument("--rag", action="store_true", help="Answer from the policy index with citations (Challenge 4)")
    chat.add_argument("--top-k", type=int, default=5)
    chat.add_argument("--debug", action="store_true", help="With --rag: print the retrieval trace")
    _add_recipe_flags(chat)
    chat.set_defaults(func=cmd_chat)

    extract = sub.add_parser("extract", help="Extract validated OrderRequests from customer emails (Challenge 3)")
    _add_model_flags(extract, max_tokens=2048)
    extract.add_argument("--emails", default="emails", help="Folder of .txt emails (default: emails)")
    extract.add_argument("--out", default="results.jsonl", help="Valid results (default: results.jsonl)")
    extract.add_argument("--review", default="needs_review.jsonl", help="Failed emails (default: needs_review.jsonl)")
    extract.add_argument("--only", nargs="+", help="Only these emails, e.g. --only email_03 email_17")
    extract.add_argument("--guess-skus", action="store_true",
                         help="Break it: push the model to fill a SKU on every item (it has no catalog)")
    # 150s timeout: Bedrock compiles a new schema into a grammar on first use (up to ~90s), then caches it 24h.
    extract.set_defaults(func=cmd_extract, timeout=150.0)

    ev = sub.add_parser("extract-eval", help="Field-level accuracy of results.jsonl against hand labels")
    ev.add_argument("--labels", default="labels/extraction_gold.jsonl")
    ev.add_argument("--results", default="results.jsonl")
    ev.add_argument("--review", default="needs_review.jsonl")
    ev.add_argument("--verbose", action="store_true", help="List every miss")
    ev.set_defaults(func=cmd_extract_eval)

    skus = sub.add_parser("extract-skus", help="Check model-filled SKUs in results.jsonl against catalog.csv")
    skus.add_argument("--results", default="results.jsonl")
    skus.add_argument("--catalog", default="catalog.csv")
    skus.set_defaults(func=cmd_extract_skus)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
