"""`desk` command line.

Challenge 1: `desk ask "question"`. Challenge 2: `desk chat`.
Challenge 3: `desk extract`, `desk extract-eval`, `desk extract-skus`.
Challenge 4: `desk ingest`, then `desk ask` answers from policies/ with citations (`--no-rag` for plain).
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
        if not args.no_rag:
            # Challenge 4: retrieve the top-k policy chunks and answer only from them, with citations.
            from .rag.answer import GROUNDED_BRIEF, grounded_prompt, print_debug
            from .rag.store import PolicyIndex

            try:
                hits = PolicyIndex().search(args.question, k=args.top_k)
            except FileNotFoundError as e:
                print(f"error: {e} (or use --no-rag for the Challenge 1 behaviour)", file=sys.stderr)
                return 1
            if args.debug:
                print_debug(hits)
            system, user_message = GROUNDED_BRIEF, grounded_prompt(args.question, hits)
        retrieval_s = time.perf_counter() - start
        provider = get_provider(provider_name)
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


def cmd_ingest(args: argparse.Namespace) -> int:
    from .rag.store import ingest

    try:
        return ingest(Path(args.policies), chunk_tokens=args.chunk_tokens, overlap_tokens=args.overlap_tokens)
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
        # Naive RAG in chat: retrieve using ONLY the latest user message (no query rewriting yet, so
        # vague follow-ups like "what about for bulk?" retrieve poorly; that is a Challenge 4 Break it).
        from .rag.answer import GROUNDED_BRIEF, grounded_prompt, print_debug
        from .rag.store import PolicyIndex

        try:
            policy_index = PolicyIndex()
        except FileNotFoundError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        system = GROUNDED_BRIEF + "\nUse the conversation for context, but every fact must come from the excerpts."

        def retriever(user_text: str) -> tuple[str, list]:
            hits = policy_index.search(user_text, k=args.top_k)
            if args.debug:
                print_debug(hits)
            return grounded_prompt(user_text, hits), hits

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
    ask.add_argument("--top-k", type=int, default=4, help="Chunks to retrieve (default 4)")
    ask.add_argument("--debug", action="store_true", help="Print retrieved chunks and similarity scores")
    ask.set_defaults(func=cmd_ask)

    ing = sub.add_parser("ingest", help="Chunk, embed and index policies/ into a FAISS index (idempotent)")
    ing.add_argument("--policies", default="policies")
    ing.add_argument("--chunk-tokens", type=int, default=500)
    ing.add_argument("--overlap-tokens", type=int, default=50)
    ing.set_defaults(func=cmd_ingest)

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
    chat.add_argument("--top-k", type=int, default=4)
    chat.add_argument("--debug", action="store_true", help="With --rag: print retrieved chunks and scores")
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
