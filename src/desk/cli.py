"""`desk` command line.

Challenge 1: `desk ask "question"`. Challenge 2: `desk chat`.
Challenge 3: `desk extract`, `desk extract-eval`, `desk extract-skus`.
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
    try:
        provider = get_provider(provider_name)
        start = time.perf_counter()
        reply, attempts = call_with_retry(
            lambda: provider.complete(
                system=SYSTEM_PROMPT,
                user=args.question,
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
    print(
        f"\n--- {provider_name}:{model} | in={reply.input_tokens} out={reply.output_tokens} tokens"
        f" | {latency:.2f}s | ~${cost:.5f} | attempts={attempts} ---",
        file=sys.stderr,
    )
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    from .chat import ChatApp

    provider_name, model = resolve_provider_model(args)
    try:
        provider = get_provider(provider_name)
    except FatalError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    app = ChatApp(
        provider=provider,
        provider_name=provider_name,
        model=model,
        system=SYSTEM_PROMPT,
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

    ask = sub.add_parser("ask", help="Ask a single question")
    ask.add_argument("question")
    _add_model_flags(ask, max_tokens=1024)
    ask.set_defaults(func=cmd_ask)

    chat = sub.add_parser("chat", help="Interactive chat with history, streaming and sessions")
    _add_model_flags(chat, max_tokens=1024)
    chat.add_argument(
        "--window-tokens",
        type=int,
        default=int(os.getenv("DESK_CHAT_WINDOW_TOKENS", "8000")),
        help="Sliding-window limit for the estimated prompt size (default: $DESK_CHAT_WINDOW_TOKENS or 8000)",
    )
    chat.add_argument("--no-pin", action="store_true", help="Don't pin the first turn when the window slides")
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
