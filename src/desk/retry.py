"""Retry with exponential backoff (max 3 attempts) plus failure simulation."""
from __future__ import annotations

import os
import sys
import time

from .providers.base import FatalError, Reply, RetryableError

MAX_ATTEMPTS = 3
BASE_DELAY = 1.0  # seconds; doubles each retry: 1s, 2s


def _maybe_simulate() -> None:
    mode = os.getenv("DESK_SIMULATE_FAILURE", "").lower()
    if mode == "429":
        raise RetryableError("Simulated 429 Too Many Requests")
    if mode == "timeout":
        raise RetryableError("Simulated timeout")


def call_with_retry(fn, *, base_delay: float = BASE_DELAY) -> tuple[Reply, int]:
    """Run fn() up to MAX_ATTEMPTS times. Returns (reply, attempts_used)."""
    last: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            _maybe_simulate()
            return fn(), attempt
        except RetryableError as e:
            last = e
            if attempt == MAX_ATTEMPTS:
                break
            delay = base_delay * (2 ** (attempt - 1))
            print(f"[retry] attempt {attempt}/{MAX_ATTEMPTS} failed: {e}. Retrying in {delay:.0f}s...", file=sys.stderr)
            time.sleep(delay)
    raise FatalError(f"Gave up after {MAX_ATTEMPTS} attempts. Last error: {last}")
