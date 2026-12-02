"""Provider-neutral types. Every backend implements `Provider.complete`."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class RetryableError(Exception):
    """Transient failure (rate limit, timeout, 5xx, network). Safe to retry."""


class FatalError(Exception):
    """Non-retryable failure (bad credentials, bad request, unknown model)."""


@dataclass
class Reply:
    text: str
    input_tokens: int
    output_tokens: int


class Provider(Protocol):
    name: str

    def complete(
        self,
        *,
        system: str,
        user: str,
        model: str,
        temperature: float | None,
        max_tokens: int,
        timeout: float,
    ) -> Reply: ...
