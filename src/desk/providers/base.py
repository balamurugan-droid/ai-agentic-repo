"""Provider-neutral types. Every backend implements `complete` (one shot) and `stream` (chat)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Protocol, Union


class RetryableError(Exception):
    """Transient failure (rate limit, timeout, 5xx, network). Safe to retry."""


class FatalError(Exception):
    """Non-retryable failure (bad credentials, bad request, unknown model)."""


@dataclass
class Reply:
    text: str
    input_tokens: int
    output_tokens: int


@dataclass
class StreamEnd:
    """Last item yielded by `Provider.stream`: usage and why generation stopped."""

    input_tokens: int
    output_tokens: int
    stop_reason: str | None = None  # e.g. "end_turn", "max_tokens"


@dataclass
class StructuredReply:
    """Result of a schema-constrained call. `payload` is None if the model produced no structured output."""

    payload: dict | None
    stray_text: str  # any plain text the model emitted alongside (or instead of) the structured output
    input_tokens: int
    output_tokens: int
    stop_reason: str | None = None


# A chat message in provider-neutral form: {"role": "user" | "assistant", "content": str}
Message = dict

StreamItem = Union[str, StreamEnd]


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

    def stream(
        self,
        *,
        system: str,
        messages: list[Message],
        model: str,
        temperature: float | None,
        max_tokens: int,
        timeout: float,
    ) -> Iterator[StreamItem]:
        """Yield text chunks as they arrive, then exactly one StreamEnd."""
        ...

    def structured(
        self,
        *,
        system: str,
        messages: list[Message],
        model: str,
        schema_name: str,
        schema_description: str,
        json_schema: dict,
        max_tokens: int,
        timeout: float,
        temperature: float | None = None,
    ) -> StructuredReply:
        """Force the model to answer with a JSON object for `json_schema` (tool use / JSON-schema mode)."""
        ...
