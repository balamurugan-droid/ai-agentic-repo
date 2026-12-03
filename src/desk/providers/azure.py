"""Azure AI (OpenAI-compatible Responses API) backend. Secondary provider."""
from __future__ import annotations

import os
from typing import Iterator

import openai
from openai import OpenAI

import json

from .base import FatalError, Message, Reply, RetryableError, StreamEnd, StreamItem, StructuredReply

_RETRYABLE = (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError)


def _base_url(endpoint: str) -> str:
    # Mail snippet gave ".../openai/v1/responses"; the SDK wants the base ".../openai/v1/".
    endpoint = endpoint.rstrip("/")
    if endpoint.endswith("/responses"):
        endpoint = endpoint[: -len("/responses")]
    return endpoint + "/"


def _map_error(e: Exception) -> Exception:
    if isinstance(e, _RETRYABLE):
        return RetryableError(f"{type(e).__name__}: {e}")
    if isinstance(e, openai.APIStatusError):
        return FatalError(f"HTTP {e.status_code}: {e.message}")
    return e


class AzureProvider:
    name = "azure"

    def __init__(self) -> None:
        self._client = None

    def _get_client(self, timeout: float) -> OpenAI:
        if self._client is None:
            endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
            key = os.getenv("AZURE_OPENAI_API_KEY")
            if not endpoint or not key:
                raise FatalError("Set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY.")
            # max_retries=0: our wrapper owns retry behaviour.
            self._client = OpenAI(base_url=_base_url(endpoint), api_key=key, timeout=timeout, max_retries=0)
        return self._client

    @staticmethod
    def _kwargs(system, input_, model, temperature, max_tokens) -> dict:
        kwargs = {
            "model": model,  # Azure deployment name
            "instructions": system,
            "input": input_,
            "max_output_tokens": max_tokens,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        return kwargs

    def complete(self, *, system, user, model, temperature, max_tokens, timeout) -> Reply:
        try:
            resp = self._get_client(timeout).responses.create(
                **self._kwargs(system, user, model, temperature, max_tokens)
            )
        except (openai.APIError,) as e:
            raise _map_error(e) from e
        u = resp.usage
        return Reply(resp.output_text, getattr(u, "input_tokens", 0), getattr(u, "output_tokens", 0))

    def stream(self, *, system, messages, model, temperature, max_tokens, timeout) -> Iterator[StreamItem]:
        input_ = [{"role": m["role"], "content": m["content"]} for m in messages]
        in_tok = out_tok = 0
        stop_reason = None
        try:
            events = self._get_client(timeout).responses.create(
                stream=True, **self._kwargs(system, input_, model, temperature, max_tokens)
            )
            for event in events:
                etype = getattr(event, "type", "")
                if etype == "response.output_text.delta":
                    yield event.delta
                elif etype in ("response.completed", "response.incomplete"):
                    resp = event.response
                    u = resp.usage
                    in_tok, out_tok = getattr(u, "input_tokens", 0), getattr(u, "output_tokens", 0)
                    details = getattr(resp, "incomplete_details", None)
                    stop_reason = getattr(details, "reason", None) or "end_turn"
                    if stop_reason == "max_output_tokens":
                        stop_reason = "max_tokens"
                elif etype in ("error", "response.failed"):
                    raise FatalError(f"Azure stream failed: {event}")
        except openai.APIError as e:
            raise _map_error(e) from e
        yield StreamEnd(in_tok, out_tok, stop_reason)

    def structured(
        self, *, system, messages, model, schema_name, schema_description, json_schema, max_tokens, timeout,
        temperature=None,
    ) -> StructuredReply:
        # Responses API JSON-schema mode. strict=False to stay tolerant of schema keywords the endpoint may not
        # support in strict mode (untested until the Azure key is rotated); our Pydantic validator is the real gate.
        input_ = [{"role": m["role"], "content": m["content"]} for m in messages]
        kwargs = self._kwargs(system, input_, model, temperature, max_tokens)
        kwargs["text"] = {"format": {"type": "json_schema", "name": schema_name, "description": schema_description,
                                     "schema": json_schema, "strict": False}}
        try:
            resp = self._get_client(timeout).responses.create(**kwargs)
        except openai.APIError as e:
            raise _map_error(e) from e
        raw_text = resp.output_text or ""
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            parsed = None
        u = resp.usage
        details = getattr(resp, "incomplete_details", None)
        stop = getattr(details, "reason", None) or "end_turn"
        return StructuredReply(
            parsed if isinstance(parsed, dict) else None,
            "" if isinstance(parsed, dict) else raw_text,
            getattr(u, "input_tokens", 0),
            getattr(u, "output_tokens", 0),
            "max_tokens" if stop == "max_output_tokens" else stop,
        )
