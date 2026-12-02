"""Azure AI (OpenAI-compatible Responses API) backend. Secondary provider."""
from __future__ import annotations

import os

import openai
from openai import OpenAI

from .base import FatalError, Reply, RetryableError


def _base_url(endpoint: str) -> str:
    # Mail snippet gave ".../openai/v1/responses"; the SDK wants the base ".../openai/v1/".
    endpoint = endpoint.rstrip("/")
    if endpoint.endswith("/responses"):
        endpoint = endpoint[: -len("/responses")]
    return endpoint + "/"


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

    def complete(self, *, system, user, model, temperature, max_tokens, timeout) -> Reply:
        kwargs = {
            "model": model,  # Azure deployment name
            "instructions": system,
            "input": user,
            "max_output_tokens": max_tokens,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        try:
            resp = self._get_client(timeout).responses.create(**kwargs)
        except (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError) as e:
            raise RetryableError(f"{type(e).__name__}: {e}") from e
        except openai.APIStatusError as e:
            raise FatalError(f"HTTP {e.status_code}: {e.message}") from e
        u = resp.usage
        return Reply(resp.output_text, getattr(u, "input_tokens", 0), getattr(u, "output_tokens", 0))
