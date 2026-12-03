"""Amazon Bedrock backend using the Converse / ConverseStream APIs (uniform across models)."""
from __future__ import annotations

import os
from typing import Iterator

import boto3
from botocore.config import Config
from botocore.exceptions import (
    ClientError,
    ConnectTimeoutError,
    EndpointConnectionError,
    NoCredentialsError,
    ReadTimeoutError,
)

from .base import FatalError, Message, Reply, RetryableError, StreamEnd, StreamItem

# Mid-stream errors arrive with lower-camel codes (e.g. "throttlingException"), so compare normalised.
_RETRYABLE_CODES = {
    "throttlingexception",
    "toomanyrequestsexception",
    "serviceunavailableexception",
    "internalserverexception",
    "modeltimeoutexception",
    "modelnotreadyexception",
    "modelstreamerrorexception",
}


def _to_converse(messages: list[Message]) -> list[dict]:
    return [{"role": m["role"], "content": [{"text": m["content"]}]} for m in messages]


def _map_error(e: Exception) -> Exception:
    """Translate botocore exceptions into our Retryable/Fatal split."""
    if isinstance(e, NoCredentialsError):
        return FatalError("AWS credentials not found. Set AWS_PROFILE or AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY.")
    if isinstance(e, ClientError):  # includes EventStreamError raised while iterating a stream
        err = e.response.get("Error", {})
        code, msg = err.get("Code", "Unknown"), err.get("Message", str(e))
        cls = RetryableError if code.lower() in _RETRYABLE_CODES else FatalError
        return cls(f"{code}: {msg}")
    if isinstance(e, (ReadTimeoutError, ConnectTimeoutError, EndpointConnectionError)):
        return RetryableError(f"Network/timeout: {e}")
    return e


_BOTO_ERRORS = (NoCredentialsError, ClientError, ReadTimeoutError, ConnectTimeoutError, EndpointConnectionError)


class BedrockProvider:
    name = "bedrock"

    def __init__(self) -> None:
        self.region = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
        self._client = None

    def _get_client(self, timeout: float):
        if self._client is None:
            # We do our own retries (visible, max 3), so disable botocore's.
            cfg = Config(
                read_timeout=timeout,
                connect_timeout=min(timeout, 10),
                retries={"max_attempts": 1, "mode": "standard"},
            )
            self._client = boto3.client("bedrock-runtime", region_name=self.region, config=cfg)
        return self._client

    @staticmethod
    def _inference(temperature: float | None, max_tokens: int) -> dict:
        inference = {"maxTokens": max_tokens}
        if temperature is not None:
            inference["temperature"] = temperature
        return inference

    def complete(self, *, system, user, model, temperature, max_tokens, timeout) -> Reply:
        try:
            resp = self._get_client(timeout).converse(
                modelId=model,
                system=[{"text": system}],
                messages=_to_converse([{"role": "user", "content": user}]),
                inferenceConfig=self._inference(temperature, max_tokens),
            )
        except _BOTO_ERRORS as e:
            raise _map_error(e) from e

        blocks = resp["output"]["message"]["content"]
        text = "".join(b["text"] for b in blocks if "text" in b)
        usage = resp.get("usage", {})
        return Reply(text, usage.get("inputTokens", 0), usage.get("outputTokens", 0))

    def stream(self, *, system, messages, model, temperature, max_tokens, timeout) -> Iterator[StreamItem]:
        in_tok = out_tok = 0
        stop_reason = None
        try:
            resp = self._get_client(timeout).converse_stream(
                modelId=model,
                system=[{"text": system}],
                messages=_to_converse(messages),
                inferenceConfig=self._inference(temperature, max_tokens),
            )
            for event in resp["stream"]:
                if "contentBlockDelta" in event:
                    text = event["contentBlockDelta"]["delta"].get("text")
                    if text:
                        yield text
                elif "messageStop" in event:
                    stop_reason = event["messageStop"].get("stopReason")
                elif "metadata" in event:
                    usage = event["metadata"].get("usage", {})
                    in_tok, out_tok = usage.get("inputTokens", 0), usage.get("outputTokens", 0)
        except _BOTO_ERRORS as e:
            raise _map_error(e) from e
        yield StreamEnd(in_tok, out_tok, stop_reason)
