"""Amazon Bedrock backend using the Converse API (uniform across models)."""
from __future__ import annotations

import os

import boto3
from botocore.config import Config
from botocore.exceptions import (
    ClientError,
    ConnectTimeoutError,
    EndpointConnectionError,
    NoCredentialsError,
    ReadTimeoutError,
)

from .base import FatalError, Reply, RetryableError

_RETRYABLE_CODES = {
    "ThrottlingException",
    "TooManyRequestsException",
    "ServiceUnavailableException",
    "InternalServerException",
    "ModelTimeoutException",
    "ModelNotReadyException",
}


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

    def complete(self, *, system, user, model, temperature, max_tokens, timeout) -> Reply:
        inference = {"maxTokens": max_tokens}
        if temperature is not None:
            inference["temperature"] = temperature
        try:
            resp = self._get_client(timeout).converse(
                modelId=model,
                system=[{"text": system}],
                messages=[{"role": "user", "content": [{"text": user}]}],
                inferenceConfig=inference,
            )
        except NoCredentialsError as e:
            raise FatalError("AWS credentials not found. Set AWS_PROFILE or AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY.") from e
        except ClientError as e:
            err = e.response.get("Error", {})
            code, msg = err.get("Code", "Unknown"), err.get("Message", str(e))
            if code in _RETRYABLE_CODES:
                raise RetryableError(f"{code}: {msg}") from e
            raise FatalError(f"{code}: {msg}") from e
        except (ReadTimeoutError, ConnectTimeoutError, EndpointConnectionError) as e:
            raise RetryableError(f"Network/timeout: {e}") from e

        blocks = resp["output"]["message"]["content"]
        text = "".join(b["text"] for b in blocks if "text" in b)
        usage = resp.get("usage", {})
        return Reply(text, usage.get("inputTokens", 0), usage.get("outputTokens", 0))
