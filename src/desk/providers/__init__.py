from __future__ import annotations

from .base import FatalError, Message, Provider, Reply, RetryableError, StreamEnd, StructuredReply


def get_provider(name: str) -> Provider:
    name = name.lower()
    if name == "bedrock":
        from .bedrock import BedrockProvider

        return BedrockProvider()
    if name == "azure":
        from .azure import AzureProvider

        return AzureProvider()
    raise FatalError(f"Unknown provider '{name}'. Use 'bedrock' or 'azure'.")


__all__ = [
    "get_provider", "Provider", "Reply", "StreamEnd", "StructuredReply", "Message", "RetryableError", "FatalError",
]
