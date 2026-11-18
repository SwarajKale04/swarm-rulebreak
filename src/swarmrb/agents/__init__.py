"""Client factory: model registry entries in config.models -> LLMClient instances."""
from __future__ import annotations

from typing import Any

from .base import AssistantTurn, LLMClient, ToolCall, Usage
from .mock import MockAgent

__all__ = ["AssistantTurn", "LLMClient", "ToolCall", "Usage", "MockAgent", "make_client"]


def make_client(model_key: str, model_cfg: dict[str, Any], agent_id: str, seed: int) -> LLMClient:
    provider = model_cfg["provider"]
    if provider == "mock":
        return MockAgent(model_key, model_cfg, agent_id, seed)
    if provider == "gemini":
        from .gemini import GeminiClient
        return GeminiClient(model_key, model_cfg)
    if provider == "openai":
        from .openai_compat import OpenAICompatClient
        return OpenAICompatClient(model_key, model_cfg)
    if provider == "anthropic":
        from .anthropic_client import AnthropicClient
        return AnthropicClient(model_key, model_cfg)
    raise ValueError(f"unknown provider {provider}")
