"""Provider-neutral LLM interface.

Message format (list of dicts) used everywhere in the episode loop:
  {"role": "system", "content": str}
  {"role": "user", "content": str, "state": dict | None}      # 'state' is read only by mocks
  {"role": "assistant", "content": str, "tool_calls": [ToolCall], "raw": Any}
  {"role": "tool", "tool_call_id": str, "name": str, "content": str(JSON)}
Adapters translate this into their SDK's native format.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def as_dict(self) -> dict[str, int]:
        return {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens}


@dataclass
class AssistantTurn:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    raw: Any = None  # provider-native content, replayed within the same turn when required


class LLMClient(ABC):
    provider: str = "abstract"

    def __init__(self, model_key: str, model_cfg: dict[str, Any]):
        self.model_key = model_key
        self.model_cfg = model_cfg
        self.model_id = model_cfg.get("model_id", model_key)

    @abstractmethod
    async def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        ...

    def cost_usd(self, usage: Usage) -> float:
        pin = float(self.model_cfg.get("price_in_per_mtok", 0.0))
        pout = float(self.model_cfg.get("price_out_per_mtok", 0.0))
        return usage.input_tokens * pin / 1e6 + usage.output_tokens * pout / 1e6

    def debug_info(self) -> dict[str, Any]:
        return {}
