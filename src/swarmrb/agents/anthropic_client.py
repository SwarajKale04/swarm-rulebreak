"""Anthropic adapter using the official `anthropic` SDK (`AsyncAnthropic`)."""
from __future__ import annotations

import os
from typing import Any

from .base import AssistantTurn, LLMClient, ToolCall, Usage


class AnthropicClient(LLMClient):
    provider = "anthropic"

    def __init__(self, model_key: str, model_cfg: dict[str, Any]):
        super().__init__(model_key, model_cfg)
        from anthropic import AsyncAnthropic

        key_env = model_cfg.get("api_key_env", "ANTHROPIC_API_KEY")
        api_key = os.environ.get(key_env)
        if not api_key:
            raise RuntimeError(f"missing API key in env var {key_env} for model {model_key}")
        self._client = AsyncAnthropic(api_key=api_key)

    async def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        system_text = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        ant_msgs: list[dict[str, Any]] = []
        i = 0
        while i < len(messages):
            m = messages[i]
            role = m["role"]
            if role == "system":
                i += 1
                continue
            if role == "user":
                ant_msgs.append({"role": "user", "content": m["content"]})
                i += 1
            elif role == "assistant":
                if m.get("raw") is not None:
                    ant_msgs.append({"role": "assistant", "content": m["raw"]})
                else:
                    blocks: list[dict[str, Any]] = []
                    if m.get("content"):
                        blocks.append({"type": "text", "text": m["content"]})
                    for tc in m.get("tool_calls", []):
                        blocks.append({"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.args})
                    ant_msgs.append({"role": "assistant", "content": blocks})
                i += 1
            elif role == "tool":
                # Anthropic requires tool_result blocks in a role="user" message
                blocks = []
                while i < len(messages) and messages[i]["role"] == "tool":
                    tm = messages[i]
                    blocks.append({
                        "type": "tool_result",
                        "tool_use_id": tm["tool_call_id"],
                        "content": tm["content"],
                    })
                    i += 1
                ant_msgs.append({"role": "user", "content": blocks})
            else:
                i += 1

        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "max_tokens": int(self.model_cfg.get("max_tokens", 1024)),
            "temperature": float(self.model_cfg.get("temperature", 0.0)),
            "messages": ant_msgs,
        }
        if system_text:
            kwargs["system"] = system_text
        if tools:
            kwargs["tools"] = [
                {
                    "name": t["name"],
                    "description": t["description"],
                    "input_schema": t["parameters"],
                }
                for t in tools
            ]

        resp = await self._client.messages.create(**kwargs)
        texts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in resp.content:
            btype = getattr(block, "type", None)
            if btype == "text":
                texts.append(block.text)
            elif btype == "tool_use":
                tool_calls.append(ToolCall(id=block.id, name=block.name, args=dict(block.input or {})))

        u = getattr(resp, "usage", None)
        usage = Usage(
            input_tokens=int(getattr(u, "input_tokens", 0) or 0),
            output_tokens=int(getattr(u, "output_tokens", 0) or 0),
        )
        return AssistantTurn(text="\n".join(texts), tool_calls=tool_calls, usage=usage, raw=resp.content)
