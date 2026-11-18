"""OpenAI and OpenAI-compatible adapter using the official `openai` SDK (`AsyncOpenAI`)."""
from __future__ import annotations

import json
import os
from typing import Any

from .base import AssistantTurn, LLMClient, ToolCall, Usage


class OpenAICompatClient(LLMClient):
    provider = "openai"

    def __init__(self, model_key: str, model_cfg: dict[str, Any]):
        super().__init__(model_key, model_cfg)
        from openai import AsyncOpenAI

        key_env = model_cfg.get("api_key_env", "OPENAI_API_KEY")
        api_key = os.environ.get(key_env)
        if not api_key:
            raise RuntimeError(f"missing API key in env var {key_env} for model {model_key}")
        base_url = model_cfg.get("base_url")
        if not base_url and model_cfg.get("base_url_env"):
            base_url = os.environ.get(model_cfg["base_url_env"]) or None
        kwargs: dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = AsyncOpenAI(**kwargs)

    async def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        oai_msgs: list[dict[str, Any]] = []
        for m in messages:
            role = m["role"]
            if role in ("system", "user"):
                oai_msgs.append({"role": role, "content": m["content"]})
            elif role == "assistant":
                if m.get("raw") is not None:
                    oai_msgs.append(m["raw"])
                else:
                    msg: dict[str, Any] = {"role": "assistant", "content": m.get("content") or ""}
                    if m.get("tool_calls"):
                        msg["tool_calls"] = [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.name, "arguments": json.dumps(tc.args)},
                            }
                            for tc in m["tool_calls"]
                        ]
                    oai_msgs.append(msg)
            elif role == "tool":
                oai_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": m["tool_call_id"],
                        "name": m["name"],
                        "content": m["content"],
                    }
                )

        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "messages": oai_msgs,
            "temperature": float(self.model_cfg.get("temperature", 0.0)),
        }
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["parameters"],
                    },
                }
                for t in tools
            ]
            kwargs["tool_choice"] = "auto"

        resp = await self._client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        tool_calls: list[ToolCall] = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            tool_calls.append(ToolCall(id=tc.id, name=tc.function.name, args=args))

        u = getattr(resp, "usage", None)
        usage = Usage(
            input_tokens=int(getattr(u, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(u, "completion_tokens", 0) or 0),
        )
        return AssistantTurn(text=msg.content or "", tool_calls=tool_calls, usage=usage, raw=msg)
