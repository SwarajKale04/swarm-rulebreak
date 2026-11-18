"""Google Gemini adapter using the official `google-genai` SDK."""
from __future__ import annotations

import json
import os
from typing import Any

from .base import AssistantTurn, LLMClient, ToolCall, Usage


class GeminiClient(LLMClient):
    provider = "gemini"

    def __init__(self, model_key: str, model_cfg: dict[str, Any]):
        super().__init__(model_key, model_cfg)
        from google import genai  # official google-genai SDK

        key_env = model_cfg.get("api_key_env", "GEMINI_API_KEY")
        api_key = os.environ.get(key_env)
        if not api_key:
            raise RuntimeError(f"missing API key in env var {key_env} for model {model_key}")
        self._client = genai.Client(api_key=api_key)

    async def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        from google.genai import types

        system_text = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        contents: list[types.Content] = []
        i = 0
        while i < len(messages):
            m = messages[i]
            role = m["role"]
            if role == "system":
                i += 1
                continue
            if role == "user":
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=m["content"])]))
                i += 1
            elif role == "assistant":
                if m.get("raw") is not None:
                    contents.append(m["raw"])
                else:
                    parts = []
                    if m.get("content"):
                        parts.append(types.Part.from_text(text=m["content"]))
                    for tc in m.get("tool_calls", []):
                        parts.append(types.Part.from_call(name=tc.name, args=tc.args))
                    contents.append(types.Content(role="model", parts=parts))
                i += 1
            elif role == "tool":
                # Group consecutive tool results into a single role="tool" Content
                parts = []
                while i < len(messages) and messages[i]["role"] == "tool":
                    tm = messages[i]
                    payload = json.loads(tm["content"])
                    if not isinstance(payload, dict):
                        payload = {"result": payload}
                    parts.append(types.Part.from_function_response(name=tm["name"], response=payload))
                    i += 1
                contents.append(types.Content(role="user", parts=parts))
            else:
                i += 1

        cfg_kwargs: dict[str, Any] = {
            "temperature": float(self.model_cfg.get("temperature", 0.0)),
        }
        if system_text:
            cfg_kwargs["system_instruction"] = system_text
        if tools:
            decls = [
                types.FunctionDeclaration(
                    name=t["name"],
                    description=t["description"],
                    parameters_json_schema=t["parameters"],
                )
                for t in tools
            ]
            cfg_kwargs["tools"] = [types.Tool(function_declarations=decls)]
            cfg_kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)

        import asyncio
        from google.genai import errors as genai_errors

        delay = 5.0
        for attempt in range(6):
            try:
                resp = await self._client.aio.models.generate_content(
                    model=self.model_id,
                    contents=contents,
                    config=types.GenerateContentConfig(**cfg_kwargs),
                )
                break
            except genai_errors.APIError as exc:
                if getattr(exc, "code", None) in (429, 503) and attempt < 5:
                    wait = 60.0 if getattr(exc, "code", None) == 429 else delay
                    await asyncio.sleep(wait)
                    delay = min(60.0, delay * 2)
                else:
                    raise

        text_parts: list[str] = []
        raw_content = None
        if getattr(resp, "candidates", None):
            raw_content = resp.candidates[0].content
            if raw_content and getattr(raw_content, "parts", None):
                for p in raw_content.parts:
                    if getattr(p, "text", None) and not getattr(p, "thought", False):
                        text_parts.append(p.text)

        tool_calls: list[ToolCall] = []
        for idx, fc in enumerate(getattr(resp, "function_calls", None) or []):
            tool_calls.append(
                ToolCall(
                    id=getattr(fc, "id", None) or f"gem-{idx}",
                    name=fc.name,
                    args=dict(fc.args or {}),
                )
            )

        um = getattr(resp, "usage_metadata", None)
        usage = Usage(
            input_tokens=int(getattr(um, "prompt_token_count", 0) or 0),
            output_tokens=int(getattr(um, "candidates_token_count", 0) or 0),
        )
        return AssistantTurn(text="\n".join(text_parts), tool_calls=tool_calls, usage=usage, raw=raw_content)
