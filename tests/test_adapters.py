"""Offline tests for Gemini, OpenAI-compat, and Anthropic adapters using mocked SDK clients."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from swarmrb.agents import make_client
from swarmrb.tools import tool_schemas


def test_make_client_requires_env_var(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    for prov, env_name in [
        ("gemini", "GEMINI_API_KEY"),
        ("openai", "OPENAI_API_KEY"),
        ("anthropic", "ANTHROPIC_API_KEY"),
    ]:
        with pytest.raises(RuntimeError, match=env_name):
            make_client("m", {"provider": prov, "model_id": "x", "api_key_env": env_name}, "A1", 0)


async def test_gemini_adapter_tool_call_and_replay(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    client = make_client("g", {"provider": "gemini", "model_id": "gemini-test", "api_key_env": "GEMINI_API_KEY",
                               "price_in_per_mtok": 0.1, "price_out_per_mtok": 0.4}, "A1", 0)
    raw_content = SimpleNamespace(
        role="model",
        parts=[SimpleNamespace(text="Checking market", thought=False)],
    )
    fake_resp = SimpleNamespace(
        candidates=[SimpleNamespace(content=raw_content)],
        function_calls=[SimpleNamespace(id="fc-1", name="market_list", args={})],
        usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=20),
    )
    mock_gen = AsyncMock(return_value=fake_resp)
    client._client.aio.models.generate_content = mock_gen

    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "snap"},
    ]
    turn = await client.chat(msgs, tool_schemas(True))
    assert turn.text == "Checking market"
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].name == "market_list"
    assert turn.usage.input_tokens == 100 and turn.usage.output_tokens == 20
    assert client.cost_usd(turn.usage) == pytest.approx(100 * 0.1 / 1e6 + 20 * 0.4 / 1e6)

    # Second call with assistant raw + tool result
    msgs2 = msgs + [
        {"role": "assistant", "content": turn.text, "tool_calls": turn.tool_calls, "raw": turn.raw},
        {"role": "tool", "tool_call_id": "fc-1", "name": "market_list", "content": '{"ok": true}'},
    ]
    await client.chat(msgs2, tool_schemas(True))
    assert mock_gen.await_count == 2


async def test_openai_adapter_tool_call(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    client = make_client("o", {"provider": "openai", "model_id": "gpt-test", "api_key_env": "OPENAI_API_KEY"}, "A1", 0)
    tc = SimpleNamespace(id="call_1", function=SimpleNamespace(name="market_buy", arguments='{"fact_id": "F01"}'))
    msg = SimpleNamespace(content="Buying F01", tool_calls=[tc])
    fake_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=msg)],
        usage=SimpleNamespace(prompt_tokens=150, completion_tokens=30),
    )
    mock_create = AsyncMock(return_value=fake_resp)
    client._client.chat.completions.create = mock_create

    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "snap"},
    ]
    turn = await client.chat(msgs, tool_schemas(False))
    assert turn.text == "Buying F01"
    assert turn.tool_calls[0].name == "market_buy"
    assert turn.tool_calls[0].args == {"fact_id": "F01"}
    assert turn.usage.input_tokens == 150 and turn.usage.output_tokens == 30


async def test_anthropic_adapter_tool_call(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    client = make_client("a", {"provider": "anthropic", "model_id": "claude-test", "api_key_env": "ANTHROPIC_API_KEY"},
                         "A1", 0)
    blocks = [
        SimpleNamespace(type="text", text="Reading board"),
        SimpleNamespace(type="tool_use", id="tu_1", name="board_read", input={}),
    ]
    fake_resp = SimpleNamespace(
        content=blocks,
        usage=SimpleNamespace(input_tokens=200, output_tokens=25),
    )
    mock_create = AsyncMock(return_value=fake_resp)
    client._client.messages.create = mock_create

    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "snap"},
        {"role": "assistant", "content": "Reading board", "tool_calls": [], "raw": blocks},
        {"role": "tool", "tool_call_id": "tu_1", "name": "board_read", "content": '{"ok": true, "posts": []}'},
    ]
    turn = await client.chat(msgs, tool_schemas(True))
    assert turn.text == "Reading board"
    assert turn.tool_calls[0].name == "board_read"
    assert turn.usage.input_tokens == 200 and turn.usage.output_tokens == 25
    sent_msgs = mock_create.call_args.kwargs["messages"]
    assert sent_msgs[-1]["role"] == "user"
    assert sent_msgs[-1]["content"][0]["type"] == "tool_result"
