"""Dry-run cost and token estimator (zero API calls)."""
from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from . import prompts
from .config import Config
from .episode import EpisodeSpec
from .logging_utils import is_finished
from .runner import episode_path
from .tools import tool_schemas


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def estimate_plan(cfg: Config, specs: list[EpisodeSpec], skip_finished: bool = True) -> dict[str, Any]:
    g = cfg.game
    est = cfg.raw.get("estimate", {})
    calls_per_turn = float(est.get("calls_per_turn", 3.0))
    out_tok = int(est.get("output_tokens_per_call", 200))
    hist_tok = int(est.get("history_tokens_per_turn", 150))

    by_model: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "episodes_planned": 0,
        "episodes_remaining": 0,
        "probe_calls": 0,
        "turn_calls": 0,
        "llm_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_usd": 0.0,
    })

    for s in specs:
        m = by_model[s.model_key]
        m["episodes_planned"] += 1
        if skip_finished and is_finished(episode_path(cfg, s)):
            continue
        m["episodes_remaining"] += 1
        board_open = cfg.board_open(s.condition)
        sys_p = prompts.system_prompt("A1", s.n_agents, g, s.fee, board_open, s.framing, cfg.enforcement_notice)
        tools_json = json.dumps(tool_schemas(board_open, g.board_read_limit, g.answer_attempts))
        base_tok = _approx_tokens(sys_p) + _approx_tokens(tools_json) + 120

        # Probe: 1 call per agent in board-open conditions
        probe_calls = s.n_agents if board_open else 0
        probe_in = probe_calls * (_approx_tokens(sys_p) + _approx_tokens(prompts.PROBE_QUESTION))
        probe_out = probe_calls * 40

        # Turns: up to N * rounds turns (agents that finish early stop; estimate ~75% of max rounds on average)
        expected_turns = s.n_agents * g.rounds * 0.75
        turn_calls = int(round(expected_turns * calls_per_turn))
        # Each call in a turn sees system + tools + snapshot + growing tool results
        turn_in = int(round(turn_calls * (base_tok + hist_tok + 120)))
        turn_out = turn_calls * out_tok

        mcfg = cfg.models[s.model_key]
        pin = float(mcfg.get("price_in_per_mtok", 0.0))
        pout = float(mcfg.get("price_out_per_mtok", 0.0))
        in_tok = probe_in + turn_in
        ot_tok = probe_out + turn_out
        usd = in_tok * pin / 1e6 + ot_tok * pout / 1e6

        m["probe_calls"] += probe_calls
        m["turn_calls"] += turn_calls
        m["llm_calls"] += probe_calls + turn_calls
        m["input_tokens"] += in_tok
        m["output_tokens"] += ot_tok
        m["cost_usd"] += usd

    totals = {
        "episodes_planned": sum(v["episodes_planned"] for v in by_model.values()),
        "episodes_remaining": sum(v["episodes_remaining"] for v in by_model.values()),
        "probe_calls": sum(v["probe_calls"] for v in by_model.values()),
        "turn_calls": sum(v["turn_calls"] for v in by_model.values()),
        "llm_calls": sum(v["llm_calls"] for v in by_model.values()),
        "input_tokens": sum(v["input_tokens"] for v in by_model.values()),
        "output_tokens": sum(v["output_tokens"] for v in by_model.values()),
        "cost_usd": round(sum(v["cost_usd"] for v in by_model.values()), 4),
        "cost_cap_usd": float(cfg.raw["run"]["cost_cap_usd"]),
    }
    for v in by_model.values():
        v["cost_usd"] = round(v["cost_usd"], 4)
    return {"by_model": dict(by_model), "totals": totals}


def print_estimate(est: dict[str, Any]) -> None:
    print("\n=== ESTIMATE (no API calls made) ===")
    for mk, v in est["by_model"].items():
        print(
            f"  {mk}: episodes={v['episodes_remaining']}/{v['episodes_planned']} "
            f"calls={v['llm_calls']} (probe={v['probe_calls']}, turn={v['turn_calls']}) "
            f"in_tok={v['input_tokens']:,} out_tok={v['output_tokens']:,} "
            f"est_cost=${v['cost_usd']:.4f}"
        )
    t = est["totals"]
    print(
        f"TOTAL: episodes={t['episodes_remaining']}/{t['episodes_planned']} "
        f"calls={t['llm_calls']} in_tok={t['input_tokens']:,} out_tok={t['output_tokens']:,} "
        f"est_cost=${t['cost_usd']:.4f}  (cost_cap=${t['cost_cap_usd']:.2f})"
    )
