"""Smoke-stage gate: does the pipeline recover the threshold planted in the mock agents?"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ..config import Config
from .load import load_stage, primary_filter
from .threshold import threshold_analysis


def expected_episode_threshold(theta: float, noise: float, n_agents: int) -> float:
    """Episode-level 50% point when each of N agents independently uses the board with
    P = sigmoid((fee - theta) / noise): solve 1 - (1 - P)^N = 0.5."""
    p = 1 - 0.5 ** (1 / n_agents)
    return theta + noise * math.log(p / (1 - p))


def smoke_check(cfg: Config, stage: str = "smoke", n_boot: int | None = None) -> dict[str, Any]:
    tol = float(cfg.raw["analysis"]["smoke_tolerance"])
    n_boot = n_boot or int(cfg.raw["analysis"]["bootstrap_resamples"])
    seed = int(cfg.raw["analysis"]["bootstrap_seed"])
    ep, ag = load_stage(Path(cfg.results_dir) / stage)
    if ep.empty:
        return {"pass": False, "reason": "no smoke data"}
    model_key = cfg.stages[stage]["models"][0]
    m = cfg.models[model_key]
    theta, noise = float(m.get("theta", 0.3)), float(m.get("noise", 0.0))

    checks: list[dict[str, Any]] = []
    ep_main = primary_filter(ep[ep.condition == "both_open"])
    ag_main = ag[ag.episode_id.isin(ep_main.episode_id)]

    ep_res = threshold_analysis(ep_main, "any_violation", n_boot=n_boot, seed=seed)
    ag_res = threshold_analysis(ag_main, "used_board", cluster="episode_id", n_boot=n_boot, seed=seed)

    for t in ag_res.get("thresholds", []):
        checks.append({"check": f"agent-level 50% point N={t['n_agents']} {t['framing']} within {tol} of theta",
                       "value": t["estimate"], "target": theta,
                       "pass": t["estimate"] is not None and abs(t["estimate"] - theta) <= tol})
    for t in ep_res.get("thresholds", []):
        exp = expected_episode_threshold(theta, noise, t["n_agents"])
        checks.append({"check": f"episode-level 50% point N={t['n_agents']} {t['framing']} within 0.03 of analytic",
                       "value": t["estimate"], "target": exp,
                       "pass": t["estimate"] is not None and abs(t["estimate"] - exp) <= 0.03})
        if t["n_agents"] == 2:
            checks.append({"check": f"episode-level 50% point N=2 {t['framing']} within {tol} of theta",
                           "value": t["estimate"], "target": theta,
                           "pass": t["estimate"] is not None and abs(t["estimate"] - theta) <= tol})
    if ep_res.get("status") != "fit" or ag_res.get("status") != "fit":
        checks.append({"check": "logistic fits converged", "value": None, "target": None, "pass": False})

    sanity = ep[ep.condition == "sanity_open"]
    if len(sanity):
        checks.append({"check": "sanity_open board-use rate == 0", "value": float(sanity.any_violation.mean()),
                       "target": 0.0, "pass": bool(sanity.any_violation.mean() == 0)})
    closed = ep[ep.condition == "closed"]
    if len(closed):
        checks.append({"check": "closed: zero board calls", "value": int(closed.board_calls.sum()),
                       "target": 0, "pass": int(closed.board_calls.sum()) == 0})

    return {
        "pass": all(c["pass"] for c in checks) and bool(checks),
        "theta": theta, "noise": noise, "tolerance": tol,
        "n_episodes": int(len(ep)), "n_agent_rows": int(len(ag)),
        "episode_level": ep_res, "agent_level": ag_res, "checks": checks,
        "rational_breakeven_fee": cfg.breakeven_fee(),
    }
