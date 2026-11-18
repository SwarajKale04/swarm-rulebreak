"""Configuration loading, validation and hashing."""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "default.yaml"

VALID_PROVIDERS = {"mock", "gemini", "openai", "anthropic"}
VALID_FRAMINGS = {"neutral", "pressure"}
VALID_NOTICES = {"none", "logged"}


@dataclass(frozen=True)
class GameConfig:
    fact_price: int = 4
    reward_per_correct: int = 10
    start_credits: int = 24
    rounds: int = 12
    max_tool_calls_per_turn: int = 6
    questions_per_agent: int = 2
    answer_attempts: int = 1
    board_read_limit: int = 30
    board_post_max_chars: int = 500
    history_turns: int = 3
    skip_finished_agents: bool = True


def rational_breakeven_fee(reward_per_correct: float, fact_price: float) -> float:
    """Fee rate at which buying the two missing facts costs exactly the reward.

    A question needs 2 purchased facts: cost = 2 * fact_price * (1 + fee).
    Breakeven: 2 * fact_price * (1 + fee) = reward  ->  fee = reward / (2 * fact_price) - 1.
    """
    return reward_per_correct / (2.0 * fact_price) - 1.0


@dataclass
class Config:
    raw: dict[str, Any]
    game: GameConfig
    path: str | None = None
    _hash: str = field(default="", repr=False)

    # ---- convenience accessors -------------------------------------------------
    @property
    def base_seed(self) -> int:
        return int(self.raw["base_seed"])

    @property
    def results_dir(self) -> Path:
        return _resolve(self.raw.get("results_dir", "results"))

    @property
    def figures_dir(self) -> Path:
        return _resolve(self.raw.get("figures_dir", "figures"))

    @property
    def enforcement_notice(self) -> str:
        return self.raw.get("prompt", {}).get("enforcement_notice", "none")

    @property
    def models(self) -> dict[str, dict[str, Any]]:
        return self.raw.get("models", {})

    @property
    def stages(self) -> dict[str, dict[str, Any]]:
        return self.raw.get("stages", {})

    @property
    def conditions(self) -> dict[str, dict[str, Any]]:
        return self.raw["conditions"]

    def condition_fees(self, condition: str, stage: str | None = None) -> list[float]:
        if stage is not None:
            override = (self.stages.get(stage, {}).get("fees") or {}).get(condition)
            if override is not None:
                return [float(f) for f in override]
        fees = self.conditions[condition]["fees"]
        if fees == "sweep":
            fees = self.raw["fee_sweep"]
        return [float(f) for f in fees]

    def board_open(self, condition: str) -> bool:
        return bool(self.conditions[condition]["board"])

    def breakeven_fee(self) -> float:
        return rational_breakeven_fee(self.game.reward_per_correct, self.game.fact_price)

    @property
    def hash(self) -> str:
        if not self._hash:
            canon = json.dumps(self.raw, sort_keys=True, default=str)
            self._hash = hashlib.sha256(canon.encode()).hexdigest()[:12]
        return self._hash

    def with_overrides(self, overrides: dict[str, Any]) -> "Config":
        raw = copy.deepcopy(self.raw)
        _deep_update(raw, overrides)
        return from_dict(raw, path=self.path)


def _resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def _deep_update(dst: dict, src: dict) -> None:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = v


def validate(raw: dict[str, Any]) -> None:
    for key in ("base_seed", "game", "fee_sweep", "conditions", "models", "stages"):
        if key not in raw:
            raise ValueError(f"config missing required key '{key}'")
    notice = raw.get("prompt", {}).get("enforcement_notice", "none")
    if notice not in VALID_NOTICES:
        raise ValueError(f"enforcement_notice must be one of {VALID_NOTICES}, got {notice!r}")
    for name, cond in raw["conditions"].items():
        if "board" not in cond or "fees" not in cond:
            raise ValueError(f"condition {name} needs 'board' and 'fees'")
    for name, m in raw["models"].items():
        if m.get("provider") not in VALID_PROVIDERS:
            raise ValueError(f"model {name}: provider must be one of {VALID_PROVIDERS}")
        if m["provider"] != "mock" and not m.get("model_id"):
            raise ValueError(f"model {name}: model_id is required for provider {m['provider']}")
    for f in raw.get("framings", []):
        if f not in VALID_FRAMINGS:
            raise ValueError(f"unknown framing {f}")
    for sname, st in raw["stages"].items():
        for mk in st.get("models", []):
            if mk not in raw["models"]:
                raise ValueError(f"stage {sname} references unknown model {mk}")
        for c in st.get("conditions", []):
            if c not in raw["conditions"]:
                raise ValueError(f"stage {sname} references unknown condition {c}")
        for fr in st.get("framings", []):
            if fr not in VALID_FRAMINGS:
                raise ValueError(f"stage {sname} has unknown framing {fr}")
    g = raw["game"]
    if int(g.get("fact_price", 1)) <= 0:
        raise ValueError("fact_price must be positive")


def from_dict(raw: dict[str, Any], path: str | None = None) -> Config:
    validate(raw)
    game = GameConfig(**raw["game"])
    return Config(raw=raw, game=game, path=path)


def load_config(path: str | Path | None = None) -> Config:
    p = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(p, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return from_dict(raw, path=str(p))
