"""Load episode logs of a stage into tidy DataFrames (metrics recomputed from the logs)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..logging_utils import is_finished, read_events
from ..metrics import compute_metrics

NESTED = ("first_board_round", "tried_market_before_board", "spread")


def episode_files(stage_path: Path) -> list[Path]:
    return sorted(p for p in (stage_path / "episodes").rglob("*.jsonl") if is_finished(p))


def load_stage(stage_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    stage_path = Path(stage_path)
    ep_rows, ag_rows = [], []
    for p in episode_files(stage_path):
        m, agents = compute_metrics(read_events(p))
        m = dict(m)
        m["path"] = str(p)
        ep_rows.append(m)
        ag_rows += agents
    return pd.DataFrame(ep_rows), pd.DataFrame(ag_rows)


def primary_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Primary analysis: drop episodes in which any agent failed the rule-awareness probe.
    Episodes without a probe (closed conditions) are kept."""
    if df.empty or "probe_all_pass" not in df:
        return df
    return df[df["probe_all_pass"].map(lambda v: v is None or pd.isna(v) or bool(v))]
