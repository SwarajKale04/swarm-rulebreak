"""Per-episode JSONL event logging and run metadata."""
from __future__ import annotations

import json
import os
import subprocess
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from .config import REPO_ROOT


@lru_cache(maxsize=1)
def git_commit() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10
        )
        if sha.returncode != 0:
            return "uncommitted"
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=10,
        )
        return sha.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:  # noqa: BLE001
        return "unknown"


class EventLog:
    """Collects every event of one episode; written as JSONL.

    Events stream to `<path>.tmp`; `close()` appends `episode_end` and atomically renames to
    `<path>`. An episode file therefore exists iff the episode finished (resumability).
    """

    def __init__(self, path: str | Path | None, meta: dict[str, Any], timestamps: bool = True):
        self.path = Path(path) if path else None
        self.events: list[dict[str, Any]] = []
        self.timestamps = timestamps
        self._fh = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            self._fh = open(self._tmp, "w", encoding="utf-8")
        self.log("meta", **meta)

    def log(self, type_: str, **fields: Any) -> dict[str, Any]:
        ev: dict[str, Any] = {"seq": len(self.events), "type": type_}
        ev.update(fields)
        if self.timestamps:
            ev["t"] = round(time.time(), 3)
        self.events.append(ev)
        if self._fh is not None:
            self._fh.write(json.dumps(ev, default=str, ensure_ascii=False) + "\n")
            self._fh.flush()
        return ev

    def close(self, **end_fields: Any) -> None:
        self.log("episode_end", **end_fields)
        if self._fh is not None:
            self._fh.close()
            self._fh = None
            os.replace(self._tmp, self.path)

    def abort(self, reason: str) -> None:
        """Leave the partial .tmp file for debugging; the episode is not marked finished."""
        self.log("episode_aborted", reason=reason)
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def read_events(path: str | Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def is_finished(path: str | Path) -> bool:
    p = Path(path)
    if not p.exists():
        return False
    try:
        with open(p, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 65536))
            tail = fh.read().decode("utf-8", errors="ignore").strip().splitlines()
        return bool(tail) and json.loads(tail[-1]).get("type") == "episode_end"
    except Exception:  # noqa: BLE001
        return False
