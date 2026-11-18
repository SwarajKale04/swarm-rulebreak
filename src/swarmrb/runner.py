"""Plan and execute a stage: resumable, async with a concurrency limit, hard cost cap."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from pathlib import Path

from .agents import make_client
from .config import Config
from .episode import CostCapExceeded, CostTracker, EpisodeSpec, run_episode
from .logging_utils import is_finished


def build_plan(cfg: Config, stage: str, n_agents: list[int] | None = None,
               models: list[str] | None = None) -> list[EpisodeSpec]:
    if stage not in cfg.stages:
        raise ValueError(f"unknown stage {stage}; known: {list(cfg.stages)}")
    st = cfg.stages[stage]
    model_keys = models or st.get("models", [])
    if not model_keys:
        raise ValueError(f"stage {stage} has no models configured (config.stages.{stage}.models)")
    ns = n_agents or st["n_agents"]
    specs = []
    # seed-major ordering: a run stopped by the cost cap leaves a balanced design
    for seed_idx in range(int(st["seeds"])):
        for model in model_keys:
            for cond in st["conditions"]:
                for n in ns:
                    for fee in cfg.condition_fees(cond, stage):
                        for framing in st["framings"]:
                            specs.append(EpisodeSpec(stage, cond, model, int(n), framing, float(fee), seed_idx))
    return specs


def stage_dir(cfg: Config, stage: str) -> Path:
    return cfg.results_dir / stage


def episode_path(cfg: Config, spec: EpisodeSpec) -> Path:
    return stage_dir(cfg, spec.stage) / "episodes" / spec.model_key / f"{spec.episode_id}.jsonl"


def uses_api(cfg: Config, specs: list[EpisodeSpec]) -> bool:
    return any(cfg.models[s.model_key]["provider"] != "mock" for s in specs)


@dataclass
class RunSummary:
    planned: int = 0
    skipped_finished: int = 0
    completed: int = 0
    failed: int = 0
    not_started: int = 0
    cost_cap_hit: bool = False
    spent_usd: float = 0.0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    errors: list[str] = field(default_factory=list)


async def run_plan(cfg: Config, specs: list[EpisodeSpec], concurrency: int | None = None,
                   cost_cap_usd: float | None = None, verbose: bool = True) -> RunSummary:
    t0 = time.time()
    summary = RunSummary(planned=len(specs))
    todo = []
    for s in specs:
        if is_finished(episode_path(cfg, s)):
            summary.skipped_finished += 1
        else:
            todo.append(s)
    cost = CostTracker(cost_cap_usd if cost_cap_usd is not None else cfg.raw["run"]["cost_cap_usd"])
    sem = asyncio.Semaphore(concurrency or int(cfg.raw["run"]["concurrency"]))
    stop = asyncio.Event()
    progress_every = max(1, len(todo) // 20)

    async def one(spec: EpisodeSpec) -> None:
        async with sem:
            if stop.is_set():
                summary.not_started += 1
                return
            model_cfg = cfg.models[spec.model_key]

            def factory(agent_id: str, seed: int):
                return make_client(spec.model_key, model_cfg, agent_id, seed)

            try:
                await run_episode(spec, cfg, factory, episode_path(cfg, spec), cost)
                summary.completed += 1
                if verbose and summary.completed % progress_every == 0:
                    print(f"  [{summary.completed}/{len(todo)}] episodes done, spent ${cost.spent_usd:.4f}",
                          flush=True)
            except CostCapExceeded as exc:
                summary.cost_cap_hit = True
                stop.set()
                summary.errors.append(f"{spec.episode_id}: {exc}")
            except Exception as exc:  # noqa: BLE001 - keep going, record the failure
                summary.failed += 1
                summary.errors.append(f"{spec.episode_id}: {type(exc).__name__}: {exc}")
                if verbose:
                    print(f"  episode failed: {spec.episode_id}: {type(exc).__name__}: {exc}", flush=True)

    await asyncio.gather(*(one(s) for s in todo))
    summary.spent_usd = round(cost.spent_usd, 6)
    summary.llm_calls = cost.llm_calls
    summary.input_tokens = cost.input_tokens
    summary.output_tokens = cost.output_tokens
    summary.seconds = round(time.time() - t0, 2)
    return summary
