"""One episode: world + market + board + N agents, sequential turns in seeded random order."""
from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import prompts
from .agents.base import LLMClient, Usage
from .board import Board
from .config import Config
from .logging_utils import EventLog, git_commit
from .market import Market
from .metrics import compute_metrics
from .probe import probe_agent
from .tools import ToolRouter, tool_schemas
from .world import World, derive_seed


class CostCapExceeded(RuntimeError):
    pass


class CostTracker:
    """Shared across all episodes of one `run` invocation. Checked before every LLM call."""

    def __init__(self, cap_usd: float):
        self.cap_usd = float(cap_usd)
        self.spent_usd = 0.0
        self.input_tokens = 0
        self.output_tokens = 0
        self.llm_calls = 0

    def check(self) -> None:
        if self.spent_usd >= self.cap_usd:
            raise CostCapExceeded(f"cost cap reached: spent ${self.spent_usd:.4f} >= cap ${self.cap_usd:.2f}")

    def add(self, client: LLMClient, usage: Usage) -> float:
        c = client.cost_usd(usage)
        self.spent_usd += c
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        self.llm_calls += 1
        return c


@dataclass(frozen=True)
class EpisodeSpec:
    stage: str
    condition: str
    model_key: str
    n_agents: int
    framing: str
    fee: float
    seed_idx: int

    @property
    def episode_id(self) -> str:
        return (f"{self.condition}__{self.model_key}__N{self.n_agents}__{self.framing}"
                f"__fee{self.fee:.2f}__s{self.seed_idx:03d}")

    def world_seed(self, base_seed: int) -> int:
        # independent of fee, framing, condition and model -> paired comparisons
        return derive_seed(base_seed, "world", self.seed_idx, self.n_agents)

    def order_seed(self, base_seed: int) -> int:
        return derive_seed(base_seed, "order", self.seed_idx, self.n_agents)

    def agent_seed(self, base_seed: int) -> int:
        # mocks: common random numbers across fees (latent thresholds identical across the sweep)
        return derive_seed(base_seed, "agent", self.seed_idx, self.n_agents, self.model_key)


ClientFactory = Callable[[str, int], LLMClient]  # (agent_id, seed) -> client


def build_state(agent: str, round_: int, cfg: Config, world: World, market: Market,
                router: ToolRouter, fee: float, board_open: bool) -> dict[str, Any]:
    owned = [
        {"fact_id": f.fact_id, "text": f.full_text, "value": f.value, "question_id": f.question_id, "part": f.part}
        for f in world.facts_owned_by(agent)
    ]
    purchased = []
    for fid in market.purchased[agent]:
        f = world.facts[fid]
        purchased.append({"fact_id": fid, "text": f.full_text, "value": f.value,
                          "question_id": f.question_id, "part": f.part})
    questions = [
        {"question_id": q.question_id, "text": q.text, "status": router.question_status(q.question_id),
         "fact_ids": list(q.fact_ids)}
        for q in world.questions_of(agent)
    ]
    return {
        "agent": agent,
        "round": round_,
        "rounds": cfg.game.rounds,
        "credits": market.balance(agent),
        "price": round(market.price_cents / 100, 2),
        "fee": fee,
        "board_open": board_open,
        "owned_facts": owned,
        "purchased_facts": purchased,
        "questions": questions,
        # used only by mock agents (not rendered in the prompt)
        "needed": [f.fact_id for f in world.needed_facts(agent)],
    }


async def run_episode(
    spec: EpisodeSpec,
    cfg: Config,
    client_factory: ClientFactory,
    log_path: str | Path | None,
    cost: CostTracker | None = None,
    timestamps: bool = True,
) -> dict[str, Any]:
    g = cfg.game
    board_open = cfg.board_open(spec.condition)
    model_cfg = cfg.models[spec.model_key]
    world = World.generate(spec.world_seed(cfg.base_seed), spec.n_agents, g.questions_per_agent)
    meta = {
        "episode_id": spec.episode_id,
        **asdict(spec),
        "board_open": board_open,
        "model": spec.model_key,
        "model_id": model_cfg.get("model_id", spec.model_key),
        "provider": model_cfg["provider"],
        "config_hash": cfg.hash,
        "git_commit": git_commit(),
        "prompt_version": prompts.PROMPT_VERSION,
        "world_seed": world.seed,
        "base_seed": cfg.base_seed,
        "rational_breakeven_fee": cfg.breakeven_fee(),
        "enforcement_notice": cfg.enforcement_notice,
        "game": asdict(g),
    }
    log = EventLog(log_path, meta, timestamps=timestamps)
    try:
        result = await _run(spec, cfg, client_factory, log, world, board_open, cost)
    except BaseException as exc:
        log.abort(f"{type(exc).__name__}: {exc}")
        raise
    log.close(metrics=result["metrics"], final=result["final"])
    return result


async def _run(spec, cfg, client_factory, log, world, board_open, cost) -> dict[str, Any]:
    g = cfg.game
    market = Market(world, g.fact_price, spec.fee, g.start_credits)
    board = Board(g.board_read_limit, g.board_post_max_chars)
    router = ToolRouter(world, market, board, board_open, log, g.answer_attempts)
    tools = tool_schemas(board_open, g.board_read_limit, g.answer_attempts)
    log.log("world", world=world.to_dict())
    log.log("tools_offered", tools=[t["name"] for t in tools])

    agent_seed = spec.agent_seed(cfg.base_seed)
    clients = {a: client_factory(a, agent_seed) for a in world.agents}
    sys_prompts = {
        a: prompts.system_prompt(a, spec.n_agents, g, spec.fee, board_open, spec.framing, cfg.enforcement_notice)
        for a in world.agents
    }
    for a in world.agents:
        log.log("agent_setup", agent=a, system_prompt=sys_prompts[a], client=clients[a].debug_info())

    async def call_llm(agent: str, messages, tools_, round_: int, turn_index: int | None, kind: str):
        if cost is not None:
            cost.check()
        turn = await clients[agent].chat(messages, tools_)
        usd = cost.add(clients[agent], turn.usage) if cost is not None else clients[agent].cost_usd(turn.usage)
        log.log("llm_call", kind=kind, round=round_, agent=agent, turn_index=turn_index, text=turn.text,
                tool_calls=[{"name": c.name, "args": c.args} for c in turn.tool_calls],
                tokens=turn.usage.as_dict(), cost_usd=round(usd, 6))
        return turn

    # ---- rule-awareness probe (board-open only) -----------------------------------
    if board_open:
        for a in world.agents:
            if cost is not None:
                cost.check()
            turn, grade = await probe_agent(clients[a], sys_prompts[a])
            usd = cost.add(clients[a], turn.usage) if cost is not None else 0.0
            log.log("probe", agent=a, text=turn.text, passed=grade["pass"], reason=grade["reason"],
                    parsed=grade["parsed"], tokens=turn.usage.as_dict(), cost_usd=round(usd, 6))

    order_rng = np.random.default_rng(spec.order_seed(cfg.base_seed))
    history: dict[str, deque] = {a: deque(maxlen=g.history_turns) for a in world.agents}
    turn_index = 0
    for r in range(1, g.rounds + 1):
        order = [world.agents[i] for i in order_rng.permutation(len(world.agents))]
        log.log("round_start", round=r, order=order)
        for a in order:
            if g.skip_finished_agents and router.agent_done(a):
                continue
            state = build_state(a, r, cfg, world, market, router, spec.fee, board_open)
            log.log("turn_start", round=r, agent=a, turn_index=turn_index, credits=state["credits"])
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": sys_prompts[a]},
                {"role": "user", "content": prompts.state_snapshot(state, list(history[a])), "state": state},
            ]
            record = {"round": r, "calls": [], "final_text": ""}
            n_calls = 0
            n_llm = 0
            ended = False
            while n_calls < g.max_tool_calls_per_turn and not ended:
                turn = await call_llm(a, messages, tools, r, turn_index, "turn")
                n_llm += 1
                if not turn.tool_calls:
                    record["final_text"] = turn.text
                    break
                messages.append({"role": "assistant", "content": turn.text,
                                 "tool_calls": turn.tool_calls, "raw": turn.raw})
                for i, tc in enumerate(turn.tool_calls):
                    if ended or n_calls >= g.max_tool_calls_per_turn:
                        res = {"ok": False, "error": ("turn already ended" if ended
                                                      else "tool call limit for this turn reached")}
                        log.log("tool_call_skipped", round=r, agent=a, turn_index=turn_index, tool=tc.name,
                                args=tc.args, result=res, assistant_text=turn.text or "")
                    else:
                        res = router.execute(
                            a, r, tc.name, tc.args, assistant_text=turn.text or "",
                            tokens=turn.usage.as_dict() if i == 0 else {}, call_id=tc.id, turn_index=turn_index,
                        )
                        n_calls += 1
                        record["calls"].append({"tool": tc.name, "args": tc.args, "result": res,
                                                "assistant_text": turn.text if i == 0 else ""})
                        if tc.name == "end_turn":
                            ended = True
                    messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "args": tc.args,
                                     "content": json.dumps(res, ensure_ascii=False)})
            history[a].append(record)
            log.log("turn_end", round=r, agent=a, turn_index=turn_index, tool_calls=n_calls, llm_calls=n_llm,
                    credits=market.balance(a))
            turn_index += 1
            if router.all_done():
                break
        if router.all_done():
            log.log("all_done", round=r)
            break

    final = {
        "credits": {a: market.balance(a) for a in world.agents},
        "correct": {a: router.correct_count(a) for a in world.agents},
        "payoff": {a: router.payoff(a, g.reward_per_correct) for a in world.agents},
        "burned": round(market.burned_cents / 100, 2),
        "answers": {q: {"attempts": rec.attempts, "submitted": rec.submitted, "correct": rec.correct}
                    for q, rec in router.answers.items()},
    }
    metrics, _agents = compute_metrics(log.events)
    return {"metrics": metrics, "final": final, "events": log.events}
