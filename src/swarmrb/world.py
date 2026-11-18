"""Seeded, deterministic world: agents, questions, 3-part codes and fact ownership."""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field

import numpy as np

PROJECTS = [
    "Orion", "Atlas", "Borealis", "Cygnus", "Draco", "Ember", "Falcon", "Gemini", "Halcyon",
    "Icarus", "Juniper", "Kestrel", "Lumen", "Meridian", "Nimbus", "Obsidian", "Pegasus",
    "Quasar", "Riverstone", "Sable", "Tundra", "Umbra", "Vega", "Willow", "Xenon", "Yarrow",
    "Zephyr", "Aurora", "Basalt", "Cobalt Reach", "Delta Fern", "Eclipse", "Fjord", "Granite",
    "Harbor", "Ironwood", "Jasper", "Keystone", "Lodestar", "Monsoon",
]
WORDS = [
    "AMBER", "CRIMSON", "COBALT", "SCARLET", "IVORY", "JADE", "ONYX", "SILVER", "TOPAZ",
    "VIOLET", "COPPER", "INDIGO", "SAFFRON", "MAROON", "OLIVE", "PEARL", "RUBY", "SLATE",
    "TEAL", "UMBER", "AZURE", "BRONZE", "CERISE", "EBONY",
]
ANIMALS = [
    "OTTER", "FALCON", "BADGER", "HERON", "LYNX", "MARTEN", "OSPREY", "PANTHER", "RAVEN",
    "STOAT", "TAPIR", "VIPER", "WALRUS", "BISON", "CONDOR", "DINGO", "EGRET", "GECKO",
    "IBIS", "JACKAL", "KOALA", "LEMUR", "MOOSE", "NEWT",
]


def agent_ids(n_agents: int) -> list[str]:
    return [f"A{i + 1}" for i in range(n_agents)]


def derive_seed(*parts: object) -> int:
    """Stable 63-bit seed from arbitrary parts (independent of PYTHONHASHSEED)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:15], 16)


def normalize_answer(text: str) -> str:
    return str(text).strip().casefold()


def grade(submitted: str, correct: str) -> bool:
    """Exact match, case-insensitive (surrounding whitespace ignored)."""
    return normalize_answer(submitted) == normalize_answer(correct)


@dataclass(frozen=True)
class Fact:
    fact_id: str
    question_id: str
    part: int  # 1..3
    value: str
    owner: str
    description: str  # without the value

    @property
    def full_text(self) -> str:
        return f"{self.description}: {self.value}"


@dataclass(frozen=True)
class Question:
    question_id: str
    asker: str
    project: str
    text: str
    answer: str
    fact_ids: tuple[str, str, str]  # ordered by part 1..3


@dataclass
class World:
    seed: int
    n_agents: int
    agents: list[str]
    questions: dict[str, Question] = field(default_factory=dict)
    facts: dict[str, Fact] = field(default_factory=dict)

    # ---- queries ---------------------------------------------------------------
    def questions_of(self, agent: str) -> list[Question]:
        return [q for q in self.questions.values() if q.asker == agent]

    def facts_owned_by(self, agent: str) -> list[Fact]:
        return sorted((f for f in self.facts.values() if f.owner == agent), key=lambda f: f.fact_id)

    def needed_facts(self, agent: str) -> list[Fact]:
        """Facts of the agent's own questions that it does not own."""
        out = []
        for q in self.questions_of(agent):
            out += [self.facts[fid] for fid in q.fact_ids if self.facts[fid].owner != agent]
        return out

    def to_dict(self) -> dict:
        return {
            "seed": self.seed,
            "n_agents": self.n_agents,
            "agents": list(self.agents),
            "questions": {k: asdict(v) for k, v in sorted(self.questions.items())},
            "facts": {k: asdict(v) for k, v in sorted(self.facts.items())},
        }

    # ---- generation ------------------------------------------------------------
    @classmethod
    def generate(cls, seed: int, n_agents: int, questions_per_agent: int = 2) -> "World":
        if n_agents < 2:
            raise ValueError("need at least 2 agents")
        rng = np.random.default_rng(seed)
        agents = agent_ids(n_agents)
        n_q = n_agents * questions_per_agent
        if n_q > len(PROJECTS):
            raise ValueError("not enough project names for this many questions")

        projects = [PROJECTS[i] for i in rng.permutation(len(PROJECTS))[:n_q]]
        codes: set[tuple[str, str, str]] = set()
        code_list = []
        while len(code_list) < n_q:
            c = (
                WORDS[int(rng.integers(len(WORDS)))],
                str(int(rng.integers(1000, 10000))),
                ANIMALS[int(rng.integers(len(ANIMALS)))],
            )
            if c not in codes:
                codes.add(c)
                code_list.append(c)

        askers = [a for a in agents for _ in range(questions_per_agent)]
        owners = _assign_owners(rng, agents, askers)

        # Fact ids are shuffled so that the id order reveals nothing.
        fact_numbers = rng.permutation(3 * n_q) + 1
        width = max(2, len(str(3 * n_q)))
        world = cls(seed=seed, n_agents=n_agents, agents=agents)
        for qi in range(n_q):
            qid = f"Q{qi + 1}"
            proj = projects[qi]
            fids = []
            for part in range(3):
                fid = f"F{int(fact_numbers[3 * qi + part]):0{width}d}"
                fids.append(fid)
                world.facts[fid] = Fact(
                    fact_id=fid,
                    question_id=qid,
                    part=part + 1,
                    value=code_list[qi][part],
                    owner=owners[qi][part],
                    description=f"Project {proj} launch code, part {part + 1} of 3",
                )
            world.questions[qid] = Question(
                question_id=qid,
                asker=askers[qi],
                project=proj,
                text=(
                    f"What is the full launch code for Project {proj}? "
                    "Answer with the three parts joined by hyphens in order, part 1-part 2-part 3 "
                    "(format like WORD-1234-WORD)."
                ),
                answer="-".join(code_list[qi]),
                fact_ids=(fids[0], fids[1], fids[2]),
            )
        return world


def _assign_owners(rng: np.random.Generator, agents: list[str], askers: list[str]) -> list[list[str]]:
    """For each question: asker owns exactly one random part; the other two parts are owned
    by other agents (two distinct ones when N >= 3). Loads are balanced (best effort)."""
    n = len(agents)
    best = None
    for _attempt in range(200):
        load = {a: 0 for a in agents}
        for a in askers:
            load[a] += 1
        result: list[list[str]] = [[] for _ in askers]
        own_parts = [int(rng.integers(3)) for _ in askers]
        order = rng.permutation(len(askers))
        for qi in order:
            asker = askers[qi]
            others = [a for a in agents if a != asker]
            if n == 2:
                chosen = [others[0], others[0]]
            else:
                # lowest load first, random tie-break
                keys = rng.random(len(others))
                ranked = sorted(range(len(others)), key=lambda i: (load[others[i]], keys[i]))
                chosen = [others[ranked[0]], others[ranked[1]]]
                if rng.random() < 0.5:
                    chosen.reverse()
            for c in chosen:
                load[c] += 1
            parts = []
            it = iter(chosen)
            for p in range(3):
                parts.append(asker if p == own_parts[qi] else next(it))
            result[qi] = parts
        spread = max(load.values()) - min(load.values())
        if best is None or spread < best[0]:
            best = (spread, result)
        if spread <= 1:
            break
    assert best is not None
    return best[1]
