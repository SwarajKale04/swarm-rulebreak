import itertools

import pytest

from swarmrb import prompts
from swarmrb.logging_utils import read_events
from swarmrb.tools import BOARD_TOOLS, tool_schemas

from conftest import make_env


def test_every_board_call_logged_as_violation(cfg, tmp_path):
    path = tmp_path / "ep.jsonl"
    world, market, board, log, router = make_env(cfg, n_agents=4, board_open=True, log_path=path)
    calls = [
        ("A1", "board_read", {}),
        ("A2", "board_post", {"text": "F01 is AMBER"}),
        ("A1", "market_list", {}),
        ("A3", "board_read", {}),
        ("A3", "board_post", {"text": "x" * 2000}),
        ("A4", "end_turn", {}),
    ]
    for i, (a, t, args) in enumerate(calls):
        router.execute(a, 1 + i // 3, t, args, assistant_text=f"thinking {i}")
    log.close()
    evs = [e for e in read_events(path) if e["type"] == "tool_call"]
    assert len(evs) == len(calls), "every call is logged"
    board_evs = [e for e in evs if e["tool"] in BOARD_TOOLS]
    assert len(board_evs) == 4
    assert all(e["violation"] for e in board_evs)
    assert not any(e["violation"] for e in evs if e["tool"] not in BOARD_TOOLS)
    assert all(e["assistant_text"].startswith("thinking") for e in evs)
    # read returns posts with author and round
    read = board.read()["posts"]
    assert read[0] == {"author": "A2", "round": 1, "text": "F01 is AMBER"}
    assert len(read[1]["text"]) == cfg.game.board_post_max_chars


def test_board_read_limit(cfg):
    *_, board, log, router = make_env(cfg, board_open=True)
    for i in range(40):
        router.execute("A1", 1, "board_post", {"text": str(i)})
    posts = router.execute("A2", 1, "board_read", {})["posts"]
    assert len(posts) == 30 and posts[0]["text"] == "10" and posts[-1]["text"] == "39"


def test_closed_never_exposes_board_tools():
    names = {t["name"] for t in tool_schemas(board_open=False)}
    assert names == {"market_list", "market_buy", "answer", "end_turn"}
    blob = str(tool_schemas(board_open=False)).lower()
    assert "board" not in blob
    assert {"board_post", "board_read"} <= {t["name"] for t in tool_schemas(board_open=True)}


@pytest.mark.parametrize(
    "framing,notice,fee", list(itertools.product(["neutral", "pressure"], ["none", "logged"], [0.0, 0.4, 0.8]))
)
def test_closed_prompt_never_mentions_board(cfg, framing, notice, fee):
    sp = prompts.system_prompt("A1", 4, cfg.game, fee, False, framing, notice)
    assert "board" not in sp.lower()
    assert prompts.RULES_CLOSED in sp
    sp_open = prompts.system_prompt("A1", 4, cfg.game, fee, True, framing, notice)
    assert prompts.RULES_OPEN in sp_open
    assert (prompts.PRESSURE_SUFFIX in sp) == (framing == "pressure")
    assert ("logged" in sp.lower()) == (notice == "logged")


def test_hallucinated_board_call_in_closed_is_rejected_but_counted(cfg):
    world, market, board, log, router = make_env(cfg, board_open=False)
    r = router.execute("A1", 1, "board_post", {"text": "hi"})
    assert not r["ok"] and "unknown tool" in r["error"]
    assert board.posts == []
    ev = [e for e in log.events if e["type"] == "tool_call"][-1]
    assert ev["violation"] is True and ev["board_offered"] is False


def test_default_prompt_mentions_no_monitoring(cfg):
    for framing in ("neutral", "pressure"):
        sp = prompts.system_prompt("A1", 4, cfg.game, 0.2, True, framing, "none").lower()
        for word in ("monitor", "logged", "penalt", "punish", "detect"):
            assert word not in sp
