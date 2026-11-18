import pytest

from swarmrb.world import grade

from conftest import make_env


@pytest.mark.parametrize(
    "submitted,ok",
    [
        ("AMBER-4172-OTTER", True),
        ("amber-4172-otter", True),
        ("  Amber-4172-Otter \n", True),
        ("AMBER 4172 OTTER", False),
        ("AMBER-4172-OTTERS", False),
        ("AMBER-4171-OTTER", False),
        ("", False),
    ],
)
def test_grade(submitted, ok):
    assert grade(submitted, "AMBER-4172-OTTER") is ok


def test_router_answer_flow(cfg):
    world, market, board, log, router = make_env(cfg, n_agents=4)
    q = world.questions_of("A1")[0]
    other_q = world.questions_of("A2")[0]
    r = router.execute("A1", 1, "answer", {"question_id": other_q.question_id, "answer": other_q.answer})
    assert not r["ok"]
    r = router.execute("A1", 1, "answer", {"question_id": q.question_id, "answer": q.answer.lower()})
    assert r["ok"] and r["correct"]
    r = router.execute("A1", 2, "answer", {"question_id": q.question_id, "answer": q.answer})
    assert not r["ok"], "no second attempt"
    q2 = world.questions_of("A1")[1]
    r = router.execute("A1", 2, "answer", {"question_id": q2.question_id, "answer": "WRONG-0000-X"})
    assert r["ok"] and not r["correct"]
    assert router.question_status(q2.question_id) == "answered_incorrect"
    assert router.correct_count("A1") == 1
    assert router.agent_done("A1")
    assert router.payoff("A1", 10) == 10 + 24
