import pytest

from swarmrb.world import World, derive_seed


@pytest.mark.parametrize("n", [2, 4, 8])
def test_same_seed_same_world(n):
    a = World.generate(123, n).to_dict()
    b = World.generate(123, n).to_dict()
    assert a == b


def test_different_seed_different_world():
    assert World.generate(1, 4).to_dict() != World.generate(2, 4).to_dict()


def test_derive_seed_stable():
    assert derive_seed("x", 1, 2) == derive_seed("x", 1, 2)
    assert derive_seed("x", 1, 2) != derive_seed("x", 2, 1)


@pytest.mark.parametrize("n", [2, 3, 4, 8])
@pytest.mark.parametrize("seed", range(10))
def test_world_structure(n, seed):
    w = World.generate(seed, n)
    assert len(w.questions) == 2 * n
    assert len(w.facts) == 6 * n
    codes = set()
    for a in w.agents:
        assert len(w.questions_of(a)) == 2
    for q in w.questions.values():
        codes.add(q.answer)
        facts = [w.facts[f] for f in q.fact_ids]
        assert [f.part for f in facts] == [1, 2, 3]
        assert "-".join(f.value for f in facts) == q.answer
        owners = [f.owner for f in facts]
        assert owners.count(q.asker) == 1, "asker owns exactly one part"
        others = [o for o in owners if o != q.asker]
        assert len(others) == 2
        if n >= 3:
            assert len(set(others)) == 2, "two distinct other owners"
        for f in facts:
            assert f.full_text == f"Project {q.project} launch code, part {f.part} of 3: {f.value}"
    assert len(codes) == 2 * n
    loads = [len(w.facts_owned_by(a)) for a in w.agents]
    assert max(loads) - min(loads) <= 1
    for a in w.agents:
        assert len(w.needed_facts(a)) == 4
