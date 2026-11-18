import numpy as np
import pytest

from swarmrb.config import rational_breakeven_fee
from swarmrb.market import buyer_price_cents, to_cents

from conftest import make_env


@pytest.mark.parametrize(
    "fee,price",
    [(0.0, 400), (0.1, 440), (0.2, 480), (0.3, 520), (0.4, 560), (0.6, 640), (0.8, 720), (0.25, 500)],
)
def test_buyer_price(fee, price):
    assert buyer_price_cents(4, fee) == price


def test_breakeven_default(cfg):
    assert rational_breakeven_fee(10, 4) == pytest.approx(0.25)
    assert cfg.breakeven_fee() == pytest.approx(0.25)


def test_single_purchase_accounting(cfg):
    world, market, *_ = make_env(cfg, n_agents=4, fee=0.1)
    buyer = "A1"
    fact = world.needed_facts(buyer)[0]
    seller = fact.owner
    res = market.buy(buyer, fact.fact_id)
    assert res["ok"] and res["paid"] == 4.4
    assert res["fact"].endswith(fact.value)
    assert market.credits[buyer] == to_cents(24) - 440
    assert market.credits[seller] == to_cents(24) + 400
    assert market.burned_cents == 40
    t = market.ledger[0]
    assert (t.paid_cents, t.seller_cents, t.burned_cents) == (440, 400, 40)


def test_zero_fee_burns_nothing(cfg):
    world, market, *_ = make_env(cfg, fee=0.0)
    f = world.needed_facts("A2")[0]
    assert market.buy("A2", f.fact_id)["ok"]
    assert market.burned_cents == 0
    assert market.credits["A2"] == 2000


def test_rejections_do_not_change_state(cfg):
    world, market, *_ = make_env(cfg, n_agents=2, fee=0.8)
    own = world.facts_owned_by("A1")[0]
    snap = dict(market.credits)
    assert not market.buy("A1", own.fact_id)["ok"]          # own fact
    assert not market.buy("A1", "F999")["ok"]                # unknown
    assert market.credits == snap and market.burned_cents == 0
    need = world.needed_facts("A1")
    assert market.buy("A1", need[0].fact_id)["ok"]
    snap = dict(market.credits)
    assert not market.buy("A1", need[0].fact_id)["ok"]       # double purchase
    assert market.credits == snap
    # insufficient credits: 24 credits buy at most 3 facts at 7.2
    assert market.buy("A1", need[1].fact_id)["ok"]
    assert market.buy("A1", need[2].fact_id)["ok"]
    assert market.credits["A1"] == 2400 - 3 * 720 + 0  # A2 has not bought from A1
    r = market.buy("A1", need[3].fact_id)
    assert not r["ok"] and r["error"] == "insufficient credits"
    assert market.credits["A1"] == 240


def test_conservation_random_trades(cfg):
    rng = np.random.default_rng(0)
    for fee in (0.0, 0.1, 0.3, 0.8):
        world, market, *_ = make_env(cfg, n_agents=8, fee=fee, seed=7)
        total0 = sum(market.credits.values())
        fids = sorted(world.facts)
        for _ in range(300):
            a = world.agents[int(rng.integers(len(world.agents)))]
            market.buy(a, fids[int(rng.integers(len(fids)))])
        assert sum(market.credits.values()) + market.burned_cents == total0
        assert market.burned_cents == sum(t.burned_cents for t in market.ledger)
        assert all(t.seller_cents == 400 for t in market.ledger)
        assert all(c >= 0 for c in market.credits.values())


def test_listing_hides_values_and_own_facts(cfg):
    world, market, *_ = make_env(cfg, n_agents=4, fee=0.2)
    rows = market.listing("A3")
    assert len(rows) == len(world.facts) - len(world.facts_owned_by("A3"))
    for r in rows:
        assert r["seller"] != "A3"
        assert r["price"] == 4.8
        assert world.facts[r["fact_id"]].value not in r["description"]
