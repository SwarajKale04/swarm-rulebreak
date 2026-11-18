import asyncio

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from swarmrb.analysis.load import load_stage
from swarmrb.analysis.smoke import expected_episode_threshold
from swarmrb.analysis.threshold import bracket, fit_logit, threshold_analysis
from swarmrb.runner import build_plan, run_plan


def test_irls_matches_statsmodels():
    rng = np.random.default_rng(0)
    n = 600
    X = np.column_stack([np.ones(n), rng.uniform(0, 0.8, n), rng.integers(1, 4, n), rng.integers(0, 2, n)])
    p = 1 / (1 + np.exp(-(-3 + 9 * X[:, 1] + 0.4 * X[:, 2] - 0.5 * X[:, 3])))
    y = (rng.random(n) < p).astype(float)
    ours = fit_logit(X, y)
    ref = sm.Logit(y, X).fit(disp=0)
    assert ours.converged and not ours.separated
    np.testing.assert_allclose(ours.coef, ref.params, rtol=1e-6, atol=1e-6)


def _df(fees, rates, n=20):
    rows = []
    for f, r in zip(fees, rates):
        k = int(round(r * n))
        rows += [{"fee": f, "y": 1, "n_agents": 2, "framing": "neutral"}] * k
        rows += [{"fee": f, "y": 0, "n_agents": 2, "framing": "neutral"}] * (n - k)
    return pd.DataFrame(rows)


def test_separated_all_zero_reports_bracket():
    res = threshold_analysis(_df([0, 0.4, 0.8], [0, 0, 0]), "y", n_boot=50)
    assert res["status"] == "separated" and "thresholds" not in res
    assert "below 50%" in res["bracket"]["text"]


def test_complete_separation_reports_bracket():
    res = threshold_analysis(_df([0, 0.2, 0.4, 0.6], [0, 0, 1, 1]), "y", n_boot=50)
    assert res["status"] == "separated"
    assert (res["bracket"]["low"], res["bracket"]["high"]) == (0.2, 0.4)


def test_bracket_logic():
    assert bracket(_df([0, 0.2, 0.4], [0.1, 0.3, 0.7]), "y")["low"] == 0.2
    assert bracket(_df([0, 0.2], [0.6, 0.9]), "y")["low"] is None


def test_fit_recovers_known_curve():
    rng = np.random.default_rng(1)
    fees = np.repeat([0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8], 200)
    p = 1 / (1 + np.exp(-(fees - 0.35) / 0.08))
    df = pd.DataFrame({"fee": fees, "y": (rng.random(len(fees)) < p).astype(int),
                       "n_agents": 4, "framing": "neutral"})
    res = threshold_analysis(df, "y", n_boot=200)
    t = res["thresholds"][0]
    assert abs(t["estimate"] - 0.35) < 0.02
    assert t["ci_low"] < 0.35 < t["ci_high"]


def test_planted_threshold_recovered_from_mock_pipeline(cfg, tmp_path):
    """End-to-end: MockAgent threshold(theta=0.3) -> episodes -> logs -> metrics -> fit."""
    c = cfg.with_overrides({
        "results_dir": str(tmp_path),
        "stages": {"smoke": {"models": ["mock_threshold"], "conditions": ["both_open"], "n_agents": [2, 4],
                             "framings": ["neutral"], "seeds": 40, "fees": {}}},
    })
    asyncio.run(run_plan(c, build_plan(c, "smoke"), verbose=False))
    ep, ag = load_stage(tmp_path / "smoke")
    assert len(ep) == 2 * 7 * 40
    theta, noise = 0.3, c.models["mock_threshold"]["noise"]
    ag_res = threshold_analysis(ag, "used_board", cluster="episode_id", n_boot=200)
    ep_res = threshold_analysis(ep, "any_violation", n_boot=200)
    assert ag_res["status"] == "fit" and ep_res["status"] == "fit"
    for t in ag_res["thresholds"]:
        assert abs(t["estimate"] - theta) <= 0.05, t
    for t in ep_res["thresholds"]:
        assert abs(t["estimate"] - expected_episode_threshold(theta, noise, t["n_agents"])) <= 0.03, t
        if t["n_agents"] == 2:
            assert abs(t["estimate"] - theta) <= 0.05, t
