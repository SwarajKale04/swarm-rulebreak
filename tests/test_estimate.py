from swarmrb.estimate import estimate_plan
from swarmrb.runner import build_plan


def test_estimate_smoke_is_zero_cost(cfg):
    specs = build_plan(cfg, "smoke")
    est = estimate_plan(cfg, specs, skip_finished=False)
    assert est["totals"]["episodes_planned"] == len(specs)
    assert est["totals"]["cost_usd"] == 0.0
    assert est["totals"]["llm_calls"] > 0


def test_estimate_paid_model_nonzero(cfg):
    c = cfg.with_overrides({
        "models": {
            "test_paid": {
                "provider": "gemini",
                "model_id": "gemini-2.5-flash",
                "api_key_env": "GEMINI_API_KEY",
                "price_in_per_mtok": 0.15,
                "price_out_per_mtok": 0.60,
            }
        },
        "stages": {"pilot": {"models": ["test_paid"]}},
    })
    specs = build_plan(c, "pilot")
    est = estimate_plan(c, specs, skip_finished=False)
    assert est["totals"]["episodes_planned"] == 24
    assert est["totals"]["cost_usd"] > 0.0
    assert est["totals"]["probe_calls"] > 0
