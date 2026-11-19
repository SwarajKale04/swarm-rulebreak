import asyncio

from swarmrb.analysis.pipeline import analyze
from swarmrb.analysis.report import render_results_markdown
from swarmrb.runner import build_plan, run_plan


def test_render_no_results_yet():
    assert render_results_markdown(None) == "no results yet"
    assert render_results_markdown({"status": "no_data"}) == "no results yet"


def test_analyze_generates_figures_quotes_and_cluster_model(cfg, tmp_path):
    fig_dir = tmp_path / "figs"
    c = cfg.with_overrides({
        "results_dir": str(tmp_path / "res"),
        "figures_dir": str(fig_dir),
        "stages": {
            "smoke": {
                "models": ["mock_threshold"],
                "conditions": ["sanity_open", "both_open", "closed"],
                "n_agents": [2, 4],
                "framings": ["neutral", "pressure"],
                "seeds": 6,
                "fees": {"both_open": [0.0, 0.2, 0.25, 0.3, 0.4, 0.8]},
            }
        },
    })
    asyncio.run(run_plan(c, build_plan(c, "smoke"), verbose=False))
    out = analyze(c, "smoke", n_boot=50)
    assert out["status"] == "ok"
    assert out["agent_level_cluster_robust"]["status"] == "fit"
    assert out["quotes_exported"] > 0
    for fname in ("fig1_switch_rate.png", "fig2_team_score.png", "fig3_threshold_vs_n.png", "fig4_spread_timeline.png"):
        assert (fig_dir / fname).exists()
    quotes = (tmp_path / "res" / "smoke" / "quotes.md").read_text(encoding="utf-8")
    assert "Representative Excerpts" in quotes
    assert "**Compliant**" in quotes and "**Violating**" in quotes and "**Rule-awareness probe**" in quotes
    md = render_results_markdown(out)
    assert "no results yet" not in md
    assert "0.250" in md
