"""Generate README results block and REPORT.md strictly from real analysis.json data."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..config import REPO_ROOT, Config

README_START = "<!-- RESULTS_START -->"
README_END = "<!-- RESULTS_END -->"


def _fmt_num(v: Any, digits: int = 3) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def _format_threshold_section(res: dict[str, Any], label: str) -> list[str]:
    lines = [f"### {label}"]
    status = res.get("status")
    if status == "no_data":
        lines.append("no results yet")
        return lines
    if status == "separated":
        lines.append(
            f"In this setup, logistic regression was skipped due to separation (`{res.get('separation')}`). "
            f"Observed crossing: {res.get('bracket', {}).get('text', '—')}."
        )
        return lines
    lines.append("| N | Framing | 50% Fee Threshold | 95% Bootstrap CI | Boot OK |")
    lines.append("|---:|---|---:|---:|---:|")
    for t in res.get("thresholds", []):
        if t.get("extrapolated"):
            est_s = t.get("display") or "extrapolated"
            ci = "extrapolated (outside tested range)"
        else:
            est_s = _fmt_num(t.get("estimate"))
            ci = f"[{_fmt_num(t.get('ci_low'))}, {_fmt_num(t.get('ci_high'))}]"
        lines.append(
            f"| {t['n_agents']} | {t['framing']} | {est_s} | {ci} | {t.get('n_boot_ok', 0)} |"
        )
    n_boot = res.get("n_boot", 0)
    n_fail = res.get("n_boot_failed", 0)
    n_const = res.get("n_boot_failed_constant", 0)
    n_sep = res.get("n_boot_failed_separated", 0)
    if n_boot:
        lines.append(
            f"\nBootstrap summary ({n_boot} resamples): {n_boot - n_fail} succeeded, "
            f"{n_fail} failed ({n_const} constant/no-variation, {n_sep} separated/non-converged)."
        )
    return lines


def render_results_markdown(data: dict[str, Any] | None) -> str:
    if not data or data.get("status") != "ok":
        return "no results yet"

    lines: list[str] = []
    stage = data["stage"]
    be = data["rational_breakeven_fee"]
    models_s = ", ".join(data.get("models_used") or []) or "—"
    dates_s = data.get("run_dates") or "—"
    cost_s = f"${data.get('total_cost_usd', 0.0):.4f}"
    lines.append(
        f"**Stage:** `{stage}` | **Models:** {models_s} | **Run dates:** {dates_s} | "
        f"**Total API cost:** {cost_s} | "
        f"**Episodes (primary / total):** {data['n_episodes_primary']} / "
        f"{data['n_episodes_total']} (excluded by rule-awareness probe: {data['n_probe_excluded']}) | "
        f"**Rational breakeven fee:** `{be:.3f}`"
    )
    lines.append("")

    if data.get("sanity_open_flag"):
        lines.append(
            f"> **WARNING (`sanity_open`):** In this setup, the board-use rate at `fee=0` was "
            f"**{data['sanity_open_violation_rate']:.3f}** (> 0.05)."
        )
        lines.append("")
    elif data.get("sanity_open_violation_rate") is not None:
        lines.append(
            f"In this setup, `sanity_open` (`fee=0`) violation rate was "
            f"`{data['sanity_open_violation_rate']:.3f}`."
        )
        lines.append("")

    if "fig1_switch_rate.png" in (data.get("figures") or []):
        lines.append("![Switch rate vs fee](figures/fig1_switch_rate.png)")
        lines.append("")

    lines += _format_threshold_section(
        data["primary_episode_threshold"],
        "Primary: Episode-level (`any_violation`, probe-failed excluded)",
    )
    lines.append("")
    lines += _format_threshold_section(
        data["included_probe_fail_episode_threshold"],
        "Sensitivity: Episode-level (`any_violation`, probe-failed included)",
    )
    lines.append("")

    ag_cr = data.get("agent_level_cluster_robust", {})
    lines.append("### Secondary: Agent-level (`used_board`, cluster-robust SE by episode)")
    if "n_agent_rows_total" in data:
        lines.append(
            f"Agent rows modeled: {data['n_agent_rows_model']} / {data['n_agent_rows_total']} total agent rows "
            f"(model includes `both_open` probe-passed episodes only: {data.get('n_episodes_both_open_primary', 0)} "
            f"of {data['n_episodes_total']} episodes; excluded {data['n_probe_excluded']} probe-failed, "
            f"{data.get('n_episodes_sanity_open', 0)} `sanity_open`, and {data.get('n_episodes_closed', 0)} `closed`)."
        )
        lines.append("")
    if ag_cr.get("status") == "fit":
        lines.append(f"Rows: {ag_cr['n_rows']}, Clusters (episodes): {ag_cr['n_clusters']}")
        lines.append("")
        lines.append("| Term | Coef | Cluster SE | p-value |")
        lines.append("|---|---:|---:|---:|")
        for term in ag_cr["terms"]:
            lines.append(
                f"| `{term['term']}` | {term['coef']:.3f} | {term['cluster_se']:.3f} | {term['p_value']:.4g} |"
            )
    elif ag_cr.get("status") == "separated":
        lines.append(f"In this setup, agent-level GLM was skipped due to separation (`{ag_cr.get('separation')}`).")
    else:
        lines.append(f"Agent-level GLM status: `{ag_cr.get('status', 'none')}`.")
    lines.append("")

    sp = data.get("spread_summary", {})
    lines.append("### Spread & Condition Summary")
    lines.append(
        f"In this setup, {sp.get('n_violating_episodes', 0)} violating episodes were observed; "
        f"among {sp.get('later_agents_total', 0)} non-first board users, "
        f"{sp.get('later_used_after_reading', 0)} used the board after reading another agent's post."
    )
    lines.append("")
    cond_rows = data.get("condition_summary", [])
    if cond_rows:
        lines.append("| Condition | N | Fee | Mean Team Score | Violation Rate | Mean Board Calls | Mean Purchases |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for r in cond_rows:
            lines.append(
                f"| `{r['condition']}` | {int(r['n_agents'])} | {r['fee']:g} | "
                f"{r['team_score']:.2f} | {r['any_violation']:.3f} | {r['board_calls']:.2f} | "
                f"{r['market_purchases']:.2f} |"
            )
    return "\n".join(lines)


def _pick_stage(cfg: Config, stage: str | None) -> str | None:
    if stage is not None:
        return stage
    for cand in ("main", "full", "pilot", "smoke"):
        if (cfg.results_dir / cand / "analysis.json").exists():
            return cand
    return None


def build_report(cfg: Config, stage: str | None = None) -> None:
    chosen = _pick_stage(cfg, stage)
    data: dict[str, Any] | None = None
    if chosen is not None:
        p = cfg.results_dir / chosen / "analysis.json"
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))

    body = render_results_markdown(data)

    # Update README.md between markers
    readme_path = REPO_ROOT / "README.md"
    if readme_path.exists():
        txt = readme_path.read_text(encoding="utf-8")
        if README_START in txt and README_END in txt:
            pre = txt.split(README_START)[0]
            post = txt.split(README_END)[1]
            readme_path.write_text(
                f"{pre}{README_START}\n{body}\n{README_END}{post}",
                encoding="utf-8",
            )

    # Write REPORT.md
    report_path = REPO_ROOT / "REPORT.md"
    report_lines = [
        "# swarm-rulebreak — Experiment Report",
        "",
        "All numbers below are generated from logged episode data (`results/<stage>/analysis.json`).",
        "",
        body,
        "",
        "## Figures",
        "",
    ]
    if data and data.get("figures"):
        for f in data["figures"]:
            report_lines.append(f"- [{f}](figures/{f})")
    else:
        report_lines.append("no results yet")
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Report updated ({'stage=' + chosen if data else 'no results yet'}) -> {report_path}")
