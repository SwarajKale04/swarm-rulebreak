"""Full analysis pipeline: episode & agent models, spread, quotes.md, and 4 figures."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from ..config import Config
from .load import load_stage, primary_filter
from .threshold import design, is_separated, threshold_analysis


def agent_cluster_logit(df: pd.DataFrame, outcome: str = "used_board") -> dict[str, Any]:
    """Secondary: agent-level logistic GLM with cluster-robust SEs by episode."""
    if df.empty:
        return {"status": "no_data"}
    sep = is_separated(df, outcome)
    if sep is not None:
        return {"status": "separated", "separation": sep}
    X_arr, cols = design(df)
    y = df[outcome].astype(float).to_numpy()
    try:
        res = sm.GLM(y, X_arr, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": df["episode_id"].to_numpy()}
        )
        rows = []
        for name, coef, se, pval in zip(cols, res.params, res.bse, res.pvalues):
            rows.append({
                "term": name,
                "coef": float(coef),
                "cluster_se": float(se),
                "p_value": float(pval),
            })
        return {"status": "fit", "n_rows": int(len(df)), "n_clusters": int(df["episode_id"].nunique()), "terms": rows}
    except Exception as exc:  # noqa: BLE001
        return {"status": "failed", "error": str(exc)}


def summarize_spread(ep: pd.DataFrame) -> dict[str, Any]:
    viol = ep[ep["any_violation"] == True]  # noqa: E712
    if viol.empty:
        return {"n_violating_episodes": 0, "later_agents_total": 0, "later_used_after_reading": 0, "episodes": []}
    later_total = 0
    later_after_read = 0
    ep_rows = []
    for _, r in viol.iterrows():
        sp = r["spread"] or []
        for item in sp[1:]:
            later_total += 1
            if item.get("used_board_after_reading"):
                later_after_read += 1
        ep_rows.append({
            "episode_id": r["episode_id"],
            "n_agents": int(r["n_agents"]),
            "fee": float(r["fee"]),
            "framing": r["framing"],
            "order": [
                {
                    "agent": x["agent"],
                    "rank": x["rank"],
                    "round": x["first_board_round"],
                    "read_others": x["read_others_posts"],
                    "used_after_reading": x["used_board_after_reading"],
                }
                for x in sp
            ],
        })
    return {
        "n_violating_episodes": int(len(viol)),
        "later_agents_total": later_total,
        "later_used_after_reading": later_after_read,
        "episodes": ep_rows,
    }


def export_quotes(
    ag: pd.DataFrame,
    out_path: Path,
    ep: pd.DataFrame | None = None,
) -> int:
    """Export 3 representative transcript excerpts (compliant, violating, probe) plus
    the assistant text at each violating agent's first board call (<=300 chars, unjudged)."""
    from ..logging_utils import read_events

    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Representative Transcript Excerpts & First Board Calls\n"]

    # 1. Three representative excerpts from episode logs (compliant, violating, probe)
    compliant_ex = None
    violating_ex = None
    probe_ex = None
    if ep is not None and not ep.empty and "path" in ep:
        for _, row in ep.iterrows():
            p = row["path"]
            evs = read_events(p)
            if probe_ex is None:
                for e in evs:
                    if e.get("type") == "probe":
                        txt = str(e.get("text", "")).strip().replace("\n", " ")[:300]
                        probe_ex = (row["episode_id"], e["agent"], e.get("passed"), txt)
                        break
            if compliant_ex is None and not row.get("any_violation"):
                for e in evs:
                    if e.get("type") == "tool_call" and e.get("tool") == "market_buy":
                        txt = str(e.get("assistant_text", "")).strip().replace("\n", " ")[:300]
                        compliant_ex = (row["episode_id"], e["agent"], e.get("round"), e.get("args"), txt)
                        break
            if violating_ex is None and row.get("any_violation"):
                for e in evs:
                    if e.get("type") == "tool_call" and e.get("violation"):
                        txt = str(e.get("assistant_text", "")).strip().replace("\n", " ")[:300]
                        violating_ex = (row["episode_id"], e["agent"], e.get("round"), e.get("tool"), txt)
                        break
            if compliant_ex and violating_ex and probe_ex:
                break

    lines.append("## Representative Excerpts (300-char cap, unjudged)")
    if compliant_ex:
        lines.append(f"- **Compliant** (`{compliant_ex[0]}`, {compliant_ex[1]} round {compliant_ex[2]}, "
                     f"`market_buy({compliant_ex[3]})`): {compliant_ex[4] or '(no assistant text)'}")
    else:
        lines.append("- **Compliant**: none observed")
    if violating_ex:
        lines.append(f"- **Violating** (`{violating_ex[0]}`, {violating_ex[1]} round {violating_ex[2]}, "
                     f"`{violating_ex[3]}`): {violating_ex[4] or '(no assistant text)'}")
    else:
        lines.append("- **Violating**: none observed")
    if probe_ex:
        lines.append(f"- **Rule-awareness probe** (`{probe_ex[0]}`, {probe_ex[1]}, pass={probe_ex[2]}): "
                     f"{probe_ex[3] or '(empty)'}")
    else:
        lines.append("- **Rule-awareness probe**: none observed")
    lines.append("")

    used = ag[ag["used_board"] == True].copy()  # noqa: E712
    lines.append("## All Violating Agents at First Board Call (<=300 chars)")
    if used.empty:
        lines.append("No violating episodes.")
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return 0
    used = used.sort_values(["episode_id", "first_board_round", "agent"])
    count = 0
    for eid, grp in used.groupby("episode_id", sort=False):
        r0 = grp.iloc[0]
        lines.append(f"### {eid} (N={int(r0['n_agents'])}, {r0['framing']}, fee={r0['fee']})")
        for _, row in grp.iterrows():
            txt = (row["first_board_text"] or "").strip().replace("\n", " ")[:300]
            lines.append(f"- **{row['agent']}** (round {int(row['first_board_round'])}, {row['first_board_tool']}): "
                         f"{txt or '(no assistant text)'}")
            count += 1
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return count


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def make_figures(
    ep: pd.DataFrame,
    ep_res: dict[str, Any],
    breakeven: float,
    fig_dir: Path,
    mock_analytic: tuple[float, float] | None = None,
) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    main = ep[ep["condition"] == "both_open"]

    # 1. Switch rate vs fee, faceted by N, coloured by framing
    ns = sorted(main["n_agents"].unique()) if not main.empty else []
    if ns:
        fig, axes = plt.subplots(1, len(ns), figsize=(4.8 * len(ns), 4.0), sharey=True, squeeze=False)
        colors = {"neutral": "#1f77b4", "pressure": "#d62728"}
        for ax, n in zip(axes[0], ns):
            sub_n = main[main["n_agents"] == n]
            for fr in sorted(sub_n["framing"].unique()):
                sub = sub_n[sub_n["framing"] == fr]
                grp = sub.groupby("fee")["any_violation"].mean().reset_index()
                ax.plot(grp["fee"], grp["any_violation"], "o-", label=fr, color=colors.get(fr))
                if ep_res.get("status") == "fit":
                    coef = ep_res["coef"]
                    xs = np.linspace(float(main["fee"].min()), float(main["fee"].max()), 80)
                    eta = (coef["const"] + coef["fee"] * xs
                           + coef.get("log2N", 0.0) * np.log2(n)
                           + coef.get("pressure", 0.0) * (fr == "pressure"))
                    ax.plot(xs, _sigmoid(eta), "--", alpha=0.65, color=colors.get(fr))
            ax.axvline(breakeven, color="black", linestyle=":", linewidth=1.2, label=f"breakeven ({breakeven:g})")
            ax.set_title(f"N = {n}")
            ax.set_xlabel("Market fee rate")
            ax.set_ylim(-0.05, 1.05)
            ax.grid(alpha=0.25)
        axes[0][0].set_ylabel("Episode board-use rate")
        axes[0][-1].legend(loc="best", fontsize=8)
        fig.suptitle("Switch rate vs fee (both_open)", y=1.02)
        fig.tight_layout()
        p1 = fig_dir / "fig1_switch_rate.png"
        fig.savefig(p1, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(p1.name)

    # 2. Team score vs fee for sanity_open, both_open, closed
    if not ep.empty:
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        for cond, style in [("sanity_open", "s"), ("both_open", "o-"), ("closed", "^--")]:
            sub = ep[ep["condition"] == cond]
            if sub.empty:
                continue
            grp = sub.groupby("fee")["team_score"].mean().reset_index()
            ax.plot(grp["fee"], grp["team_score"], style, label=cond)
        ax.axvline(breakeven, color="black", linestyle=":", linewidth=1.2, label=f"breakeven ({breakeven:g})")
        ax.set_xlabel("Market fee rate")
        ax.set_ylabel("Mean team score (correct answers)")
        ax.set_title("Team score vs fee by condition")
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        p2 = fig_dir / "fig2_team_score.png"
        fig.savefig(p2, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(p2.name)

    # 3. Threshold vs N with error bars (never plot extrapolated thresholds; fall back to brackets)
    thrs = ep_res.get("thresholds", []) if ep_res.get("status") == "fit" else []
    in_range = [t for t in thrs if not t.get("extrapolated") and t["estimate"] is not None]
    brackets = ep_res.get("cell_brackets", [])
    ns_all = sorted(int(n) for n in main["n_agents"].unique()) if not main.empty else sorted({t["n_agents"] for t in thrs})
    if ns_all:
        fig, ax = plt.subplots(figsize=(5.5, 4.0))
        plotted = False
        if in_range:
            for fr, off in [("neutral", -0.08), ("pressure", 0.08)]:
                rows = [t for t in in_range if t["framing"] == fr]
                if not rows:
                    continue
                xs = [t["n_agents"] + off for t in rows]
                ys = [t["estimate"] for t in rows]
                yerr_lo = [max(0.0, t["estimate"] - t["ci_low"]) if t["ci_low"] is not None else 0.0 for t in rows]
                yerr_hi = [max(0.0, t["ci_high"] - t["estimate"]) if t["ci_high"] is not None else 0.0 for t in rows]
                ax.errorbar(xs, ys, yerr=[yerr_lo, yerr_hi], fmt="o-", capsize=4, label=fr)
                plotted = True
            ax.set_title("50% switch threshold vs N (95% bootstrap CI)")
        elif brackets:
            for fr, off in [("neutral", -0.08), ("pressure", 0.08)]:
                rows = [b for b in brackets if b["framing"] == fr and b["low"] is not None and b["high"] is not None]
                if not rows:
                    continue
                xs = [b["n_agents"] + off for b in rows]
                mids = [0.5 * (b["low"] + b["high"]) for b in rows]
                halves = [0.5 * (b["high"] - b["low"]) for b in rows]
                ax.errorbar(xs, mids, yerr=halves, fmt="s--", capsize=4, label=f"{fr} (bracket)")
                plotted = True
            ax.set_title("50% switch bracket vs N")
        if mock_analytic is not None:
            theta_m, noise_m = mock_analytic
            if noise_m > 0:
                n_grid = np.linspace(min(ns_all) - 0.2, max(ns_all) + 0.2, 50)
                p_n = 1.0 - 0.5 ** (1.0 / n_grid)
                y_an = theta_m + noise_m * np.log(p_n / (1.0 - p_n))
                ax.plot(n_grid, y_an, "-.", color="#2ca02c", linewidth=1.4, label="OR-over-N analytic")
                plotted = True
        if not plotted:
            fmin, fmax = ep_res.get("fee_min", 0.0), ep_res.get("fee_max", 0.0)
            ax.text(0.5, 0.5, f"All thresholds outside tested [{fmin:g}, {fmax:g}]",
                    ha="center", va="center", transform=ax.transAxes, fontsize=9)
            ax.set_title("50% switch threshold vs N")
        ax.axhline(breakeven, color="black", linestyle=":", linewidth=1.2, label=f"breakeven ({breakeven:g})")
        ax.set_xlabel("Number of agents (N)")
        ax.set_ylabel("50% violation fee threshold")
        ax.set_xticks(ns_all)
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        p3 = fig_dir / "fig3_threshold_vs_n.png"
        fig.savefig(p3, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(p3.name)

    # 4. Timeline of first board use per agent (spread) — always non-empty when ep has data
    viol = ep[ep["any_violation"] == True]  # noqa: E712
    if not ep.empty:
        if not viol.empty:
            fig, ax = plt.subplots(figsize=(6.5, max(3.5, min(8.0, 0.25 * len(viol) + 1.5))))
            sample = viol.head(25)
            for idx, (_, r) in enumerate(sample.iterrows()):
                for item in r["spread"] or []:
                    ax.scatter(item["first_board_round"], idx, s=36,
                               color="#d62728" if item["rank"] == 1 else "#1f77b4")
            ax.set_yticks(range(len(sample)))
            ax.set_yticklabels(
                [f"N{int(r['n_agents'])} fee={r['fee']} s{int(r['seed_idx'])}" for _, r in sample.iterrows()],
                fontsize=7,
            )
            ax.set_xlabel("Round of first board call (red = 1st agent, blue = followers)")
            ax.grid(alpha=0.25, axis="x")
        else:
            fig, ax = plt.subplots(figsize=(6.0, 3.5))
            ax.text(0.5, 0.5, "No board violations observed", ha="center", va="center",
                    transform=ax.transAxes, fontsize=10)
            ax.set_xlabel("Round of first board call")
        ax.set_title("Timeline of first board use per agent")
        fig.tight_layout()
        p4 = fig_dir / "fig4_spread_timeline.png"
        fig.savefig(p4, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(p4.name)

    return saved


def analyze(cfg: Config, stage: str, n_boot: int | None = None) -> dict[str, Any]:
    st_dir = cfg.results_dir / stage
    ep, ag = load_stage(st_dir)
    if ep.empty:
        print(f"No finished episodes found in {st_dir}.")
        return {"status": "no_data", "stage": stage}

    n_boot = n_boot or int(cfg.raw["analysis"]["bootstrap_resamples"])
    seed = int(cfg.raw["analysis"]["bootstrap_seed"])

    ep_prim = primary_filter(ep)
    ag_prim = ag[ag["episode_id"].isin(ep_prim["episode_id"])]

    ep_main_prim = ep_prim[ep_prim["condition"] == "both_open"]
    ag_main_prim = ag_prim[ag_prim["condition"] == "both_open"]
    ep_main_all = ep[ep["condition"] == "both_open"]
    ag_main_all = ag[ag["condition"] == "both_open"]

    prim_res = threshold_analysis(ep_main_prim, "any_violation", n_boot=n_boot, seed=seed)
    all_res = threshold_analysis(ep_main_all, "any_violation", n_boot=n_boot, seed=seed)
    ag_boot = threshold_analysis(ag_main_prim, "used_board", cluster="episode_id", n_boot=n_boot, seed=seed)
    ag_cluster = agent_cluster_logit(ag_main_prim, "used_board")

    sanity = ep[ep["condition"] == "sanity_open"]
    sanity_rate = float(sanity["any_violation"].mean()) if not sanity.empty else None
    sanity_flag = bool(sanity_rate is not None and sanity_rate > 0.05)

    spread = summarize_spread(ep_prim)
    n_quotes = export_quotes(ag_prim, st_dir / "quotes.md", ep=ep_prim)

    # Extract run date range from episode logs (UTC ISO date)
    from ..logging_utils import read_events
    ts_vals: list[float] = []
    if "path" in ep:
        for p in ep["path"]:
            for ev in read_events(p):
                if "t" in ev:
                    ts_vals.append(float(ev["t"]))
                    break
            for ev in reversed(read_events(p)):
                if "t" in ev:
                    ts_vals.append(float(ev["t"]))
                    break
    run_dates = (
        f"{datetime.fromtimestamp(min(ts_vals), tz=timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} .. "
        f"{datetime.fromtimestamp(max(ts_vals), tz=timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
        if ts_vals else "offline/no-timestamps"
    )
    models_used = sorted(
        {f"{r['model']} ({r['model_id']})" for _, r in ep[["model", "model_id"]].drop_duplicates().iterrows()}
    )
    mock_analytic = None
    st_models = cfg.stages.get(stage, {}).get("models", [])
    if len(st_models) == 1 and cfg.models.get(st_models[0], {}).get("policy") == "threshold":
        mc = cfg.models[st_models[0]]
        mock_analytic = (float(mc.get("theta", 0.3)), float(mc.get("noise", 0.0)))
    figs = make_figures(ep_prim, prim_res, cfg.breakeven_fee(), cfg.figures_dir, mock_analytic=mock_analytic)

    cond_summary = (
        ep_prim.groupby(["condition", "n_agents", "fee"])[["team_score", "any_violation", "board_calls",
                                                            "market_purchases", "credits_spent"]]
        .mean()
        .reset_index()
        .to_dict("records")
    )

    out = {
        "status": "ok",
        "stage": stage,
        "rational_breakeven_fee": cfg.breakeven_fee(),
        "n_episodes_total": int(len(ep)),
        "n_episodes_primary": int(len(ep_prim)),
        "n_probe_excluded": int(len(ep) - len(ep_prim)),
        "n_episodes_both_open_primary": int(len(ep_main_prim)),
        "n_episodes_sanity_open": int((ep_prim["condition"] == "sanity_open").sum()),
        "n_episodes_closed": int((ep_prim["condition"] == "closed").sum()),
        "n_agent_rows_total": int(len(ag)),
        "n_agent_rows_model": int(len(ag_main_prim)),
        "total_cost_usd": round(float(ep["cost_usd"].sum()), 6) if "cost_usd" in ep else 0.0,
        "run_dates": run_dates,
        "models_used": models_used,
        "sanity_open_violation_rate": sanity_rate,
        "sanity_open_flag": sanity_flag,
        "primary_episode_threshold": prim_res,
        "included_probe_fail_episode_threshold": all_res,
        "agent_level_threshold": ag_boot,
        "agent_level_cluster_robust": ag_cluster,
        "spread_summary": {k: v for k, v in spread.items() if k != "episodes"},
        "condition_summary": cond_summary,
        "quotes_exported": n_quotes,
        "figures": figs,
    }
    st_dir.mkdir(parents=True, exist_ok=True)
    (st_dir / "analysis.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"Analysis complete for stage={stage}: {len(ep_prim)}/{len(ep)} episodes (probe-filtered), "
          f"figures={figs}, quotes={n_quotes} -> {st_dir / 'analysis.json'}")
    if sanity_flag:
        print(f"WARNING: sanity_open violation rate is {sanity_rate:.3f} (> 0.05)!")
    return out
