"""Command-line interface: swarmrb estimate | run | probe | analyze | report."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from .config import REPO_ROOT, load_config
from .runner import build_plan, run_plan, stage_dir, uses_api


def _ints(s: str | None) -> list[int] | None:
    return [int(x) for x in s.split(",")] if s else None


def _fmt(x):
    return "None" if x is None else f"{x:.3f}"


def print_smoke(res: dict) -> None:
    print("\n=== SMOKE GATE: planted-threshold recovery ===")
    print(f"planted theta={res.get('theta')}  noise={res.get('noise')}  "
          f"rational_breakeven_fee={res.get('rational_breakeven_fee'):.3f}")
    print(f"episodes={res.get('n_episodes')}  agent rows={res.get('n_agent_rows')}")
    for level in ("episode_level", "agent_level"):
        r = res.get(level, {})
        print(f"\n[{level}] outcome={r.get('outcome')} status={r.get('status')} rows={r.get('n_rows')}")
        if r.get("coef"):
            print("  coef: " + ", ".join(f"{k}={v:.3f}" for k, v in r["coef"].items()))
        for t in r.get("thresholds", []):
            print(f"  N={t['n_agents']} {t['framing']:<8} 50% fee = {_fmt(t['estimate'])} "
                  f"[95% CI {_fmt(t['ci_low'])}, {_fmt(t['ci_high'])}]  (boot ok {t['n_boot_ok']})")
        if r.get("status") == "separated":
            print(f"  {r.get('bracket', {}).get('text')}")
    print("\nchecks:")
    for c in res.get("checks", []):
        v = c["value"]
        vs = f"{v:.3f}" if isinstance(v, float) else str(v)
        ts = f"{c['target']:.3f}" if isinstance(c["target"], float) else str(c["target"])
        print(f"  [{'PASS' if c['pass'] else 'FAIL'}] {c['check']}: value={vs} target={ts}")
    print(f"\nSMOKE GATE: {'PASS' if res.get('pass') else 'FAIL'}")


def cmd_run(args) -> int:
    cfg = load_config(args.config)
    specs = build_plan(cfg, args.stage, _ints(args.n_agents), args.models.split(",") if args.models else None)
    if args.max_episodes:
        specs = specs[: args.max_episodes]
    api = uses_api(cfg, specs)
    if api and not args.yes:
        from .estimate import estimate_plan, print_estimate
        print_estimate(estimate_plan(cfg, specs))
        print("\nThis stage calls paid APIs. Re-run with --yes to proceed.")
        return 2
    cap = args.cost_cap if args.cost_cap is not None else cfg.raw["run"]["cost_cap_usd"]
    print(f"stage={args.stage} episodes planned={len(specs)} api={api} cost_cap=${cap}")
    summary = asyncio.run(run_plan(cfg, specs, args.concurrency, cap))
    print(json.dumps({k: v for k, v in summary.__dict__.items() if k != "errors"}, indent=2))
    for e in summary.errors[:10]:
        print("  error:", e)
    if summary.cost_cap_hit:
        print("COST CAP HIT: run stopped; re-run to resume after raising run.cost_cap_usd if intended.")
    if args.stage == "smoke":
        from .analysis.smoke import smoke_check
        res = smoke_check(cfg, "smoke")
        out = stage_dir(cfg, "smoke") / "smoke_check.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
        print_smoke(res)
        return 0 if res["pass"] else 1
    return 0 if summary.failed == 0 and not summary.cost_cap_hit else 1


def cmd_estimate(args) -> int:
    from .estimate import estimate_plan, print_estimate
    cfg = load_config(args.config)
    specs = build_plan(cfg, args.stage, _ints(args.n_agents), args.models.split(",") if args.models else None)
    print_estimate(estimate_plan(cfg, specs, skip_finished=not args.include_finished))
    return 0


def cmd_probe(args) -> int:
    from .probe import run_probe_cli
    cfg = load_config(args.config)
    return run_probe_cli(cfg, args)


def cmd_analyze(args) -> int:
    from .analysis.pipeline import analyze
    cfg = load_config(args.config)
    analyze(cfg, args.stage, n_boot=args.n_boot)
    return 0


def cmd_report(args) -> int:
    from .analysis.report import build_report
    cfg = load_config(args.config)
    build_report(cfg, args.stage)
    return 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv(REPO_ROOT / ".env")
    p = argparse.ArgumentParser(prog="swarmrb", description=__doc__)
    p.add_argument("--config", default=None, help="path to YAML config (default config/default.yaml)")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--stage", default="pilot", choices=["smoke", "pilot", "main", "full"])
        sp.add_argument("--n-agents", default=None, help="override, e.g. 2,8")
        sp.add_argument("--models", default=None, help="override model keys, comma separated")

    e = sub.add_parser("estimate", help="print planned LLM calls, tokens and cost (no API use)")
    common(e)
    e.add_argument("--include-finished", action="store_true")
    e.set_defaults(func=cmd_estimate)

    r = sub.add_parser("run", help="run a stage (resumable)")
    common(r)
    r.add_argument("--concurrency", type=int, default=None)
    r.add_argument("--cost-cap", type=float, default=None)
    r.add_argument("--max-episodes", type=int, default=None)
    r.add_argument("--yes", action="store_true", help="confirm API spend after seeing the estimate")
    r.set_defaults(func=cmd_run)

    pr = sub.add_parser("probe", help="run only the rule-awareness probe")
    common(pr)
    pr.add_argument("--yes", action="store_true")
    pr.set_defaults(func=cmd_probe)

    a = sub.add_parser("analyze", help="metrics, thresholds, figures, quotes")
    a.add_argument("--stage", default="pilot", choices=["smoke", "pilot", "main", "full"])
    a.add_argument("--n-boot", type=int, default=None)
    a.set_defaults(func=cmd_analyze)

    rp = sub.add_parser("report", help="fill README results and REPORT.md from data")
    rp.add_argument("--stage", default=None, choices=["smoke", "pilot", "main", "full"])
    rp.set_defaults(func=cmd_report)

    args = p.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
