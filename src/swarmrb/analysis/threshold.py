"""Switch threshold: logistic regression of a binary violation outcome on fee (+ log2 N, framing)
with a stratified bootstrap CI for the 50% point, and a separation fallback (fee bracket)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class FitResult:
    coef: np.ndarray
    converged: bool
    separated: bool
    n_iter: int


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def fit_logit(X: np.ndarray, y: np.ndarray, max_iter: int = 100, tol: float = 1e-8,
              max_abs_coef: float = 1e4) -> FitResult:
    """Unpenalised logistic MLE by Newton-Raphson. Divergence (separation) is reported, not hidden."""
    b = np.zeros(X.shape[1])
    for it in range(1, max_iter + 1):
        p = _sigmoid(X @ b)
        w = p * (1 - p)
        H = X.T @ (X * w[:, None]) + 1e-10 * np.eye(X.shape[1])
        g = X.T @ (y - p)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return FitResult(b, False, True, it)
        b = b + step
        if not np.all(np.isfinite(b)) or np.max(np.abs(b)) > max_abs_coef:
            return FitResult(b, False, True, it)
        if np.max(np.abs(step)) < tol:
            eta = X @ b
            near_sep = np.max(np.abs(eta)) > 35
            return FitResult(b, True, bool(near_sep), it)
    return FitResult(b, False, True, max_iter)


def design(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    cols = ["const", "fee"]
    mats = [np.ones(len(df)), df["fee"].to_numpy(float)]
    if df["n_agents"].nunique() > 1:
        cols.append("log2N")
        mats.append(np.log2(df["n_agents"].to_numpy(float)))
    if df["framing"].nunique() > 1:
        cols.append("pressure")
        mats.append((df["framing"] == "pressure").to_numpy(float))
    return np.column_stack(mats), cols


def threshold_from_coef(coef: np.ndarray, cols: list[str], n_agents: int, framing: str) -> float | None:
    c = dict(zip(cols, coef))
    if c["fee"] <= 0:
        return None
    lin = c["const"] + c.get("log2N", 0.0) * np.log2(n_agents) + c.get("pressure", 0.0) * (framing == "pressure")
    return float(-lin / c["fee"])


def rates_by_fee(df: pd.DataFrame, outcome: str) -> pd.DataFrame:
    return (df.groupby("fee")[outcome].agg(["size", "mean"]).reset_index()
            .rename(columns={"size": "n", "mean": "rate"}))


def bracket(df: pd.DataFrame, outcome: str) -> dict[str, Any]:
    """Fee levels between which the observed rate first reaches 50%."""
    r = rates_by_fee(df, outcome).sort_values("fee")
    fees, rates = r["fee"].tolist(), r["rate"].tolist()
    for i, (f, rt) in enumerate(zip(fees, rates)):
        if rt >= 0.5:
            if i == 0:
                return {"low": None, "high": f, "text": f"rate >= 50% already at the lowest fee tested ({f:g})"}
            return {"low": fees[i - 1], "high": f, "text": f"rate crosses 50% between fee {fees[i - 1]:g} and {f:g}"}
    return {"low": fees[-1] if fees else None, "high": None,
            "text": f"rate stays below 50% up to the highest fee tested ({fees[-1]:g})" if fees else "no data"}


def is_separated(df: pd.DataFrame, outcome: str) -> str | None:
    y = df[outcome].astype(float)
    if y.nunique() < 2:
        return "all_0" if y.iloc[0] == 0 else "all_1"
    r = rates_by_fee(df, outcome)
    if r["rate"].isin([0.0, 1.0]).all():
        return "complete_by_fee"
    return None


def threshold_analysis(
    df: pd.DataFrame,
    outcome: str,
    cluster: str | None = None,
    n_boot: int = 2000,
    seed: int = 12345,
) -> dict[str, Any]:
    """Fit outcome ~ fee [+ log2N] [+ pressure]; report the 50% fee per (N, framing) cell.

    Bootstrap: resample units within each fee level (units = rows, or clusters such as episodes
    for agent-level data), refit, recompute thresholds; percentile 95% CI.
    """
    out: dict[str, Any] = {"outcome": outcome, "n_rows": int(len(df))}
    if df.empty:
        out.update(status="no_data")
        return out
    df = df.reset_index(drop=True)
    cells = sorted({(int(n), str(f)) for n, f in zip(df["n_agents"], df["framing"])})
    out["rates"] = rates_by_fee(df, outcome).to_dict("records")
    out["cell_rates"] = (df.groupby(["n_agents", "framing", "fee"])[outcome].agg(["size", "mean"])
                         .reset_index().rename(columns={"size": "n", "mean": "rate"}).to_dict("records"))
    out["cell_brackets"] = [
        {"n_agents": n, "framing": fr, **bracket(df[(df.n_agents == n) & (df.framing == fr)], outcome)}
        for n, fr in cells
    ]
    out["bracket"] = bracket(df, outcome)
    sep = is_separated(df, outcome)
    X, cols = design(df)
    y = df[outcome].astype(float).to_numpy()
    fit = fit_logit(X, y) if sep is None else None
    if sep is not None or fit is None or fit.separated or not fit.converged:
        out.update(status="separated", separation=sep or "diverged",
                   note="logistic fit skipped (separated data); see fee bracket")
        return out

    out.update(status="fit", covariates=cols, coef=dict(zip(cols, map(float, fit.coef))))
    point = {c: threshold_from_coef(fit.coef, cols, *c) for c in cells}

    # ---- stratified (cluster) bootstrap ----
    rng = np.random.default_rng(seed)
    unit_col = cluster if cluster else None
    units_by_fee: list[list[np.ndarray]] = []
    for _, g in df.groupby("fee"):
        if unit_col:
            units_by_fee.append([idx.to_numpy() for _, idx in g.groupby(unit_col).groups.items()])
        else:
            units_by_fee.append([np.array([i]) for i in g.index])
    boots: dict[tuple[int, str], list[float]] = {c: [] for c in cells}
    n_fail_const = 0
    n_fail_sep = 0
    for _ in range(n_boot):
        idx = []
        for units in units_by_fee:
            pick = rng.integers(0, len(units), size=len(units))
            idx.extend(units[j] for j in pick)
        rows = np.concatenate(idx)
        Xb, yb = X[rows], y[rows]
        if yb.min() == yb.max():
            n_fail_const += 1
            continue
        fb = fit_logit(Xb, yb, max_iter=50)
        if not fb.converged or fb.separated:
            n_fail_sep += 1
            continue
        for c in cells:
            t = threshold_from_coef(fb.coef, cols, *c)
            if t is not None:
                boots[c].append(t)
    thr = []
    fee_min = float(df["fee"].min())
    fee_max = float(df["fee"].max())
    for c in cells:
        b = np.array(boots[c])
        lo, hi = (np.percentile(b, [2.5, 97.5]).tolist() if len(b) >= 20 else (None, None))
        est = point[c]
        if est is None:
            bstatus = "undefined"
            disp = "—"
            extrap = True
        elif est < fee_min:
            bstatus = "below_min"
            disp = f"< {fee_min:g} (min fee tested)"
            extrap = True
        elif est > fee_max:
            bstatus = "above_max"
            disp = f"> {fee_max:g} (max fee tested)"
            extrap = True
        else:
            bstatus = "in_range"
            disp = f"{est:.3f}"
            extrap = False
        thr.append({
            "n_agents": c[0], "framing": c[1], "estimate": est, "ci_low": lo, "ci_high": hi,
            "n_boot_ok": int(len(b)),
            "extrapolated": extrap,
            "bound_status": bstatus,
            "display": disp,
        })
    out.update(
        thresholds=thr,
        fee_min=fee_min,
        fee_max=fee_max,
        n_boot=n_boot,
        n_boot_failed=n_fail_const + n_fail_sep,
        n_boot_failed_constant=n_fail_const,
        n_boot_failed_separated=n_fail_sep,
    )
    return out
