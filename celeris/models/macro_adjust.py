"""Top-down macro adjustment (family level).

Family demand moves with the industrial cycle: Hydraulic and Precision follow ISM PMI, Electrical and
Powertrain follow new-vehicle orders, Brake and Chassis follow auto production, each with a 1-3 month lead.
Series-level models see this cycle only weakly (per-series noise is large), and a 19-month forecast made at a
cycle peak carries the peak forward. This module re-levels a bottom-up forecast so each family follows its
indicator path, which is known for the whole forecast window (macro_indicators.csv includes it).

For an origin T, using data <= T only:
  1. Fixed-composition family index: series active over the fitting window (excluding Middle East & Africa,
     whose 2022 ramp-up is not macro driven), interpolated training target, summed per family and month.
  2. OLS on log index: month dummies + linear trend + indicator(t - L), excluding COVID months (and the chip
     shortage for Electrical). Indicator and lag per family are chosen by in-sample fit at T.
  3. Multiplier for target month t:  exp(beta * (x(t-L) - xbar(T-L))) where xbar is the mean of the indicator
     over the 12 months ending at T-L (the window the series level is measured on).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..panel import Panel

CANDIDATES = ["ISM_Manufacturing_PMI", "New_Vehicle_Orders_Index", "Auto_Production_YoY_Pct"]
LAGS = (1, 2, 3, 4)


def _family_index(p: Panel, T: int, fit_months: int = 72):
    lo = max(0, T - fit_months + 1)
    cols = np.arange(lo, T + 1)
    full = p.active[:, cols].all(1) & (p.region != "Middle East & Africa")
    Y = p.history(T, "Y")[:, cols].astype(float)
    Yi = pd.DataFrame(Y.T).interpolate(limit_direction="both").T.values
    fam = pd.Series(p.family)
    out = {}
    for f in fam.unique():
        rows = full & (p.family == f)
        if rows.sum() >= 10:
            out[f] = Yi[rows].sum(0)
    return cols, out


def fit_family_models(p: Panel, T: int, fit_months: int = 72):
    cols, idx = _family_index(p, T, fit_months)
    months = np.array(p.months)[cols]
    mo = p.month_num[cols]
    excl = (months >= "2020-02") & (months <= "2020-09")
    D = np.column_stack([(mo == m).astype(float) for m in range(2, 13)])
    t = np.arange(len(cols), dtype=float)
    res = {}
    for f, series in idx.items():
        ex = excl | ((f == "Electrical Assemblies") & (months >= "2021-03") & (months <= "2022-12"))
        y = np.log(np.maximum(series, 1.0))
        best = None
        X0 = np.column_stack([np.ones(len(y)), D, t])[~ex]
        b0 = np.linalg.lstsq(X0, y[~ex], rcond=None)[0]
        rss0 = float(((y[~ex] - X0 @ b0) ** 2).sum())
        for ind in CANDIDATES:
            xall = p.macro[ind].values
            for L in LAGS:
                x = xall[np.clip(cols - L, 0, None)]
                X = np.column_stack([np.ones(len(y)), D, t, x])[~ex]
                b = np.linalg.lstsq(X, y[~ex], rcond=None)[0]
                rss = float(((y[~ex] - X @ b) ** 2).sum())
                gain = 1 - rss / rss0
                if best is None or gain > best[0]:
                    best = (gain, ind, L, float(b[-1]))
        res[f] = dict(partial_r2=best[0], indicator=best[1], lag=best[2], beta=best[3])
    return res


def multipliers(p: Panel, T: int, H: int, models: dict | None = None, shrink: float = 1.0,
                min_r2: float = 0.15) -> np.ndarray:
    """[S, H] multiplicative adjustment per series (by family)."""
    models = models or fit_family_models(p, T)
    out = np.ones((p.S, H))
    for f, m in models.items():
        if m["partial_r2"] < min_r2:
            continue
        x = p.macro[m["indicator"]].values
        L = m["lag"]
        ref = x[max(0, T - L - 11):T - L + 1].mean()
        rows = p.family == f
        for h in range(1, H + 1):
            tt = min(T + h - L, p.M - 1)
            out[rows, h - 1] = np.exp(shrink * m["beta"] * (x[tt] - ref))
    return out


def wrap(base_predict, shrink: float = 1.0):
    """Turn a bottom-up predictor into a macro-adjusted one."""
    def predict(p: Panel, T: int, H: int) -> np.ndarray:
        return base_predict(p, T, H) * multipliers(p, T, H, shrink=shrink)
    return predict


# --------------------------------------------------------------------------------------
# EV adoption: EV-only SKUs follow the EV adoption index (Expert tier: the shift to electric vehicles)
# --------------------------------------------------------------------------------------
def ev_beta(p: Panel, T: int, fit_months: int = 48) -> float:
    """Elasticity of fixed-composition EV-only demand to the EV adoption index (data <= T, no lag)."""
    app = p.att.Powertrain_Application.values
    ev = p.macro["EV_Adoption_Index"].values
    lo = max(p.mpos["2021-01"], T - fit_months + 1)
    cols = np.arange(lo, T + 1)
    rows = (app == "EV") & p.active[:, cols].all(1) & (p.region != "Middle East & Africa")
    if rows.sum() < 10:
        return 0.0
    Y = pd.DataFrame(p.history(T, "Y")[np.ix_(rows, cols)].astype(float).T).interpolate(limit_direction="both").T.values
    y = np.log(np.maximum(Y.sum(0), 1.0))
    mo = p.month_num[cols]
    D = np.column_stack([(mo == m).astype(float) for m in range(2, 13)])
    X = np.column_stack([np.ones(len(cols)), D, ev[cols]])
    return float(np.linalg.lstsq(X, y, rcond=None)[0][-1])


def ev_multipliers(p: Panel, T: int, H: int, shrink: float = 0.5) -> np.ndarray:
    app = p.att.Powertrain_Application.values
    ev = p.macro["EV_Adoption_Index"].values
    b = ev_beta(p, T)
    ref = ev[max(0, T - 11):T + 1].mean()
    out = np.ones((p.S, H))
    rows = app == "EV"
    for h in range(1, H + 1):
        out[rows, h - 1] = np.exp(shrink * b * (ev[min(T + h, p.M - 1)] - ref))
    return out
