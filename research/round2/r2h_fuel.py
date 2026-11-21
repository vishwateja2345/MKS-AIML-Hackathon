"""r2h: fuel-price driver of Aftermarket demand (relative to the other channels), estimated like
celeris.models.macro_adjust on data <= T only.

Aftermarket parts follow miles driven, which fall when fuel is expensive; OEM / Tier-1 demand follows vehicle
production instead. The global model and the family macro multiplier do not separate channels, so the Aftermarket
share of the forecast misses the fuel cycle: across 10 backtest origins the Aftermarket relative error is -0.9
correlated with the change of the fuel index over the forecast window (it is known for the whole window).

At origin T:
  1. fixed-composition monthly totals (series active over the whole fit window, Middle East & Africa excluded) of
     Aftermarket and of the other channels, interpolated training target, last `fit_months` months <= T;
  2. OLS of log(Aftermarket / other) on month dummies + linear trend + Fuel_Price_Index(t - L), COVID months excluded;
     lag L in 0..6 chosen by fit at T;
  3. Aftermarket rows: multiplier exp(shrink * beta * (fuel(t - L) - mean fuel over the 12 months ending at T - L)).
     Other channels are unchanged. Nothing reads actuals after T (leakage rule of celeris/panel.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from celeris.panel import Panel

IND = "Fuel_Price_Index"
LAGS = tuple(range(0, 7))
_CACHE: dict = {}


def fit_fuel(p: Panel, T: int, fit_months: int = 72, channel: str = "Aftermarket") -> dict:
    key = (id(p), T, fit_months, channel)
    if key in _CACHE:
        return _CACHE[key]
    lo = max(0, T - fit_months + 1)
    cols = np.arange(lo, T + 1)
    ch = p.att.Sales_Channel.values
    full = p.active[:, cols].all(1) & (p.region != "Middle East & Africa")
    Y = pd.DataFrame(p.history(T, "Y")[:, cols].astype(float).T).interpolate(limit_direction="both").T.values
    a = np.maximum(Y[full & (ch == channel)].sum(0), 1.0)
    o = np.maximum(Y[full & (ch != channel)].sum(0), 1.0)
    y = np.log(a / o)
    months = np.array(p.months)[cols]
    mo = p.month_num[cols]
    ex = (months >= "2020-02") & (months <= "2020-09")
    D = np.column_stack([(mo == m).astype(float) for m in range(2, 13)])
    t = np.arange(len(cols), dtype=float)
    X0 = np.column_stack([np.ones(len(cols)), D, t])[~ex]
    b0 = np.linalg.lstsq(X0, y[~ex], rcond=None)[0]
    rss0 = float(((y[~ex] - X0 @ b0) ** 2).sum())
    best = None
    xall = p.macro[IND].values
    for L in LAGS:
        x = xall[np.clip(cols - L, 0, None)]
        X = np.column_stack([np.ones(len(cols)), D, t, x])[~ex]
        b = np.linalg.lstsq(X, y[~ex], rcond=None)[0]
        gain = 1 - float(((y[~ex] - X @ b) ** 2).sum()) / rss0
        if best is None or gain > best["partial_r2"]:
            best = dict(partial_r2=gain, lag=L, beta=float(b[-1]))
    best["n_series"] = int((full & (ch == channel)).sum())
    _CACHE[key] = best
    return best


def fuel_multipliers(p: Panel, T: int, H: int, shrink: float = 1.0, channel: str = "Aftermarket",
                     min_r2: float = 0.1, fit_months: int = 72) -> np.ndarray:
    """[S, H] multiplier (1 outside `channel`)."""
    m = fit_fuel(p, T, fit_months, channel)
    out = np.ones((p.S, H))
    if m["partial_r2"] < min_r2:
        return out
    x = p.macro[IND].values
    L = m["lag"]
    ref = x[max(0, T - L - 11):T - L + 1].mean()
    rows = p.att.Sales_Channel.values == channel
    for h in range(1, H + 1):
        out[rows, h - 1] = np.exp(shrink * m["beta"] * (x[min(T + h - L, p.M - 1)] - ref))
    return out
