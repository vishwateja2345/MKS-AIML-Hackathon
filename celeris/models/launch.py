"""Launch-curve model for young series and new SKUs.

New SKUs ramp up over about 18 months (median ratio to the steady level: 0.12 in the launch month, 0.5 after
4 months, 0.75 after 8, ~1.0 after 18; measured on 116 SKUs launched 2020-2024). A series with only a few
months of history is still on that curve, so its recent average understates what it will sell. This model
estimates the steady level from the observed months, then follows the curve forward:

    steady = sum(y_k for observed k) / sum(ramp_k for observed k)          (k = months since launch)
    forecast(T+h) = steady x ramp(age_T + h) x seasonal index (region x family)

The ramp curve is learned from data <= T only (SKUs whose first 24 months are observed by T).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..panel import Panel
from .structural import _filled


def ramp_curve(p: Panel, T: int, horizon: int = 48, min_ref: int = 24) -> np.ndarray:
    """Median ratio of SKU-level demand k months after launch to its months 12-23 average (data <= T)."""
    Yf, known = _filled(p, T)
    att = p.att
    rows = []
    for sku, idx in att.groupby("SKU_ID").groups.items():
        idx = np.asarray(idx)
        L = int(p.launch_idx[idx[0]])
        if L < 1 or L + min_ref - 1 > T:
            continue
        tot = Yf[idx, :].sum(0)
        ref = tot[L + 12:L + min_ref].mean()
        if ref <= 0:
            continue
        v = np.full(horizon, np.nan)
        upto = min(horizon, T - L + 1)
        v[:upto] = tot[L:L + upto] / ref
        rows.append(v)
    if len(rows) < 10:
        k = np.arange(horizon)
        return np.clip(1 - np.exp(-k / 6.0), 0.1, 1.0)
    R = np.nanmedian(np.vstack(rows), axis=0)
    R = pd.Series(R).rolling(3, center=True, min_periods=1).mean().ffill().values
    R = np.maximum.accumulate(np.clip(R, 0.05, None))       # ramps do not go down
    return np.clip(R / np.nanmean(R[18:30]) if np.isfinite(R[18:30]).all() else R, 0.05, 1.2)


def predict(p: Panel, T: int, H: int, max_age: int = 24) -> np.ndarray:
    Yf, known = _filled(p, T)
    ramp = ramp_curve(p, T)
    S = p.S
    out = np.zeros((S, H))
    # seasonal index per region x family from the last 3 years (data <= T)
    from .baselines import seasonal_index
    si = seasonal_index(p, T)
    age_T = T - p.first
    young = (age_T >= 0) & (age_T < max_age)
    for s in np.flatnonzero(young):
        f = p.first[s]
        ks = np.arange(0, T - f + 1)
        obs = known[s, f:T + 1]
        if obs.sum() == 0:
            continue
        rk = ramp[np.minimum(ks, len(ramp) - 1)]
        sidx = si[s, p.month_num[f:T + 1] - 1]
        steady = Yf[s, f:T + 1][obs].sum() / max((rk * sidx)[obs].sum(), 1e-6)
        for h in range(1, H + 1):
            k = min(age_T[s] + h, len(ramp) - 1)
            m = p.month_num[min(T + h, p.M - 1)]
            out[s, h - 1] = steady * ramp[k] * si[s, m - 1]
    return out


def is_young(p: Panel, T: int, max_age: int = 24) -> np.ndarray:
    age_T = T - p.first
    return (age_T >= 0) & (age_T < max_age)
