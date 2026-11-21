"""Post-blend adjustments for the ei ensemble (prefix ei).

1. Family macro re-levelling and EV-adoption multiplier: frozen copies of macro_adjust.fit_family_models /
   multipliers / ev_beta / ev_multipliers (celeris/models/macro_adjust.py, 2026-11-20 22:00 version), so later
   edits there cannot change the ei results. Same maths, same data <= T.
2. Long-window level anchor. The global GBM reacts too strongly to the last 12 months: regressing the
   log-ratio actual/forecast of the 19-month series total on log(m36/m12) gives +0.29 (pooled over folds). The
   anchor moves each series' horizon total part of the way (in logs) toward a seasonal-adjusted long-window mean:

       anchor(s, t) = mean_{active k in [T-W+1, T]} y(s,k) x si(s, month t) / mean_{active k} si(s, month k)
       F'(s, t)     = F(s, t) x clip(sum_t anchor(s,t) / sum_t F(s,t), 0.3, 3) ** w

   The window starts after the latest customer switch. Series with fewer than `min_months` active months, and
   series with a known permanent level step (Helios India, EV-052), are not anchored (factor 1).
   Everything uses data <= T (leakage rule of celeris/panel.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..panel import Panel
from .baselines import seasonal_index
from .ei_features import _filled

CANDIDATES = ["ISM_Manufacturing_PMI", "New_Vehicle_Orders_Index", "Auto_Production_YoY_Pct"]
LAGS = (1, 2, 3, 4)


# ------------------------------------------------------------------------------ macro (frozen copy)
def _family_index(p: Panel, T: int, fit_months: int = 72):
    lo = max(0, T - fit_months + 1)
    cols = np.arange(lo, T + 1)
    full = p.active[:, cols].all(1) & (p.region != "Middle East & Africa")
    Y = p.history(T, "Y")[:, cols].astype(float)
    Yi = pd.DataFrame(Y.T).interpolate(limit_direction="both").T.values
    out = {}
    for f in pd.Series(p.family).unique():
        rows = full & (p.family == f)
        if rows.sum() >= 10:
            out[f] = Yi[rows].sum(0)
    return cols, out


def fit_family_models(p: Panel, T: int, fit_months: int = 72) -> dict:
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
        X0 = np.column_stack([np.ones(len(y)), D, t])[~ex]
        b0 = np.linalg.lstsq(X0, y[~ex], rcond=None)[0]
        rss0 = float(((y[~ex] - X0 @ b0) ** 2).sum())
        best = None
        for ind in CANDIDATES:
            xall = p.macro[ind].values
            for L in LAGS:
                x = xall[np.clip(cols - L, 0, None)]
                X = np.column_stack([np.ones(len(y)), D, t, x])[~ex]
                b = np.linalg.lstsq(X, y[~ex], rcond=None)[0]
                gain = 1 - float(((y[~ex] - X @ b) ** 2).sum()) / rss0
                if best is None or gain > best[0]:
                    best = (gain, ind, L, float(b[-1]))
        res[f] = dict(partial_r2=best[0], indicator=best[1], lag=best[2], beta=best[3])
    return res


def macro_log_mult(p: Panel, T: int, H: int, min_r2: float = 0.15) -> np.ndarray:
    """[S, H] log multiplier at shrink 1 (scale by the shrink factor before exponentiating)."""
    out = np.zeros((p.S, H))
    for f, m in fit_family_models(p, T).items():
        if m["partial_r2"] < min_r2:
            continue
        x = p.macro[m["indicator"]].values
        L = m["lag"]
        ref = x[max(0, T - L - 11):T - L + 1].mean()
        rows = p.family == f
        for h in range(1, H + 1):
            out[rows, h - 1] = m["beta"] * (x[min(T + h - L, p.M - 1)] - ref)
    return out


def ev_beta(p: Panel, T: int, fit_months: int = 48) -> float:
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


def ev_log_mult(p: Panel, T: int, H: int) -> np.ndarray:
    """[S, H] log EV-adoption multiplier at shrink 1 (EV-only SKUs; 0 elsewhere)."""
    ev = p.macro["EV_Adoption_Index"].values
    b = ev_beta(p, T)
    ref = ev[max(0, T - 11):T + 1].mean()
    out = np.zeros((p.S, H))
    rows = p.att.Powertrain_Application.values == "EV"
    for h in range(1, H + 1):
        out[rows, h - 1] = b * (ev[min(T + h, p.M - 1)] - ref)
    return out


# ------------------------------------------------------------------------------ level anchor
def level_anchor(p: Panel, T: int, H: int, window: int = 48, min_months: int = 6):
    """[S, H] seasonal-adjusted long-window mean forecast and a [S] mask of series the anchor applies to."""
    Yf, known = _filled(p, T)
    si = seasonal_index(p, T)
    act = p.active[:, :T + 1]
    start = np.maximum(np.maximum(p.first, np.where(p.switch_idx >= 0, p.switch_idx, 0)), T - window + 1)
    cols = np.arange(0, T + 1)
    a = act & (cols[None, :] >= start[:, None])
    n = a.sum(1)
    mean = (Yf * a).sum(1) / np.maximum(n, 1)
    des = (si[:, p.month_num[:T + 1] - 1] * a).sum(1) / np.maximum(n, 1)
    base = mean / np.maximum(des, 0.2)
    out = np.zeros((p.S, H))
    for h in range(1, H + 1):
        t = min(T + h, p.M - 1)
        out[:, h - 1] = base * si[:, p.month_num[t] - 1]
    ok = (n >= min_months) & ~(p.helios_step.any(1))
    return out, ok


def anchor_factor(F: np.ndarray, A: np.ndarray, ok: np.ndarray, w: float, valid: np.ndarray | None = None,
                  clip=(0.3, 3.0)) -> np.ndarray:
    """[S] multiplicative factor clip(sum A / sum F) ** w over the horizon months in `valid` ([S, H] bool)."""
    v = np.ones_like(F, dtype=bool) if valid is None else valid
    sf = (F * v).sum(1)
    sa = (A * v).sum(1)
    r = np.where(sf > 0, sa / np.maximum(sf, 1e-9), 1.0)
    r = np.clip(r, *clip) ** w
    return np.where(ok, r, 1.0)


def apply_post(p: Panel, T: int, F: np.ndarray, macro: float = 0.5, ev: float = 1.0, anchor_w: float = 0.2,
               window: int = 48, valid: np.ndarray | None = None) -> np.ndarray:
    """Adjusted [S, H] forecast. `valid` restricts the horizon months used for the anchor ratio (default: months
    inside the series' life, first <= t <= EOL)."""
    H = F.shape[1]
    if valid is None:
        tt = T + np.arange(1, H + 1)[None, :]
        valid = (tt <= p.eol_idx[:, None]) & (tt >= p.first[:, None])
    G = F * np.exp(macro * macro_log_mult(p, T, H) + ev * ev_log_mult(p, T, H))
    if anchor_w > 0:
        A, ok = level_anchor(p, T, H, window)
        G = G * anchor_factor(G, A, ok, anchor_w, valid)[:, None]
    return np.maximum(G, 0.0)
