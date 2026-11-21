"""r2h: nested evaluation helpers for last-mile post-processing of backtest predictions.

A *corrector* is a pair (fit(train_rows) -> state, apply(state, test_rows) -> new prediction column). Every scheme
fits on rows that are not the evaluated fold:

  lofo     the other production folds (5-fold leave-one-fold-out; windows overlap, so mildly optimistic)
  forward  every fold with an earlier origin (3 early refits 2021-09/2022-03/2022-09 + earlier production folds)
  strict   like forward, but only rows whose target month is <= the evaluated origin T: the correction uses no
           actual after T, i.e. exactly what is available when forecasting from T (fully leak-free)
  purged   the other production folds, dropping every row whose target month lies inside the evaluated fold's
           window [T+1, T+19]: no actual month is shared between fit and evaluation (purged LOFO)
  purged8  purged, also using the 3 early refits
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PROD = ["2023-03", "2023-09", "2024-03", "2024-09", "2025-03"]


def wape(a, f) -> float:
    a, f = np.asarray(a, float), np.asarray(f, float)
    return float(np.abs(a - f).sum() / a.sum())


def bias(a, f) -> float:
    a, f = np.asarray(a, float), np.asarray(f, float)
    return float((f - a).sum() / a.sum())


def train_mask(r: pd.DataFrame, o: str, scheme: str) -> np.ndarray:
    if scheme == "lofo":
        return (r.Origin.isin(PROD) & (r.Origin != o)).values
    if scheme == "forward":
        return (r.Origin < o).values
    if scheme == "forward5":                       # earlier production folds only (first fold: no correction)
        return (r.Origin.isin(PROD) & (r.Origin < o)).values
    T = int(r.loc[r.Origin == o, "T"].iloc[0])
    if scheme == "strict":
        return ((r.Origin < o) & (r.t <= T)).values
    if scheme == "strict5":
        return (r.Origin.isin(PROD) & (r.Origin < o) & (r.t <= T)).values
    if scheme in ("purged", "purged8"):
        pool = r.Origin.isin(PROD) if scheme == "purged" else pd.Series(True, index=r.index)
        return (pool & (r.Origin != o) & ((r.t <= T) | (r.t > T + 19))).values
    raise ValueError(scheme)


def nested(r: pd.DataFrame, fit, apply, scheme: str = "forward", col: str = "final", out: str | None = None,
           folds=PROD) -> np.ndarray:
    """Return a copy of r[col] where each evaluated fold is replaced by apply(fit(train), fold rows)."""
    pred = r[col].values.astype(float).copy()
    for o in folds:
        te = (r.Origin == o).values
        tr = train_mask(r, o, scheme)
        if not tr.any():
            continue                               # nothing known yet: keep the uncorrected prediction
        state = fit(r[tr])
        pred[te] = apply(state, r[te])
    if out:
        r[out] = pred
    return pred


def report(r: pd.DataFrame, cols, base: str = "final", folds=PROD) -> pd.DataFrame:
    rp = r[r.Origin.isin(folds)]
    rows = {}
    for c in cols:
        d = {"WAPE": wape(rp.actual, rp[c]), "Bias": bias(rp.actual, rp[c])}
        d["dWAPE_1e4"] = 1e4 * (d["WAPE"] - wape(rp.actual, rp[base]))
        for o, g in rp.groupby("Origin"):
            d[f"d_{o}"] = 1e4 * (wape(g.actual, g[c]) - wape(g.actual, g[base]))
        agg = rp.groupby(["Origin", "Date", "Product_Family"])[["actual", c]].sum()
        d["fam_month"] = wape(agg.actual, agg[c])
        d["folds_better"] = int(sum(d[f"d_{o}"] < 0 for o in folds))
        rows[c] = d
    return pd.DataFrame(rows).T


def wmedian(x, w) -> float:
    x, w = np.asarray(x, float), np.asarray(w, float)
    if len(x) == 0 or w.sum() <= 0:
        return 1.0
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w)
    return float(x[np.searchsorted(c, 0.5 * c[-1])])
