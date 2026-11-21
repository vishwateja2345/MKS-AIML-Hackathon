"""Stack of model families (recipe v4): our corrected LightGBM ensemble plus the external structural and dynamic-factor forecasts.

    final = sum_i w_i * component_i      w_i >= 0, sum w_i = 1

Production uses equal weights: out of sample they scored a better row WAPE than weights fitted on earlier origins in every fold
(research/round4/r4_stack_variants.py), so nothing is estimated. fit_weights() keeps the fitted alternative: it minimises, on
calibration rows of EARLIER origins whose target month is known at the forecast origin (the same rule as the correction in
correction.py), the row WAPE plus LAM_FAM x the family-month WAPE plus LAM_TOT x the total-month WAPE. Components that have no
forecast for a row (a series the external solution does not model) fall back to our corrected forecast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..panel import Panel
from . import correction, external

EXTERNAL = ["fable_structural", "astra_dynamic_factors", "astra_cadence"]
NAMES = ["ours"] + EXTERNAL
MIN_ROWS = 20000          # fewer earlier rows: equal weights
FITTED = False            # production: equal weights
LAM_FAM, LAM_TOT = correction.LAM_FAM, correction.LAM_TOT


def equal_weights() -> np.ndarray:
    return np.full(len(NAMES), 1.0 / len(NAMES))


def table(p: Panel, ours_all: pd.DataFrame) -> pd.DataFrame:
    """ours_all: Origin, s, t, h, actual, ours at every calibration origin -> the same rows with every component."""
    ext = external.component_frame(p)[["Origin", "s", "t"] + EXTERNAL]
    d = ours_all.merge(ext, on=["Origin", "s", "t"], how="left")
    for c in EXTERNAL:
        d[c] = d[c].fillna(d["ours"])
    d["T"] = d.Origin.map(p.mpos).astype(int)
    d["fam"] = np.asarray(p.family)[d.s.values]
    return d


def fit_weights(d: pd.DataFrame, T: int) -> np.ndarray:
    """Weights over NAMES from the rows of origins before T with target months known at T."""
    tr = d[(d["T"] < T) & (d.t <= T) & d.actual.notna()]
    n = len(NAMES)
    if len(tr) < MIN_ROWS:
        return np.full(n, 1.0 / n)
    A = tr.actual.values.astype(float)
    Z = np.stack([np.clip(tr[c].values.astype(float), 0, None) for c in NAMES])
    g_tot = pd.factorize(tr.Origin.astype(str) + "|" + tr.t.astype(str))[0]
    g_fam = pd.factorize(tr.Origin.astype(str) + "|" + tr.t.astype(str) + "|" + tr.fam.astype(str))[0]
    A_tot, A_fam = np.bincount(g_tot, weights=A), np.bincount(g_fam, weights=A)
    total = A.sum()

    def softmax(th):
        w = np.exp(th - th.max())
        return w / w.sum()

    def obj(th):
        f = softmax(th) @ Z
        v = np.abs(A - f).sum()
        v += LAM_FAM * np.abs(A_fam - np.bincount(g_fam, weights=f)).sum()
        v += LAM_TOT * np.abs(A_tot - np.bincount(g_tot, weights=f)).sum()
        return v / total

    r = minimize(obj, np.zeros(n), method="Powell", options=dict(xtol=1e-3, ftol=1e-7, maxiter=4000))
    return softmax(r.x)


def blend(w: np.ndarray, parts: dict) -> np.ndarray:
    """Weighted sum of the components (dict name -> array), NaN components replaced by `ours`."""
    ours = np.clip(np.asarray(parts["ours"], float), 0, None)
    out = w[0] * ours
    for wi, name in zip(w[1:], NAMES[1:]):
        x = np.asarray(parts[name], float)
        out = out + wi * np.where(np.isnan(x), ours, np.clip(x, 0, None))
    return out
