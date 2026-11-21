"""Rolling-origin backtest with the real task's 19-month horizon."""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
from . import config as C
from . import structure as ST
from . import models as M


def metrics(F: np.ndarray, A: np.ndarray, mask: np.ndarray | None = None) -> dict:
    ok = ~np.isnan(A) & ~np.isnan(F)
    if mask is not None:
        ok &= mask
    a = A[ok]
    f = F[ok]
    tot = a.sum()
    return dict(wape=float(np.abs(f - a).sum() / tot) if tot > 0 else np.nan,
                bias=float((f - a).sum() / tot) if tot > 0 else np.nan, actual=float(tot), n=int(ok.sum()))


def run_fold(pn, origin: str, H: int = C.H_FC, with_gbm: bool = True, struct_kw: dict | None = None, log=print):
    T0 = C.ym_to_t(origin) + 1
    D = pn.D
    A = np.full((pn.S, H), np.nan)
    hi = min(T0 + H, C.T_HIST)
    A[:, :hi - T0] = D[:, T0:hi]
    exists = pn.keys["first"].values < T0
    t0 = time.time()
    fit = ST.fit_structure(pn, T0, **(struct_kw or {}))
    F = {"Structural model": ST.forecast(pn, fit, H)}
    F["Seasonal naive"] = M.seasonal_naive(D, T0, H)
    F["Moving average (12m)"] = M.moving_average(D, T0, H)
    F["Croston"] = M.croston(D, T0, H, "croston")
    F["SBA (Croston bias-corrected)"] = M.croston(D, T0, H, "sba")
    F["TSB"] = M.croston(D, T0, H, "tsb")
    if with_gbm:
        g, _, n = M.gbm_fit_predict(pn, T0, H)
        g = np.where(np.isnan(g), F["Structural model"], g)       # series too young for the ML features
        F["Global GBM"] = g
    log(f"  fold origin {origin}: {time.time() - t0:.1f}s")
    return dict(origin=origin, T0=T0, A=A, F=F, exists=exists, fit=fit)


def summarise(folds: list, pn, weights: dict | None = None) -> dict:
    """Metric tables by model x (overall | family | region | horizon), pooled over folds."""
    k = pn.keys
    fam = k["family"].to_numpy(dtype=object)
    reg = k["Region"].to_numpy(dtype=object)
    models = list(folds[0]["F"].keys())
    rows = []
    for mname in models:
        for fo in folds:
            F, A, ex = fo["F"][mname], fo["A"], fo["exists"]
            base = ex[:, None] & np.ones_like(A, bool)
            rows.append(dict(model=mname, origin=fo["origin"], dim="overall", key="All", **metrics(F, A, base)))
            for f in sorted(set(fam)):
                rows.append(dict(model=mname, origin=fo["origin"], dim="family", key=f,
                                 **metrics(F, A, base & (fam == f)[:, None])))
            for r in C.REGIONS:
                rows.append(dict(model=mname, origin=fo["origin"], dim="region", key=r,
                                 **metrics(F, A, base & (reg == r)[:, None])))
            for h in range(A.shape[1]):
                m = np.zeros_like(A, bool)
                m[:, h] = True
                rows.append(dict(model=mname, origin=fo["origin"], dim="horizon", key=h + 1, **metrics(F, A, base & m)))
    det = pd.DataFrame(rows)
    # pool folds: WAPE = sum|e| / sum actual
    det["abs"] = det["wape"] * det["actual"]
    det["sgn"] = det["bias"] * det["actual"]
    pooled = det.groupby(["model", "dim", "key"], sort=False).agg(abs=("abs", "sum"), sgn=("sgn", "sum"),
                                                                    actual=("actual", "sum"), n=("n", "sum")).reset_index()
    pooled["wape"] = pooled["abs"] / pooled["actual"]
    pooled["bias"] = pooled["sgn"] / pooled["actual"]
    return dict(by_fold=det.drop(columns=["abs", "sgn"]), pooled=pooled.drop(columns=["abs", "sgn"]))


def best_blend(folds: list, a: str = "Structural model", b: str = "Global GBM"):
    """Weight w in w*a + (1-w)*b that minimises pooled WAPE over the folds."""
    best = (None, np.inf)
    for w in np.linspace(0, 1, 11):
        num = den = 0.0
        for fo in folds:
            F = w * fo["F"][a] + (1 - w) * fo["F"][b]
            m = metrics(F, fo["A"], fo["exists"][:, None] & np.ones_like(fo["A"], bool))
            num += m["wape"] * m["actual"]
            den += m["actual"]
        if num / den < best[1]:
            best = (float(w), num / den)
    return best
