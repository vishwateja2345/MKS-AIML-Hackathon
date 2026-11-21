"""Round 3: strictly nested evaluation of correction variants on the cached calibration frame (r3_frame.py).

For every backtest origin To the coefficients are fitted on calibration rows of origins T < To whose target month
t <= To (only actuals known at To), exactly like celeris.models.correction.fit, and applied to the rows of To.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from celeris import config as C  # noqa: E402
from celeris.models import correction as K  # noqa: E402

CACHE = ROOT / "scratch" / "r3_cache"


def month_index(m: str) -> int:
    return (int(m[:4]) - 2019) * 12 + int(m[5:]) - 1


BT_T = [month_index(o) for o in C.BACKTEST_ORIGINS]


def load_cal() -> pd.DataFrame:
    return pd.read_parquet(CACHE / "cal.parquet")


def wape(a, f) -> float:
    a, f = np.asarray(a, float), np.asarray(f, float)
    return float(np.abs(a - f).sum() / a.sum())


def fit_l1w(A, F, Z, group_sets=(), lams=(), ridge=K.RIDGE, w=None, clip=3.0):
    """Weighted version of correction.fit_l1: min sum w|A - F k| / sum wA + sum_j lam_j sum_g wg |A_g - (F k)_g| / sum wA."""
    A, F, Z = (np.asarray(x, float) for x in (A, F, Z))
    w = np.ones_like(A) if w is None else np.asarray(w, float)
    sA = (w * A).sum()
    gs = [np.asarray(g) for g in group_sets]
    Ags = [np.bincount(g, weights=A, minlength=g.max() + 1) for g in gs]
    wgs = [np.bincount(g, weights=w, minlength=g.max() + 1) / np.maximum(np.bincount(g, minlength=g.max() + 1), 1) for g in gs]

    def obj(b):
        fk = F * np.exp(np.clip(Z @ b, -clip, clip))
        e = A - fk
        val = (w * np.abs(e)).sum() / sA + ridge * (b ** 2).sum()
        gw = w * np.sign(e)
        for g, Ag, wg, lam in zip(gs, Ags, wgs, lams):
            eg = Ag - np.bincount(g, weights=fk, minlength=len(Ag))
            val += lam * (wg * np.abs(eg)).sum() / sA
            gw = gw + lam * (wg * np.sign(eg))[g]
        return val, -(gw * fk) @ Z / sA + 2 * ridge * b

    res = minimize(obj, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=1000))
    return res.x


def groups(tr: pd.DataFrame):
    g_fam = tr.groupby(["T", "t", "fam"], observed=True).ngroup().values
    g_tot = tr.groupby(["T", "t"], observed=True).ngroup().values
    return g_fam, g_tot


def run_nested(cal: pd.DataFrame, make_Z, lam_fam=K.LAM_FAM, lam_tot=K.LAM_TOT, ridge=K.RIDGE, recency_hl=None,
               verbose=False, origins=None, clip=K.CLIP):
    """make_Z(df) -> 2-D array of signals for the rows of df (no look-ahead inside make_Z: it only sees one frame).
    Returns dict(pooled WAPE, per-fold, family-month, total-month, preds frame)."""
    outs = []
    for T in (BT_T if origins is None else origins):
        tr = cal[(cal["T"] < T) & (cal.t <= T)]
        ev = cal[cal["T"] == T]
        Ztr, Zev = make_Z(tr), make_Z(ev)
        w = None if recency_hl is None else 0.5 ** ((T - tr["T"].values) / recency_hl)
        g_fam, g_tot = groups(tr)
        b = fit_l1w(tr.actual.values, tr.base.values, Ztr, [g_fam, g_tot], [lam_fam, lam_tot], ridge, w)
        f = ev.base.values * np.clip(np.exp(Zev @ b), clip[0], clip[1])
        outs.append(pd.DataFrame({"T": T, "s": ev.s.values, "t": ev.t.values, "h": ev.h.values, "actual": ev.actual.values,
                                  "fam": ev.fam.values, "pred": f, "base": ev.base.values}))
        if verbose:
            print(f"   T={T} beta={np.round(b, 3)}", flush=True)
    r = pd.concat(outs, ignore_index=True)
    return summarize(r)


def summarize(r: pd.DataFrame) -> dict:
    out = {"wape": wape(r.actual, r.pred), "bias": float((r.pred.sum() - r.actual.sum()) / r.actual.sum()),
           "folds": {int(T): round(wape(g.actual, g.pred), 4) for T, g in r.groupby("T")}}
    fm = r.groupby(["T", "t", "fam"], observed=True)[["actual", "pred"]].sum()
    tm = r.groupby(["T", "t"], observed=True)[["actual", "pred"]].sum()
    out["fam_month"] = wape(fm.actual, fm.pred)
    out["tot_month"] = wape(tm.actual, tm.pred)
    out["preds"] = r
    return out


def line(name, res):
    f = res["folds"]
    return (f"{name:46s} WAPE {res['wape']:.4f}  fam-m {res['fam_month']:.4f}  tot-m {res['tot_month']:.4f}  bias {res['bias']:+.4f}  "
            + " ".join(f"{v:.4f}" for v in f.values()))
