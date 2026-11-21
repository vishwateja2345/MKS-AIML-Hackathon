"""r2s: nested (leak-free) fitting of combination weights and log-linear post-corrections on the stacking frame.

Scheme ("strict"): for an evaluated backtest origin To, every coefficient is fitted on rows of origins T' < To whose
target month t <= To (actuals known at To). The evaluated fold never contributes to its own coefficients, and no
actual after To is used. For the production forecast at T = 2026-10 the same fit uses all origins < T with t <= T.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from celeris import config as C
from celeris.backtest import wape, bias
from celeris.panel import get_panel

STACK = C.ROOT / "scratch" / "r2s_cache" / "stack.parquet"
MEMBERS = ["ens_tw", "ens_twf2", "ens_twf2b"]


def load_stack(path=STACK) -> pd.DataFrame:
    D = pd.read_parquet(path)
    p = get_panel()
    D["fam"] = p.family[D.s.values]
    D["Date"] = np.array(p.months)[D.t.values]
    return D


def eval_origins(D) -> list[int]:
    p = get_panel()
    return [p.mpos[o] for o in C.BACKTEST_ORIGINS]


def fam_month_wape(d: pd.DataFrame, pred) -> float:
    g = pd.DataFrame({"T": d["T"].values, "t": d.t.values, "f": d.fam.values, "A": d.actual.values,
                      "P": np.asarray(pred)}).groupby(["T", "t", "f"])[["A", "P"]].sum()
    return wape(g.A, g.P)


def metrics(d: pd.DataFrame, pred) -> dict:
    pred = np.asarray(pred, float)
    out = {"WAPE": wape(d.actual, pred), "Bias": bias(d.actual, pred), "FamMonth": fam_month_wape(d, pred)}
    for T in sorted(d["T"].unique()):
        m = d["T"].values == T
        out[d.Origin.values[m][0]] = wape(d.actual.values[m], pred[m])
    return out


def report(label: str, d: pd.DataFrame, pred, ref: float | None = None) -> dict:
    m = metrics(d, pred)
    folds = " ".join(f"{v:.4f}" for k, v in m.items() if k[:2] == "20")
    extra = f"  d={m['WAPE'] - ref:+.4f}" if ref is not None else ""
    print(f"{label:58s} WAPE {m['WAPE']:.4f}{extra}  bias {m['Bias']:+.4f}  fam {m['FamMonth']:.4f}  [{folds}]",
          flush=True)
    return m


# ------------------------------------------------------------------------------------------------ L1 fitting
def fit_l1(A, F, Z, ridge: float = 1e-3, w=None, x0=None, bounds=None, center=None):
    """beta minimising sum w|A - F exp(Z beta)| / sum w A + ridge ||beta - center||^2."""
    A = np.asarray(A, float)
    F = np.asarray(F, float)
    Z = np.asarray(Z, float)
    w = np.ones(len(A)) if w is None else np.asarray(w, float)
    sA = (w * A).sum()
    K = Z.shape[1]
    c = np.zeros(K) if center is None else np.asarray(center, float)

    def obj(b):
        k = np.exp(np.clip(Z @ b, -3, 3))
        fk = F * k
        e = A - fk
        val = (w * np.abs(e)).sum() / sA + ridge * ((b - c) ** 2).sum()
        g = -((w * np.sign(e) * fk) @ Z) / sA + 2 * ridge * (b - c)
        return val, g

    res = minimize(obj, c.copy() if x0 is None else x0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options=dict(maxiter=1000))
    return res.x


def train_mask(D: pd.DataFrame, To: int, min_T: int = 0, max_lag: int | None = None) -> np.ndarray:
    m = (D["T"].values < To) & (D.t.values <= To) & (D["T"].values >= min_T)
    if max_lag is not None:
        m &= D["T"].values >= To - max_lag
    return m


def design(d: pd.DataFrame, feats) -> np.ndarray:
    cols = []
    for f in feats:
        if callable(f):
            cols.append(np.asarray(f(d), float))
        elif "*" in f:                                   # interaction a*b (b a 0/1 or numeric column)
            a, b = f.split("*", 1)
            cols.append(_col(d, a) * _col(d, b))
        else:
            cols.append(_col(d, f))
    return np.column_stack(cols)


def _col(d, name):
    if name in d.columns:
        return d[name].values.astype(float)
    if "z_" + name in d.columns:
        return d["z_" + name].values.astype(float)
    if name.startswith("hb"):                          # horizon bucket dummies hb1 (1-6), hb2 (7-12), hb3 (13-19)
        k = int(name[2:])
        lo, hi = {1: (1, 6), 2: (7, 12), 3: (13, 19)}[k]
        return ((d.h.values >= lo) & (d.h.values <= hi)).astype(float)
    if name.startswith("ic"):                          # intermittency class at T dummies ic0..ic4
        return (d.z_icls.values == int(name[2:])).astype(float)
    if name == "lF":
        return np.log1p(d.z_Fbar.values) - 3.5
    if name == "hn":
        return d.h.values / 19.0
    raise KeyError(name)


def nested_loglin(D: pd.DataFrame, base: str, feats, ridge: float = 1e-3, min_T: int = 0, max_lag=None,
                  clip=(0.5, 2.0), weight=None, verbose=False, eval_T=None, center=None, bounds=None):
    """Nested log-linear correction of column `base`. Returns (pred for eval rows, eval frame, betas)."""
    eval_T = eval_T or eval_origins(D)
    ev = D[D["T"].isin(eval_T)]
    pred = np.empty(len(ev))
    betas = {}
    for To in eval_T:
        tr = D[train_mask(D, To, min_T, max_lag)]
        Z = design(tr, feats)
        w = None if weight is None else weight(tr, To)
        b = fit_l1(tr.actual.values, tr[base].values, Z, ridge=ridge, w=w, center=center, bounds=bounds)
        betas[To] = b
        m = ev["T"].values == To
        e = ev[m]
        pred[m] = e[base].values * np.clip(np.exp(design(e, feats) @ b), clip[0], clip[1])
    if verbose:
        p = get_panel()
        for To, b in betas.items():
            print("    ", p.months[To], dict(zip([f if isinstance(f, str) else "fn" for f in feats], np.round(b, 3))))
    return pred, ev, betas


def apply_loglin(d: pd.DataFrame, base: str, feats, beta, clip=(0.5, 2.0)) -> np.ndarray:
    return d[base].values * np.clip(np.exp(design(d, feats) @ beta), clip[0], clip[1])


# ------------------------------------------------------------------------------------------------ blends
def fit_blend(A, Fm: np.ndarray, w=None, x0=None, ridge: float = 0.0, prior=None):
    """Non-negative weights (no sum constraint) minimising sum w|A - Fm @ c| / sum w A (+ ridge to prior)."""
    A = np.asarray(A, float)
    w = np.ones(len(A)) if w is None else w
    sA = (w * A).sum()
    K = Fm.shape[1]
    pr = np.full(K, 1.0 / K) if prior is None else np.asarray(prior, float)

    def obj(c):
        f = Fm @ c
        e = A - f
        val = (w * np.abs(e)).sum() / sA + ridge * ((c - pr) ** 2).sum()
        g = -((w * np.sign(e)) @ Fm) / sA + 2 * ridge * (c - pr)
        return val, g

    res = minimize(obj, pr.copy() if x0 is None else x0, jac=True, method="L-BFGS-B",
                   bounds=[(0, None)] * K, options=dict(maxiter=1000))
    return res.x


def fit_l1_agg(A, F, Z, groups, lam: float = 0.5, ridge: float = 1e-3, x0=None):
    """beta minimising  sum|A - F k| / sum A  +  lam * sum_g |A_g - sum_g F k| / sum A  + ridge ||beta||^2,
    k = exp(Z beta); groups = integer group id per row (e.g. origin x month x family): row WAPE plus an aggregate
    (planner-level) WAPE term."""
    A = np.asarray(A, float)
    F = np.asarray(F, float)
    Z = np.asarray(Z, float)
    g = np.asarray(groups)
    G = g.max() + 1
    sA = A.sum()
    Ag = np.bincount(g, weights=A, minlength=G)
    K = Z.shape[1]

    def obj(b):
        k = np.exp(np.clip(Z @ b, -3, 3))
        fk = F * k
        e = A - fk
        eg = Ag - np.bincount(g, weights=fk, minlength=G)
        val = np.abs(e).sum() / sA + lam * np.abs(eg).sum() / sA + ridge * (b ** 2).sum()
        sg = np.sign(eg)[g]
        grad = -((np.sign(e) + lam * sg) * fk) @ Z / sA + 2 * ridge * b
        return val, grad

    res = minimize(obj, np.zeros(K) if x0 is None else x0, jac=True, method="L-BFGS-B", options=dict(maxiter=1000))
    return res.x


def nested_loglin_agg(D: pd.DataFrame, base: str, feats, lam: float = 0.5, ridge: float = 1e-3, clip=(0.5, 2.0),
                      eval_T=None, keys=("T", "t", "fam")):
    eval_T = eval_T or eval_origins(D)
    ev = D[D["T"].isin(eval_T)]
    pred = np.empty(len(ev))
    betas = {}
    for To in eval_T:
        tr = D[train_mask(D, To)]
        grp = tr.groupby(list(keys)).ngroup().values
        b = fit_l1_agg(tr.actual.values, tr[base].values, design(tr, feats), grp, lam=lam, ridge=ridge)
        betas[To] = b
        m = ev["T"].values == To
        pred[m] = apply_loglin(ev[m], base, feats, b, clip)
    return pred, ev, betas


def fit_l1_multi(A, F, Z, group_sets, lams, ridge: float = 1e-3, x0=None):
    """Row WAPE + sum_j lam_j x aggregate WAPE over group_sets[j] (integer group ids per row) + ridge."""
    A = np.asarray(A, float)
    F = np.asarray(F, float)
    Z = np.asarray(Z, float)
    sA = A.sum()
    gs = [np.asarray(g) for g in group_sets]
    Ags = [np.bincount(g, weights=A, minlength=g.max() + 1) for g in gs]
    K = Z.shape[1]

    def obj(b):
        k = np.exp(np.clip(Z @ b, -3, 3))
        fk = F * k
        e = A - fk
        val = np.abs(e).sum() / sA + ridge * (b ** 2).sum()
        w = np.sign(e)
        for g, Ag, lam in zip(gs, Ags, lams):
            eg = Ag - np.bincount(g, weights=fk, minlength=len(Ag))
            val += lam * np.abs(eg).sum() / sA
            w = w + lam * np.sign(eg)[g]
        grad = -(w * fk) @ Z / sA + 2 * ridge * b
        return val, grad

    res = minimize(obj, np.zeros(K) if x0 is None else x0, jac=True, method="L-BFGS-B", options=dict(maxiter=1000))
    return res.x
