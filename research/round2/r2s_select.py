"""r2s: fully nested model selection for the post-correction.

Level 1 (coefficients): for origin T', beta is fitted on rows of origins T'' < T' with target month t <= T'
(strict: only actuals known at T').
Level 2 (which candidate = signal set / hyperparameters): for an evaluated backtest origin To, every candidate is
scored on the level-1 predictions of earlier origins T' < To, restricted to rows with t <= To (actuals known at To).
The candidate with the lowest inner WAPE is used for To. No actual after To enters either level.

`lofo_select` is the looser alternative allowed by the rules: the candidate for fold k is the one with the lowest
level-1 WAPE on the other backtest folds.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from celeris.backtest import wape

import r2s_nested as N


def strict_preds(D: pd.DataFrame, base: str, feats, ridge: float = 1e-3, clip=(0.5, 2.0), min_T: int = 0,
                 weight=None, origins=None, return_betas: bool = False):
    """Level-1 nested predictions for every row of every origin in `origins` (default all origins in D).
    Origins without earlier training rows keep the base forecast."""
    Ts = sorted(D["T"].unique()) if origins is None else sorted(origins)
    pred = D[base].values.astype(float).copy()
    betas = {}
    Tv = D["T"].values
    for To in Ts:
        trm = N.train_mask(D, To, min_T)
        if trm.sum() < 1000:
            continue
        tr = D[trm]
        w = None if weight is None else weight(tr, To)
        b = N.fit_l1(tr.actual.values, tr[base].values, N.design(tr, feats), ridge=ridge, w=w)
        betas[To] = b
        m = Tv == To
        pred[m] = N.apply_loglin(D[m], base, feats, b, clip)
    return (pred, betas) if return_betas else pred


def inner_mask(D: pd.DataFrame, To: int, min_T: int = 0) -> np.ndarray:
    return (D["T"].values < To) & (D.t.values <= To) & (D["T"].values >= min_T)


def forward_select(D: pd.DataFrame, cand_preds: dict, eval_T, min_inner_T: int = 0, verbose: bool = True):
    """cand_preds: name -> level-1 predictions (aligned with D). Returns (pred on eval rows, eval frame, choices)."""
    ev_m = D["T"].isin(eval_T).values
    ev = D[ev_m]
    out = np.empty(ev_m.sum())
    choice = {}
    A = D.actual.values
    for To in eval_T:
        im = inner_mask(D, To, min_inner_T)
        sc = {k: np.abs(A[im] - v[im]).sum() / A[im].sum() for k, v in cand_preds.items()}
        best = min(sc, key=sc.get)
        choice[To] = (best, sc[best])
        m = ev["T"].values == To
        out[m] = cand_preds[best][ev_m][m]
        if verbose:
            top = sorted(sc.items(), key=lambda kv: kv[1])[:3]
            print(f"    fold T={To}: chose {best}  inner {sc[best]:.4f}   top3 {[(k, round(v, 4)) for k, v in top]}",
                  flush=True)
    return out, ev, choice


def lofo_select(D: pd.DataFrame, cand_preds: dict, eval_T, verbose: bool = True):
    ev_m = D["T"].isin(eval_T).values
    ev = D[ev_m]
    out = np.empty(ev_m.sum())
    choice = {}
    A = ev.actual.values
    Tv = ev["T"].values
    for To in eval_T:
        om = Tv != To
        sc = {k: np.abs(A[om] - v[ev_m][om]).sum() / A[om].sum() for k, v in cand_preds.items()}
        best = min(sc, key=sc.get)
        choice[To] = best
        m = Tv == To
        out[m] = cand_preds[best][ev_m][m]
        if verbose:
            print(f"    LOFO fold T={To}: chose {best} ({sc[best]:.4f})", flush=True)
    return out, ev, choice


def topk_average(D: pd.DataFrame, cand_preds: dict, eval_T, k: int = 3, min_inner_T: int = 0, geometric=False):
    """Average of the k best candidates by inner (strict) score, per evaluated fold."""
    ev_m = D["T"].isin(eval_T).values
    ev = D[ev_m]
    out = np.empty(ev_m.sum())
    A = D.actual.values
    for To in eval_T:
        im = inner_mask(D, To, min_inner_T)
        sc = {kk: np.abs(A[im] - v[im]).sum() / A[im].sum() for kk, v in cand_preds.items()}
        top = sorted(sc, key=sc.get)[:k]
        m = ev["T"].values == To
        P = np.vstack([cand_preds[n][ev_m][m] for n in top])
        out[m] = np.exp(np.log(P + 1e-6).mean(0)) if geometric else P.mean(0)
    return out, ev
