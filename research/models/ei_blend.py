"""Nested ensemble selection for the backtest library (prefix ei).

Members are saved backtest predictions (outputs/backtest/preds_<name>.parquet). Weights are non-negative and sum
to one; they are chosen by Caruana-style greedy forward selection with replacement on the WAPE objective
(sum |actual - blend| / sum actual), optionally per segment (horizon bucket, intermittency class, ...), with the
segment weights shrunk toward the global weights.

Evaluation never sees the scored fold:
  lofo    weights for fold k are chosen on the other four folds (5-fold number; note the 19-month windows of
          neighbouring folds overlap in calendar time, so this is not strictly out-of-time),
  fwd     weights for fold k are chosen on the folds before k,
  strict  weights for fold k (origin T_k) are chosen on earlier folds' rows whose target month is <= T_k, i.e.
          only on actuals known at T_k (fully leakage-free; fold 1 uses `prior`).
The final weights (for the production forecast) are chosen on all folds.

Usage
    from celeris.models import ei_blend as B
    df = B.library(["gbm_v2", "ei_twf2", ...])
    w = B.select(df, members)                        # {segment: {member: weight}}
    df["blend"] = B.apply(df, w)
    B.nested(df, members, scheme="lofo")              # Series of out-of-fold blended predictions
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..backtest import load_preds, wape
from ..panel import Panel, get_panel


def library(names, panel: Panel | None = None) -> pd.DataFrame:
    p = panel or get_panel()
    df = load_preds(list(names), p)
    df["hb"] = pd.cut(df.h, [0, 6, 12, 19], labels=["h01-06", "h07-12", "h13-19"]).astype(str)
    return df


def segment(df: pd.DataFrame, how: str | None) -> np.ndarray:
    if how is None or how == "all":
        return np.full(len(df), "all", dtype=object)
    cols = how.split("+")
    out = df[cols[0]].astype(str).values
    for c in cols[1:]:
        out = out + "|" + df[c].astype(str).values
    return out


def greedy(a: np.ndarray, F: np.ndarray, n_iter: int = 40, init: np.ndarray | None = None) -> np.ndarray:
    """Caruana ensemble selection with replacement minimising sum |a - F w|. Returns weights summing to 1."""
    k = F.shape[1]
    counts = np.zeros(k) if init is None else init.astype(float).copy()
    cur = np.zeros(len(a)) if init is None else F @ (counts / max(counts.sum(), 1e-12))
    n0 = counts.sum()
    for it in range(n_iter):
        n = n0 + it
        # candidate blends: (n * cur + F_j) / (n + 1)
        best, bj = np.inf, 0
        for j in range(k):
            e = np.abs(a - (n * cur + F[:, j]) / (n + 1)).sum()
            if e < best:
                best, bj = e, j
        cur = (n * cur + F[:, bj]) / (n + 1)
        counts[bj] += 1
    return counts / counts.sum()


def select(df: pd.DataFrame, members, how: str | None = None, n_iter: int = 40, shrink: float = 0.0,
           min_rows: int = 2000) -> dict:
    """Weights per segment. Segments with < min_rows rows use the global weights; `shrink` in [0, 1] mixes the
    segment weights with the global ones (weight on global)."""
    a = df.actual.values.astype(float)
    F = df[list(members)].values.astype(float)
    wg = greedy(a, F, n_iter)
    out = {"__global__": dict(zip(members, wg))}
    seg = segment(df, how)
    if how in (None, "all"):
        out["all"] = out["__global__"]
        return out
    for s in np.unique(seg):
        m = seg == s
        if m.sum() < min_rows:
            ws = wg
        else:
            ws = (1 - shrink) * greedy(a[m], F[m], n_iter) + shrink * wg
        out[s] = dict(zip(members, ws))
    return out


def apply(df: pd.DataFrame, weights: dict, how: str | None = None) -> np.ndarray:
    seg = segment(df, how)
    members = list(weights["__global__"])
    F = df[members].values.astype(float)
    out = np.zeros(len(df))
    for s in np.unique(seg):
        m = seg == s
        w = weights.get(s, weights["__global__"])
        out[m] = F[m] @ np.array([w[k] for k in members])
    return out


def nested(df: pd.DataFrame, members, how: str | None = None, scheme: str = "lofo", n_iter: int = 40,
           shrink: float = 0.0, prior: dict | None = None, return_weights: bool = False):
    origins = sorted(df.Origin.unique())
    out = pd.Series(np.nan, index=df.index)
    ws = {}
    for i, o in enumerate(origins):
        te = (df.Origin == o).values
        if scheme == "lofo":
            tr = (df.Origin != o).values
        elif scheme == "fwd":
            tr = (df.Origin < o).values
        elif scheme == "strict":
            T_o = int(df.loc[te, "t"].min()) - 1
            tr = ((df.Origin < o) & (df.t <= T_o)).values
        else:
            raise ValueError(scheme)
        if tr.sum() == 0:
            w = {"__global__": prior or {m: 1.0 / len(members) for m in members}}
        else:
            w = select(df[tr], members, how, n_iter, shrink)
        ws[o] = w
        out[te] = apply(df[te], w, how)
    return (out, ws) if return_weights else out


def report(df: pd.DataFrame, col_or_values, name: str = "blend") -> dict:
    f = df[col_or_values].values if isinstance(col_or_values, str) else np.asarray(col_or_values)
    r = {"name": name, "WAPE": wape(df.actual, f), "Bias": float((f - df.actual).sum() / df.actual.sum())}
    for o, idx in df.groupby("Origin").groups.items():
        r[o] = wape(df.actual[idx], f[df.index.get_indexer(idx)])
    tmp = df[["Origin", "Date", "Product_Family", "actual"]].assign(f=f)
    agg = tmp.groupby(["Origin", "Date", "Product_Family"])[["actual", "f"]].sum()
    r["fam_month"] = wape(agg.actual, agg.f)
    return r
