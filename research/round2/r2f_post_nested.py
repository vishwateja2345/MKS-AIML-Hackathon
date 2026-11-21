"""Nested post-model corrections for the r2f recipe (prefix r2f).

post_apply(p, T, F, macro, ev, level, anchor_w) = family macro multiplier (shrink macro) x EV-only adoption multiplier
(shrink ev) x level anchor toward a long-window level (level = "sa36" production anchor level, or "L36d": 36-month
level with the two older years deflated by fixed-composition family x powertrain growth, research/round2/r2f_anchor).

Nested choice (the leakage rule for hyperparameters): at origin T the four numbers are chosen by minimising pooled
WAPE over the backtest origins whose whole 19-month window is already observed at T (T' + 19 <= T); with no such
origin the production numbers (0.5, 0.25, "sa36", 0.2) are used. For the final forecast (T = 2026-10) all five
backtest origins qualify.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from celeris.panel import Panel

from . import r2f_anchor as AN
from . import r2f_post as P

PROD = (0.5, 0.25, "sa36", 0.2)
GRID = dict(macro=(0.25, 0.5, 0.75), ev=(0.25, 0.5, 0.75), level=("sa36", "L36d"), anchor_w=(0.1, 0.2, 0.3))


def post_apply(p: Panel, T: int, F: np.ndarray, macro=0.5, ev=0.25, level="sa36", anchor_w=0.2) -> np.ndarray:
    d = P.pre(p, T, F.shape[1])
    G = F * np.exp(macro * d["lm"] + ev * d["le"])
    return AN.anchor(p, T, G, level, anchor_w) if anchor_w else G


def grid_errors(p: Panel, res: pd.DataFrame, col: str, grid=GRID) -> pd.DataFrame:
    """Absolute error and actual per backtest origin for every grid point (res: backtest frame with Origin, s, h,
    actual and the base forecast column)."""
    rows = []
    for o, idx in res.groupby("Origin").indices.items():
        T = p.mpos[o]
        g = res.iloc[idx]
        F = np.zeros((p.S, 19))
        F[g.s.values, g.h.values - 1] = g[col].values
        for key in itertools.product(grid["macro"], grid["ev"], grid["level"], grid["anchor_w"]):
            x = post_apply(p, T, F, *key)[g.s.values, g.h.values - 1]
            rows.append(dict(key=key, Origin=o, T=T, err=float(np.abs(g.actual.values - x).sum()),
                             act=float(g.actual.values.sum())))
    return pd.DataFrame(rows)


def choose(gs: pd.DataFrame, T: int, H: int = 19):
    """Grid point with the lowest pooled WAPE over origins T' with T' + H <= T (fully observed at T)."""
    tr = gs[gs["T"] + H <= T]
    if tr.empty:
        return PROD
    g = tr.groupby("key")[["err", "act"]].sum()
    return tuple((g.err / g.act).idxmin())


def combine_nested(p: Panel, res: pd.DataFrame, col: str, gs: pd.DataFrame | None = None) -> tuple[np.ndarray, dict]:
    """Backtest prediction with the post numbers chosen per origin by `choose` (strictly from earlier origins)."""
    gs = gs if gs is not None else grid_errors(p, res, col)
    out = np.zeros(len(res))
    chosen = {}
    for o, idx in res.groupby("Origin").indices.items():
        T = p.mpos[o]
        key = choose(gs, T)
        chosen[o] = key
        g = res.iloc[idx]
        F = np.zeros((p.S, 19))
        F[g.s.values, g.h.values - 1] = g[col].values
        out[idx] = post_apply(p, T, F, *key)[g.s.values, g.h.values - 1]
    return out, chosen
