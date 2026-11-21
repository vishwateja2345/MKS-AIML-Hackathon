"""Fast exact replica of celeris.models.postprocess.apply for a grid of (macro shrink, EV shrink, anchor weight),
plus nested (leave-one-fold-out and forward-chaining) selection of those three numbers.

log multipliers are linear in the shrink factors (macro_adjust: exp(shrink * beta * (x - ref))), the anchor level
A(s, t) does not depend on F, so one precomputation per origin serves the whole grid."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from celeris.backtest import wape
from celeris.models import macro_adjust as MA
from celeris.models import postprocess as PP
from celeris.models.baselines import seasonal_index
from celeris.panel import Panel

_PRE: dict = {}


def _anchor_level(p: Panel, T: int, H: int = 19):
    """A [S, H] and skip mask, identical to postprocess.anchor_factor internals."""
    Y = p.history(T, "Y")[:, :T + 1].astype(float)
    known = ~np.isnan(Y) & p.active[:, :T + 1]
    si = seasonal_index(p, T)
    sw = p.switch_at(T)
    start = np.maximum(np.maximum(p.first, np.where(sw >= 0, sw, 0)), T - PP.ANCHOR_WINDOW + 1)
    cols = np.arange(T + 1)
    m = known & (cols[None, :] >= start[:, None])
    n = m.sum(1)
    mon = p.month_num[:T + 1]
    lvl = np.where(n > 0, (np.nan_to_num(Y) * m).sum(1) / np.maximum((si[:, mon - 1] * m).sum(1), 1e-6), np.nan)
    months = [p.month_num[min(T + h, p.M - 1)] for h in range(1, H + 1)]
    A = lvl[:, None] * si[:, np.array(months) - 1]
    skip = (n < PP.ANCHOR_MIN_MONTHS) | p.helios_step.any(1)
    return A, skip


def pre(p: Panel, T: int, H: int = 19) -> dict:
    key = (id(p), T)
    if key not in _PRE:
        lm = np.log(MA.multipliers(p, T, H, shrink=1.0))
        le = np.log(MA.ev_multipliers(p, T, H, 1.0))
        A, skip = _anchor_level(p, T, H)
        _PRE[key] = dict(lm=lm, le=le, A=A, skip=skip)
    return _PRE[key]


def apply_fast(p: Panel, T: int, F: np.ndarray, macro=PP.MACRO_SHRINK, ev=PP.EV_SHRINK, anchor_w=PP.ANCHOR_W):
    d = pre(p, T, F.shape[1])
    G = F * np.exp(macro * d["lm"] + ev * d["le"])
    if anchor_w:
        A = d["A"]
        tot = G.sum(1)
        ratio = np.where((tot > 0) & np.isfinite(A.sum(1)), np.clip(A.sum(1) / np.maximum(tot, 1e-9), 0.3, 3.0), 1.0)
        G = G * np.where(d["skip"], 1.0, ratio ** anchor_w)[:, None]
    return G


def apply_frame(p: Panel, res: pd.DataFrame, col: str, **kw) -> np.ndarray:
    out = np.zeros(len(res))
    for o, idx in res.groupby("Origin").indices.items():
        T = p.mpos[o]
        g = res.iloc[idx]
        F = np.zeros((p.S, 19))
        F[g.s.values, g.h.values - 1] = g[col].values
        G = apply_fast(p, T, F, **kw)
        out[idx] = G[g.s.values, g.h.values - 1]
    return out


GRID = dict(macro=(0.0, 0.25, 0.5, 0.75, 1.0), ev=(0.0, 0.25, 0.5), anchor_w=(0.0, 0.1, 0.2, 0.3, 0.4))


def grid_scores(p: Panel, res: pd.DataFrame, col: str, grid=GRID) -> pd.DataFrame:
    """Absolute error and actual per origin for every grid point."""
    rows = []
    origins = sorted(res.Origin.unique())
    for mac, ev, w in itertools.product(grid["macro"], grid["ev"], grid["anchor_w"]):
        x = apply_frame(p, res, col, macro=mac, ev=ev, anchor_w=w)
        err = np.abs(res.actual.values - x)
        for o, idx in res.groupby("Origin").indices.items():
            rows.append(dict(macro=mac, ev=ev, anchor_w=w, Origin=o, err=err[idx].sum(), act=res.actual.values[idx].sum()))
    return pd.DataFrame(rows)


def nested_choice(gs: pd.DataFrame, mode: str = "lofo", default=(PP.MACRO_SHRINK, PP.EV_SHRINK, PP.ANCHOR_W)):
    """For each origin, the grid point minimising pooled WAPE on the other origins (lofo) or on earlier origins
    (forward; the first origin uses the production default). Returns {origin: (macro, ev, anchor_w)}."""
    origins = sorted(gs.Origin.unique())
    out = {}
    for i, o in enumerate(origins):
        tr = [x for x in origins if x != o] if mode == "lofo" else origins[:i]
        if not tr:
            out[o] = default
            continue
        g = gs[gs.Origin.isin(tr)].groupby(["macro", "ev", "anchor_w"])[["err", "act"]].sum()
        best = (g.err / g.act).idxmin()
        out[o] = tuple(float(v) for v in best)
    return out


def nested_apply(p: Panel, res: pd.DataFrame, col: str, choice: dict) -> np.ndarray:
    out = np.zeros(len(res))
    for o, idx in res.groupby("Origin").indices.items():
        mac, ev, w = choice[o]
        sub = res.iloc[idx]
        out[idx] = apply_frame(p, sub, col, macro=mac, ev=ev, anchor_w=w)
    return out
