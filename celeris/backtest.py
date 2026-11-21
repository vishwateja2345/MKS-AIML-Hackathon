"""Rolling-origin backtest harness (Workstream 4).

Every model is a function  predict(panel, T, H) -> np.ndarray of shape [panel.S, H]  where row s,
column h-1 is the forecast of month T+h for series s. The model may only use information allowed by
the leakage rule in celeris/panel.py. The harness evaluates every origin in config.BACKTEST_ORIGINS
on the full 19-month horizon against unconstrained demand (Panel.Yu).

Evaluation set at origin T: series alive at T (>= 3 active months up to T, not past EOL), target months
T+1..T+19 that are inside the series' active span and have a known actual. New launches after T are
excluded here; they are evaluated separately by the lifecycle logic.

Usage
    from celeris.backtest import run_backtest, score
    preds = run_backtest(my_predict, "my_model")         # DataFrame with Origin, s, t, h, pred, actual, ...
    print(score(preds, "pred"))                          # WAPE and bias overall / by level
"""
from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd

from . import config as C
from .panel import Panel, get_panel

H = C.HORIZON


def eval_frame(p: Panel, T: int, H: int = H) -> pd.DataFrame:
    """(s, t) pairs scored at origin T with their actual and attributes."""
    alive = p.alive_at(T)
    rows = []
    for h in range(1, H + 1):
        t = T + h
        if t > p.T_end:
            break
        ok = alive & p.active[:, t] & ~np.isnan(p.Yu[:, t])
        s = np.flatnonzero(ok)
        rows.append(pd.DataFrame({"s": s, "t": t, "h": h}))
    f = pd.concat(rows, ignore_index=True)
    f["actual"] = p.Yu[f.s.values, f.t.values].astype(float)
    return f


def run_backtest(predict: Callable[[Panel, int, int], np.ndarray], name: str, origins=None,
                 panel: Panel | None = None, save: bool = True, verbose: bool = True) -> pd.DataFrame:
    p = panel or get_panel()
    origins = origins or C.BACKTEST_ORIGINS
    out = []
    for o in origins:
        t0 = time.time()
        T = p.mpos[o]
        F = np.asarray(predict(p, T, H), dtype=float)
        assert F.shape == (p.S, H), f"{name}: expected shape {(p.S, H)}, got {F.shape}"
        f = eval_frame(p, T)
        f["pred"] = np.clip(np.nan_to_num(F[f.s.values, f.h.values - 1], nan=0.0), 0, None)
        f["Origin"] = o
        out.append(f)
        if verbose:
            print(f"  {name} @ {o}: WAPE {wape(f.actual, f.pred):.4f}  bias {bias(f.actual, f.pred):+.4f}"
                  f"  ({time.time() - t0:.0f}s)", flush=True)
    res = pd.concat(out, ignore_index=True)
    res = attach_attributes(p, res)
    if save:
        C.BACKTEST_DIR.mkdir(parents=True, exist_ok=True)
        res[["Origin", "s", "t", "h", "actual", "pred"]].to_parquet(C.BACKTEST_DIR / f"preds_{name}.parquet",
                                                                     index=False)
    return res


def attach_attributes(p: Panel, res: pd.DataFrame) -> pd.DataFrame:
    res = res.copy()
    res["Date"] = np.array(p.months)[res.t.values]
    for c in ["SKU_ID", "Region"]:
        res[c] = p.keys[c].values[res.s.values]
    for c in ["Product_Family", "Sales_Channel", "Customer_Name", "Intermittency_Class", "Powertrain_Application"]:
        res[c] = p.att[c].values[res.s.values]
    return res


def wape(a, f) -> float:
    a, f = np.asarray(a, float), np.asarray(f, float)
    s = np.nansum(a)
    return float(np.nansum(np.abs(a - f)) / s) if s > 0 else float("nan")


def bias(a, f) -> float:
    a, f = np.asarray(a, float), np.asarray(f, float)
    s = np.nansum(a)
    return float(np.nansum(f - a) / s) if s > 0 else float("nan")


LEVELS = {"Overall": None, "Product_Family": "Product_Family", "Region": "Region", "Sales_Channel": "Sales_Channel",
          "Horizon": "h", "Intermittency_Class": "Intermittency_Class", "Origin": "Origin",
          "Powertrain_Application": "Powertrain_Application"}


def score(res: pd.DataFrame, methods, levels=LEVELS) -> pd.DataFrame:
    """WAPE / bias / MAE per method and level. Also a family x month aggregate (planner view)."""
    if isinstance(methods, str):
        methods = [methods]
    rows = []
    for lvl, col in levels.items():
        groups = [("All", res)] if col is None else res.groupby(col)
        for k, g in groups:
            for m in methods:
                rows.append(dict(Level=lvl, Key=str(k), Method=m, WAPE=wape(g.actual, g[m]), Bias=bias(g.actual, g[m]),
                                 MAE=float(np.mean(np.abs(g.actual - g[m]))), Actual=float(g.actual.sum()), N=len(g)))
    for lvl, keys in {"Family-month aggregate": ["Product_Family"], "Region-month aggregate": ["Region"],
                      "Total-month aggregate": []}.items():
        agg = res.groupby(["Origin", "Date"] + keys)[["actual"] + list(methods)].sum().reset_index()
        for m in methods:
            rows.append(dict(Level=lvl, Key="All", Method=m, WAPE=wape(agg.actual, agg[m]), Bias=bias(agg.actual, agg[m]),
                             MAE=float(np.mean(np.abs(agg.actual - agg[m]))), Actual=float(agg.actual.sum()),
                             N=len(agg)))
    return pd.DataFrame(rows)


def compare(res: pd.DataFrame, methods) -> pd.DataFrame:
    """Compact comparison table: overall WAPE/bias, per-fold WAPE, aggregate WAPE."""
    out = {}
    for m in methods:
        r = {"WAPE": wape(res.actual, res[m]), "Bias": bias(res.actual, res[m])}
        for o, g in res.groupby("Origin"):
            r[f"WAPE_{o}"] = wape(g.actual, g[m])
        agg = res.groupby(["Origin", "Date", "Product_Family"])[["actual", m]].sum()
        r["WAPE_fam_month"] = wape(agg.actual, agg[m])
        for cls, g in res.groupby("Intermittency_Class"):
            r[f"WAPE_{cls}"] = wape(g.actual, g[m])
        out[m] = r
    return pd.DataFrame(out).T


def load_preds(names, panel: Panel | None = None) -> pd.DataFrame:
    """Merge saved backtest predictions of several models into one frame (columns = model names)."""
    p = panel or get_panel()
    base = None
    for n in names:
        f = pd.read_parquet(C.BACKTEST_DIR / f"preds_{n}.parquet").rename(columns={"pred": n})
        base = f if base is None else base.merge(f[["Origin", "s", "t", n]], on=["Origin", "s", "t"], how="inner")
    return attach_attributes(p, base)
