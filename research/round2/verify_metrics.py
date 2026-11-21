"""Verifier helpers (prefix verify_): metrics on backtest frames. Imports only from celeris."""
from __future__ import annotations

import numpy as np
import pandas as pd

from celeris.backtest import wape, bias


def agg_wape(p, res, x, key=None):
    """WAPE of origin x month (x key) aggregates; key in {None, 'fam', 'reg'}."""
    k = np.zeros(len(res)) if key is None else (p.family if key == "fam" else p.region)[res.s.values] if key in ("fam", "reg") else key
    d = pd.DataFrame({"o": res.Origin.values, "t": res.t.values, "k": k, "a": res.actual.values, "x": np.asarray(x, float)})
    g = d.groupby(["o", "t", "k"])[["a", "x"]].sum()
    return wape(g.a, g.x)


def summary(p, res, x, name="", base=None) -> dict:
    x = np.asarray(x, float)
    d = {"name": name, "WAPE": wape(res.actual, x), "Bias": bias(res.actual, x),
         "fam": agg_wape(p, res, x, "fam"), "reg": agg_wape(p, res, x, "reg"), "tot": agg_wape(p, res, x)}
    for o, idx in res.groupby("Origin").indices.items():
        d[o] = wape(res.actual.values[idx], x[idx])
    if base is not None:
        b = np.asarray(base, float)
        d["dWAPE_1e4"] = 1e4 * (d["WAPE"] - wape(res.actual, b))
        d["folds_better"] = int(sum(wape(res.actual.values[i], x[i]) < wape(res.actual.values[i], b[i])
                                    for i in res.groupby("Origin").indices.values()))
    return d


def line(d) -> str:
    folds = " ".join(f"{d[o]:.4f}" for o in sorted(k for k in d if k[:2] == "20"))
    s = (f"{d['name']:44s} WAPE {d['WAPE']:.5f} bias {d['Bias']:+.4f} fam {d['fam']:.4f} reg {d['reg']:.4f} "
         f"tot {d['tot']:.4f} [{folds}]")
    if "dWAPE_1e4" in d:
        s += f" d={d['dWAPE_1e4']:+.2f}e-4 ({d['folds_better']}/5)"
    return s


def boot_gain(res, x, base, n=2000, seed=1):
    """Series bootstrap of WAPE(x) - WAPE(base): (point, lo, hi)."""
    g = pd.DataFrame({"s": res.s.values, "a": res.actual.values, "e1": np.abs(res.actual.values - np.asarray(x)),
                      "e0": np.abs(res.actual.values - np.asarray(base))}).groupby("s")[["a", "e1", "e0"]].sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (n, len(g)))
    A = g.a.values[idx].sum(1)
    dd = (g.e1.values[idx].sum(1) - g.e0.values[idx].sum(1)) / A
    return float((g.e1.sum() - g.e0.sum()) / g.a.sum()), float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))
