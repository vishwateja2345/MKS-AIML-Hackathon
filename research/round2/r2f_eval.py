"""Evaluation helpers for r2f: combine cached spec predictions with the production members and apply the
production post-model corrections (celeris.models.postprocess.apply) exactly as recipe.combine_backtest does."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from celeris.backtest import wape, bias
from celeris.models import postprocess
from celeris.panel import Panel

CACHE = Path("scratch/r2f_cache")
PROD = ["ens_tw", "ens_twf2", "ens_twf2b"]


def glob_escape(name: str) -> str:
    return name.replace("[", "[[]")


def load_prod() -> pd.DataFrame:
    return pd.read_parquet(CACHE / "prod_bt.parquet")


def load_spec(name: str, origins=None) -> pd.DataFrame | None:
    fs = sorted(CACHE.glob(f"{glob_escape(name)}@*.parquet"))
    fs = [f for f in fs if f.stem.split("@")[0] == name]
    if origins is not None:
        fs = [f for f in fs if f.stem.split("@")[1] in origins]
    if not fs:
        return None
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)


def frame(names, origins=None) -> pd.DataFrame:
    """Production members + the given specs (inner join on Origin, s, t), restricted to common origins."""
    r = load_prod()
    for n in names:
        f = load_spec(n, origins)
        if f is None:
            raise FileNotFoundError(n)
        r = r.merge(f[["Origin", "s", "t", "pred"]].rename(columns={"pred": n}), on=["Origin", "s", "t"], how="inner")
    return r


def post(p: Panel, res: pd.DataFrame, col: str, **kw) -> pd.Series:
    """postprocess.apply per origin on a prediction column (rows not scored stay 0, as in recipe.combine_backtest)."""
    out = res[col].astype(float).copy()
    for o, idx in res.groupby("Origin").groups.items():
        T = p.mpos[o]
        g = res.loc[idx]
        F = np.zeros((p.S, 19))
        F[g.s.values, g.h.values - 1] = g[col].values
        G = postprocess.apply(p, T, F, **kw)
        out.loc[idx] = G[g.s.values, g.h.values - 1]
    return out


def table(res: pd.DataFrame, cols) -> pd.DataFrame:
    rows = {}
    for c in cols:
        d = {"WAPE": wape(res.actual, res[c]), "Bias": bias(res.actual, res[c])}
        for o, g in res.groupby("Origin"):
            d[o] = wape(g.actual, g[c])
        agg = res.assign(fam=res.s.map(lambda x: x))  # placeholder, replaced below
        rows[c] = d
    return pd.DataFrame(rows).T


def fam_month(p: Panel, res: pd.DataFrame, col: str) -> float:
    fam = p.family[res.s.values]
    agg = pd.DataFrame({"o": res.Origin.values, "t": res.t.values, "f": fam, "a": res.actual.values,
                        "x": res[col].values}).groupby(["o", "t", "f"])[["a", "x"]].sum()
    return wape(agg.a, agg.x)


def full_table(p: Panel, res: pd.DataFrame, cols) -> pd.DataFrame:
    t = table(res, cols)
    t["fam_month"] = [fam_month(p, res, c) for c in cols]
    return t
