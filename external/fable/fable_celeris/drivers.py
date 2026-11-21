"""Stage 3 - which indicator leads which family, at what lag, and is that stable over time?"""
from __future__ import annotations
import numpy as np
import pandas as pd
from . import config as C
from . import structure as ST

LAGS = list(range(0, 9))
SPLIT = "2022-07"          # early = up to 2022-06 (pandemic, chip shortage, inflation), late = after


def leadlag_table(fit: ST.Fit, macro: pd.DataFrame, family_names: dict) -> pd.DataFrame:
    """Correlation of the year-over-year change of each family's demand index with the year-over-year change
    of each indicator shifted by 0..8 months, for the full history and for the early / late halves."""
    T = fit.T0
    G = np.log(fit.G[:, :T])
    X = macro.set_index("Date")
    split = C.ym_to_t(SPLIT)
    rows = []
    for fi, f in enumerate(fit.fams):
        y = G[fi, 12:] - G[fi, :-12]
        ty = np.arange(12, T)
        for c in C.MACRO_COLS:
            x_all = X[c].values
            for L in LAGS:
                xs = np.full(T, np.nan)
                xs[L:] = x_all[:T - L]
                dx = xs[12:] - xs[:-12]
                out = {}
                for name, m in (("full", np.ones(len(ty), bool)), ("early", ty < split), ("late", ty >= split)):
                    g = m & np.isfinite(dx) & np.isfinite(y)
                    out[name] = float(np.corrcoef(y[g], dx[g])[0, 1]) if g.sum() >= 12 and dx[g].std() > 0 else np.nan
                rows.append(dict(family=family_names[f], fam=f, indicator=c, lag=L, corr_full=out["full"],
                                 corr_early=out["early"], corr_late=out["late"]))
    return pd.DataFrame(rows)


def best_lags(ll: pd.DataFrame) -> pd.DataFrame:
    """Strongest lag per family x indicator in each period, and whether the lag moved between periods."""
    out = []
    for (fam, ind), g in ll.groupby(["family", "indicator"], sort=False):
        r = dict(family=fam, indicator=ind)
        for per in ("full", "early", "late"):
            col = g[f"corr_{per}"].abs()
            if col.notna().any():
                j = col.idxmax()
                r[f"lag_{per}"] = int(g.loc[j, "lag"])
                r[f"corr_{per}"] = round(float(g.loc[j, f"corr_{per}"]), 3)
            else:
                r[f"lag_{per}"], r[f"corr_{per}"] = None, None
        r["lag_shift"] = (None if r["lag_early"] is None or r["lag_late"] is None else r["lag_late"] - r["lag_early"])
        out.append(r)
    return pd.DataFrame(out)


def selected_drivers(fit: ST.Fit, family_names: dict, bl: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for d in fit.drivers:
        fam = family_names[d["family"]]
        if not d["terms"]:
            rows.append(dict(family=fam, indicator="(none - level persistence)", lag=None, beta=0.0, weight=1.0,
                             pct_per_unit=0.0, r2_recent=None, cv_rmse=d.get("cv_rmse_persistence"),
                             cv_rmse_persistence=d.get("cv_rmse_persistence"), lag_early=None, lag_late=None))
        for t in d["terms"]:
            b = bl[(bl["family"] == fam) & (bl["indicator"] == t["indicator"])]
            rows.append(dict(family=fam, indicator=t["indicator"], lag=t["lag"], beta=round(t["beta"], 5),
                             weight=round(t["weight"], 3), pct_per_unit=round(100 * (np.exp(t["beta"]) - 1), 2),
                             r2_recent=round(t["r2"], 3), cv_rmse=round(t["cv_rmse"], 4),
                             cv_rmse_persistence=round(d["cv_rmse_persistence"], 4),
                             lag_early=(None if b.empty else b["lag_early"].iloc[0]),
                             lag_late=(None if b.empty else b["lag_late"].iloc[0])))
    return pd.DataFrame(rows)


def elasticity_matrix(fit: ST.Fit) -> np.ndarray:
    """% change of family demand for a sustained +1 unit change of each indicator (model-averaged)."""
    E = np.zeros((len(fit.fams), len(C.MACRO_COLS)))
    for fi, d in enumerate(fit.drivers):
        for t in d["terms"]:
            E[fi, C.MACRO_COLS.index(t["indicator"])] += 100 * t["weight"] * t["beta"]
    return E
