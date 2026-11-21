"""r2s recipe: drop-in replacement for celeris/models/recipe.py's combine_backtest / predict_final.

    base   mean of the 3 production LightGBM members (celeris.models.ensemble, unchanged)
    post   r2s_post.apply with coefficients fitted NESTED by L1 (WAPE) on the ensemble's own forecasts at earlier
           origins (targets <= the forecasting origin)

Calibration data ("stack"): for each calibration origin T' (every 3 months from 2021-03, plus the 5 backtest origins),
the ensemble is fitted at T' (training targets <= T') and its forecasts for months T'+1 .. T'+19 that are already
known at the forecasting origin are scored. Coefficients for origin T use calibration origins T' < T with target
months <= T. Fitting the ensemble at the calibration origins is the expensive part (~1 h with 2 threads for 16
origins); the member matrices are cached in scratch/r2s_cache/ens_T{T}.npz by scratch/r2s_extra_origins.py.

API (same semantics as celeris/models/recipe.py):
    combine_backtest(p, res) -> pd.Series   'final' for the backtest frame (members ens_tw, ens_twf2, ens_twf2b)
    predict_final(p, T, H)   -> [S, H]       refit the ensemble at T, apply the correction with betas fitted on
                                             calibration origins < T
    fit_betas(p, T)          -> dict          the coefficients used at origin T
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from celeris import config as C
from celeris.backtest import eval_frame
from celeris.panel import Panel
from celeris.models import ensemble

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2s_post as RP  # noqa: E402
import r2s_nested as N  # noqa: E402

MEMBER_NAMES = ["ens_tw", "ens_twf2", "ens_twf2b"]
FEATURES = RP.FEATURES_EXT
CACHE = C.ROOT / "scratch" / "r2s_cache"       # member matrices per calibration origin (ens_T{T}.npz)
FIT_THREADS = 2                                  # LightGBM threads for calibration-origin refits
# calibration origins: 2021-03, then every 3 months 2021-09 .. 2026-06 (includes the 5 backtest origins)
CALIB = ["2021-03"] + [f"{y}-{m:02d}" for y in range(2021, 2027) for m in (3, 6, 9, 12)
                       if "2021-09" <= f"{y}-{m:02d}" <= "2026-06"]
METHOD_LABEL = "Global LightGBM ensemble x nested L1-fitted macro, EV/ICE-adoption and EW level-anchor correction"


def calib_origins(p: Panel, T: int) -> list[int]:
    """Calibration origins strictly before T."""
    return sorted(p.mpos[o] for o in CALIB if p.mpos[o] < T)


def _saved_members(p: Panel, T: int) -> dict | None:
    """Production backtest member predictions (scored rows only) when T is a backtest origin."""
    o = p.months[T]
    if o not in C.BACKTEST_ORIGINS:
        return None
    out = {}
    for n in MEMBER_NAMES:
        f = C.BACKTEST_DIR / f"preds_{n}.parquet"
        if not f.exists():
            return None
        d = pd.read_parquet(f)
        d = d[d.Origin == o]
        a = np.zeros((p.S, C.HORIZON))
        a[d.s.values, d.h.values - 1] = d.pred.values
        out[n] = a
    return out


def _members_at(p: Panel, T: int, threads: int | None = None) -> dict:
    saved = _saved_members(p, T)
    if saved is not None:
        return saved
    f = CACHE / f"ens_T{T}.npz"
    if f.exists():
        z = np.load(f)
        return {f"ens_{k}": z[k] for k in z.files}
    e = ensemble.Ensemble(p, threads=threads or FIT_THREADS)
    e.fit(T, verbose=True)
    m = e.predict_members(T, C.HORIZON)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **m)
    return {f"ens_{k}": v for k, v in m.items()}


def calib_rows(p: Panel, T: int, members: dict | None = None) -> pd.DataFrame:
    """Scored rows of calibration origin T with the ensemble mean and the correction signals."""
    fr = eval_frame(p, T)
    s, h = fr.s.values, fr.h.values - 1
    Ms = members or _members_at(p, T)
    F = np.zeros((p.S, C.HORIZON))
    F[s, h] = np.mean([np.clip(Ms[n][s, h], 0, None) for n in MEMBER_NAMES], axis=0)
    mask = np.zeros_like(F, dtype=bool)
    mask[s, h] = True
    Z = RP.signals(p, T, F, mask, FEATURES)
    d = pd.DataFrame({"T": T, "s": s, "t": fr.t.values, "h": h + 1, "actual": fr.actual.values, "ens": F[s, h]})
    for k in FEATURES:
        d[k] = Z[k][s, h]
    return d


_ROWS: dict = {}


def _rows(p: Panel, T: int) -> pd.DataFrame:
    if (id(p), T) not in _ROWS:
        _ROWS[(id(p), T)] = calib_rows(p, T)
    return _ROWS[(id(p), T)]


# aggregate penalties in the fit: row WAPE + LAM_FAM x family-month WAPE + LAM_TOT x total-month WAPE
# (0, 0) = pure SKU-region-month WAPE; (0.25, 0.25) costs +0.0002 row WAPE and improves every planner level
LAM_FAM = 0.25
LAM_TOT = 0.25


def fit_betas(p: Panel, T: int, features=FEATURES, ridge: float = RP.RIDGE, lam_fam: float | None = None,
              lam_tot: float | None = None) -> dict:
    """L1 (WAPE) fit on calibration origins < T, target months <= T only."""
    lam_fam = LAM_FAM if lam_fam is None else lam_fam
    lam_tot = LAM_TOT if lam_tot is None else lam_tot
    tr = pd.concat([_rows(p, Tc) for Tc in calib_origins(p, T)], ignore_index=True)
    tr = tr[tr.t <= T].reset_index(drop=True)
    Z = tr[list(features)].values
    if lam_fam or lam_tot:
        fam = pd.Series(p.family[tr.s.values])
        g_fam = pd.DataFrame({"T": tr["T"], "t": tr.t, "f": fam}).groupby(["T", "t", "f"]).ngroup().values
        g_tot = tr.groupby(["T", "t"]).ngroup().values
        b = N.fit_l1_multi(tr.actual.values, tr.ens.values, Z, [g_fam, g_tot], [lam_fam, lam_tot], ridge=ridge)
    else:
        b = N.fit_l1(tr.actual.values, tr.ens.values, Z, ridge=ridge)
    return dict(zip(features, b))


def correct(p: Panel, T: int, F: np.ndarray, mask: np.ndarray | None = None, beta: dict | None = None) -> np.ndarray:
    beta = beta or fit_betas(p, T)
    Z = RP.signals(p, T, F, mask, tuple(beta))
    return RP.apply(F, Z, beta)


def combine_backtest(p: Panel, res: pd.DataFrame) -> pd.Series:
    """Mean of the members, then the r2s correction with betas fitted on calibration origins before each fold."""
    base = res[MEMBER_NAMES].mean(axis=1)
    out = base.copy()
    for o, idx in res.groupby("Origin").groups.items():
        T = p.mpos[o]
        g = res.loc[idx]
        F = np.zeros((p.S, C.HORIZON))
        F[g.s.values, g.h.values - 1] = base.loc[idx].values
        mask = np.zeros_like(F, dtype=bool)
        mask[g.s.values, g.h.values - 1] = True
        G = correct(p, T, F, mask)
        out.loc[idx] = G[g.s.values, g.h.values - 1]
    return out


def final_mask(p: Panel, T: int, H: int) -> np.ndarray | None:
    """Cells that will be forecast at T (test rows), so series / group totals cover the same cells as in the
    backtest (where they cover the scored rows). None (= every cell) when T + H is not the test window."""
    cols = np.arange(T + 1, T + H + 1)
    if cols[-1] >= p.M or not p.in_test[:, cols].any():
        return None
    # same cell set as the backtest scores: series alive at T, months up to and including the EOL month
    return p.in_test[:, cols] & p.alive_at(T)[:, None] & (cols[None, :] <= p.eol_idx[:, None])


def predict_final(p: Panel, T: int, H: int, members: dict | None = None) -> np.ndarray:
    """Refit the 3 ensemble members at T (or use `members` {ens_tw: [S, H], ...}), mean, r2s correction."""
    if members is None:
        e = ensemble.Ensemble(p)
        e.fit(T)
        F = e.predict(T, H)
    else:
        F = np.mean([np.clip(members[n], 0, None) for n in MEMBER_NAMES], axis=0)
    return correct(p, T, F, final_mask(p, T, H))


def describe(p: Panel | None = None, T: int | None = None) -> dict:
    d = {"label": METHOD_LABEL, "features": list(FEATURES), "ridge": RP.RIDGE, "clip": list(RP.CLIP),
         "aggregate_penalty": {"family_month": LAM_FAM, "total_month": LAM_TOT},
         "ew_anchor": {"half_life": RP.EW_HALF_LIFE, "window": RP.EW_WINDOW, "min_months": RP.EW_MIN_MONTHS},
         "calibration_origins": CALIB}
    if p is not None and T is not None:
        d["betas"] = {k: round(float(v), 4) for k, v in fit_betas(p, T).items()}
    return d
