"""Verifier candidate (prefix verify_): correct each learner set with its OWN nested coefficients, then average.

    final(T) = mean over sets k of  correction.correct(p, T, F_k, beta_k(T), mask)
    F_k      = mean of the set's members   (prod: ens_tw/ens_twf2/ens_twf2b,  lvl: lvl_tw/lvl_twf2/lvl_twf2b)
    beta_k(T)= correction.fit on set k's own calibration rows: calibration origins T' < T, target months t <= T

Same signals, clip, ridge, aggregate penalty as the production correction (celeris.models.correction). The only
change vs recipe v3 is WHERE the correction is fitted: per learner set instead of once on the 6-member mean
(the level set is more negatively biased and needs a different anchor / growth coefficient). sets=POOLED
reproduces the production pooled correction.

Calibration origins are explicit (default SEMI_CALIB = every March / September 2021-03 .. 2026-03, the five backtest
origins included). Member forecasts at the extra origins are read from outputs/backtest/calib_<member>.parquet; this
module never fits a model and never calls recipe.calibrate (it raises if an origin is missing).

Plug into celeris/models/recipe.py (see the verifier report):
    from research.round2 import verify_sep as VS
    CALIB_ORIGINS = VS.SEMI_CALIB
    EXTRA_CALIB = VS.extra_origins(CALIB_ORIGINS)
    def combine_backtest(p, res):
        calibrate(p)
        return VS.combine_backtest(p, res, calib=CALIB_ORIGINS)
    def predict_final(p, T, H, fresh=False):
        return VS.predict_final(p, T, H, final_members(p, T, H, fresh), calib=CALIB_ORIGINS)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from celeris import config as C
from celeris.backtest import load_preds
from celeris.models import correction, recipe

SEP = {"prod": list(recipe.PROD_MEMBERS), "lvl": list(recipe.LEVEL_MEMBERS)}
POOLED = {"all": list(recipe.MEMBER_NAMES)}
SEMI_CALIB = [f"{y}-{m:02d}" for y in range(2021, 2027) for m in (3, 9) if f"{y}-{m:02d}" <= "2026-03"]
_CACHE: dict = {}
FITTED: dict = {}                 # {origin month: {set: coefficients}} fitted in this process


def extra_origins(calib=SEMI_CALIB) -> list[str]:
    return [o for o in calib if o not in C.BACKTEST_ORIGINS]


def production_extra(origins) -> pd.DataFrame:
    """Member forecasts at the given extra calibration origins from outputs/backtest/calib_<member>.parquet."""
    origins = list(origins)
    extra = None
    for n in recipe.MEMBER_NAMES:
        d = pd.read_parquet(C.BACKTEST_DIR / f"calib_{n}.parquet").rename(columns={"pred": n})
        d = d[d.Origin.isin(origins)]
        extra = d if extra is None else extra.merge(d[["Origin", "s", "t", n]], on=["Origin", "s", "t"], how="inner")
    missing = set(origins) - set(extra.Origin)
    if missing:
        raise ValueError(f"calibration origins missing from outputs/backtest/calib_*.parquet: {sorted(missing)}; "
                         "run recipe.calibrate(p) with recipe.CALIB_ORIGINS covering them")
    return extra


def build_calibration(p, res: pd.DataFrame, extra: pd.DataFrame, sets=SEP) -> dict:
    """{set: calibration rows}. Backtest origins from `res`, extra origins from `extra` (both carry the member
    columns); the base of a set is the mean of its members."""
    frames = [res[["Origin", "s", "t", "h", "actual"] + recipe.MEMBER_NAMES], extra]
    out = {}
    for k, cols in sets.items():
        rows = []
        for fr in frames:
            for o, g in fr.groupby("Origin"):
                rows.append(correction.calibration_rows(p, p.mpos[o], g, g[cols].clip(lower=0).mean(axis=1).values))
        out[k] = pd.concat(rows, ignore_index=True)
    return out


def fit_betas(p, cal: dict, T: int) -> dict:
    """{set: coefficients} for origin T (calibration origins < T, target months <= T)."""
    b = {k: correction.fit(p, c, T) for k, c in cal.items()}
    FITTED[p.months[min(T, p.M - 1)]] = b
    return b


def correct_sets(p, T: int, members: dict, mask: np.ndarray, beta: dict, sets=SEP) -> np.ndarray:
    G = [correction.correct(p, T, np.mean([np.clip(members[n], 0, None) for n in cols], axis=0), beta[k], mask)
         for k, cols in sets.items()]
    return np.mean(G, axis=0)


def _calibration(p, res, sets, calib):
    key = (id(p), tuple(sets), tuple(calib), len(res))
    if key not in _CACHE:
        _CACHE.clear()
        _CACHE[key] = build_calibration(p, res, production_extra(extra_origins(calib)), sets)
    return _CACHE[key]


def combine_backtest(p, res: pd.DataFrame, cal: dict | None = None, sets=SEP, calib=SEMI_CALIB) -> pd.Series:
    """Backtest 'final': every fold corrected per set with coefficients fitted on calibration origins before it."""
    cal = cal if cal is not None else _calibration(p, res, sets, calib)
    out = pd.Series(np.zeros(len(res)), index=res.index)
    for o, idx in res.groupby("Origin").groups.items():
        T = p.mpos[o]
        g = res.loc[idx]
        mask = np.zeros((p.S, C.HORIZON), dtype=bool)
        mask[g.s.values, g.h.values - 1] = True        # series totals over the scored cells (as recipe v3)
        M = {}
        for n in recipe.MEMBER_NAMES:
            a = np.zeros((p.S, C.HORIZON))
            a[g.s.values, g.h.values - 1] = g[n].values
            M[n] = a
        G = correct_sets(p, T, M, mask, fit_betas(p, cal, T), sets)
        out.loc[idx] = G[g.s.values, g.h.values - 1]
    return out


def predict_final(p, T: int, H: int, members: dict, cal: dict | None = None, sets=SEP,
                  calib=SEMI_CALIB) -> np.ndarray:
    """members = recipe.final_members(p, T, H): {name: [S, H]}. Coefficients from every calibration origin < T."""
    if cal is None:
        cal = _calibration(p, load_preds(recipe.MEMBER_NAMES, p), sets, calib)
    return correct_sets(p, T, members, recipe.forecast_mask(p, T, H), fit_betas(p, cal, T), sets)


def describe() -> dict:
    return {"correction": "per learner set (prod / lvl), averaged", "sets": SEP,
            "coefficients_by_origin": {o: {k: {f: round(v, 4) for f, v in b.items()} for k, b in s.items()}
                                       for o, s in sorted(FITTED.items())}}
