"""The production recipe: which models are combined and how.

This is the single place that defines the final forecast. The forecasting stage (celeris/forecast.py) calls:
  BACKTEST_COMPONENTS  {name: predict(p, T, H)} run through the rolling-origin backtest,
  calibrate(p, fresh)  member forecasts at the extra calibration origins (cached like the backtest),
  combine_backtest(p, res) -> combined backtest prediction (column 'final'),
  predict_final(p, T, H)   -> [S, H] forecast at origin T (same recipe, refitted at T),
  describe()               -> dict for forecast_summary.json.

Recipe v4 = recipe v3 stacked with two external model families (celeris/models/stack.py, external.py):
  final = the equal-weight average of ours + Fable structural + Astra dynamic factors + Astra cadence model (weights fitted on
  earlier origins scored worse out of sample, research/round4). 'ours' is recipe v3 below. The external code is vendored in external/.

Recipe v3 ('ours'):
  members     six global LightGBM learners, base forecast = their mean
                ens_tw, ens_twf2, ens_twf2b   production features, training origins T-1, T-3, ...  (ensemble.py)
                lvl_tw, lvl_twf2, lvl_twf2b   + series-level and macro-path features, origins T-2, T-4, ...
                                              (ensemble_level.py, features_level.py)
  correction  F x clip(exp(b . z), 0.5, 2) with six signals known at the origin: family macro path, EV and ICE
              adoption paths, two long-window level anchors and a family x powertrain growth check
              (correction.py). The coefficients b are fitted by L1 (WAPE) on the base forecast's own errors at
              EARLIER calibration origins, using only actuals known at the forecast origin.

Calibration origins are 2021-03 and then every quarter from 2021-09 to 2026-03 (20 origins). They include the five
backtest origins, so every backtest fold is corrected with coefficients fitted only on origins before it (strictly
nested). The final forecast at 2026-10 uses all twenty, with target months up to 2026-10. Quarterly calibration
beat semiannual in every fold, also when the choice is made on earlier origins only.

Found by the round-2 research workflow (research/round2/): v2 (3 learners x fixed-strength macro, EV and 36-month
anchor) scored 0.2682 WAPE; v3 scores 0.2635 with the same leak-free harness.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as C
from ..backtest import run_backtest
from ..panel import Panel
from . import correction, ensemble, ensemble_level, external, stack

METHOD_LABEL = "Stacked ensemble: LightGBM x nested correction + structural + dynamic-factor models"
PROD_MEMBERS = [f"ens_{m}" for m in ensemble.MEMBERS]
LEVEL_MEMBERS = list(ensemble_level.MEMBERS)
MEMBER_NAMES = PROD_MEMBERS + LEVEL_MEMBERS
CALIB_ORIGINS = ["2021-03"] + [f"{y}-{m:02d}" for y in range(2021, 2027) for m in (3, 6, 9, 12)
                               if "2021-09" <= f"{y}-{m:02d}" <= "2026-03"]
EXTRA_CALIB = [o for o in CALIB_ORIGINS if o not in C.BACKTEST_ORIGINS]

_ENS: dict = {}
_CAL: dict = {}
_BETA: dict = {}
_MEMBER_ROWS: dict = {}     # member forecasts of every calibration origin (+ their mean)
_OURS: dict = {}            # our corrected forecast at every calibration origin (nested)
_STACK: dict = {}
_W: dict = {}
WEIGHTS: dict = {}          # {origin month: stack weights} fitted in this run (reported by describe())
FITTED: dict = {}             # {origin month: coefficients} fitted in this run (reported by describe())
_IMP_PATH = C.BACKTEST_DIR / "final_importance.csv"


def _ens(p: Panel) -> ensemble.Ensemble:
    if ("prod", id(p)) not in _ENS:
        _ENS.clear()
        _ENS[("prod", id(p))] = ensemble.Ensemble(p)
        _ENS[("lvl", id(p))] = ensemble_level.LevelEnsemble(p)
    return _ENS[("prod", id(p))]


def _lens(p: Panel) -> ensemble_level.LevelEnsemble:
    _ens(p)
    return _ENS[("lvl", id(p))]


def _member(name: str):
    def predict(p: Panel, T: int, H: int) -> np.ndarray:
        if name in PROD_MEMBERS:
            e, key = _ens(p), name[len("ens_"):]
        else:
            e, key = _lens(p), name
        if T not in e.models:
            e.fit(T)
        return e.predict_members(T, H)[key]
    return predict


BACKTEST_COMPONENTS = {n: _member(n) for n in MEMBER_NAMES}


# ---------------------------------------------------------------------------------------------- calibration
def _calib_path(name: str):
    return C.BACKTEST_DIR / f"calib_{name}.parquet"


def calibrate(p: Panel, fresh: bool = False) -> None:
    """Member forecasts at the calibration origins that are not backtest origins, cached in
    outputs/backtest/calib_<member>.parquet (same columns as the backtest predictions). Only origins missing from
    the cache are fitted (all of them with fresh=True)."""
    for n, fn in BACKTEST_COMPONENTS.items():
        f = _calib_path(n)
        old = pd.read_parquet(f) if (f.exists() and not fresh) else None
        have = set(old.Origin) if old is not None else set()
        todo = [o for o in EXTRA_CALIB if o not in have]
        if not todo:
            continue
        r = run_backtest(fn, f"calib_{n}", origins=todo, panel=p, save=False)
        new = r[["Origin", "s", "t", "h", "actual", "pred"]]
        out = new if old is None else pd.concat([old[old.Origin.isin(EXTRA_CALIB)], new], ignore_index=True)
        out.sort_values(["Origin", "h", "s"]).reset_index(drop=True).to_parquet(f, index=False)
    _CAL.clear()
    for d in (_MEMBER_ROWS, _OURS, _STACK, _W):
        d.clear()


def calibration_frame(p: Panel, res: pd.DataFrame | None = None) -> pd.DataFrame:
    """Rows (origin, series, month) of every calibration origin with the base forecast and the correction signals.
    Backtest origins come from `res` (or the saved backtest predictions), the others from calib_<member>."""
    if id(p) in _CAL and res is None:
        return _CAL[id(p)]
    calibrate(p)
    frames = []
    if res is None:
        from ..backtest import load_preds
        res = load_preds(MEMBER_NAMES, p)
    frames.append(res[["Origin", "s", "t", "h", "actual"] + MEMBER_NAMES])
    extra = None
    for n in MEMBER_NAMES:
        d = pd.read_parquet(_calib_path(n)).rename(columns={"pred": n})
        d = d[d.Origin.isin(EXTRA_CALIB)]
        extra = d if extra is None else extra.merge(d[["Origin", "s", "t", n]], on=["Origin", "s", "t"], how="inner")
    frames.append(extra)
    rows = []
    for fr in frames:
        for o, g in fr.groupby("Origin"):
            if o not in CALIB_ORIGINS:
                continue
            base = g[MEMBER_NAMES].clip(lower=0).mean(axis=1).values
            rows.append(correction.calibration_rows(p, p.mpos[o], g, base))
    cal = pd.concat(rows, ignore_index=True)
    member_rows = pd.concat([fr[fr.Origin.isin(CALIB_ORIGINS)] for fr in frames], ignore_index=True)
    member_rows["base"] = member_rows[MEMBER_NAMES].clip(lower=0).mean(axis=1)
    _MEMBER_ROWS[id(p)] = member_rows
    for d in (_OURS, _STACK, _W):
        d.clear()
    _CAL[id(p)] = cal
    _BETA.clear()
    return cal


def betas(p: Panel, T: int, res: pd.DataFrame | None = None) -> dict:
    """Correction coefficients for origin T: calibration origins < T, target months <= T."""
    key = (id(p), T)
    if key not in _BETA or res is not None:
        _BETA[key] = correction.fit(p, calibration_frame(p, res), T)
        FITTED[p.months[T]] = _BETA[key]
    return _BETA[key]


# ---------------------------------------------------------------------------------------------- recipe
def ours_backtest(p: Panel, res: pd.DataFrame) -> pd.Series:
    """Our corrected forecast: mean of the six learners, then the correction with coefficients fitted on calibration origins
    before each fold."""
    base = res[MEMBER_NAMES].clip(lower=0).mean(axis=1)
    calibration_frame(p, res)
    out = base.copy()
    for o, idx in res.groupby("Origin").groups.items():
        T = p.mpos[o]
        g = res.loc[idx]
        F = np.zeros((p.S, C.HORIZON))
        F[g.s.values, g.h.values - 1] = base.loc[idx].values
        mask = np.zeros_like(F, dtype=bool)
        mask[g.s.values, g.h.values - 1] = True        # series totals over the scored cells only
        G = correction.correct(p, T, F, betas(p, T), mask)
        out.loc[idx] = G[g.s.values, g.h.values - 1]
    return out


def ours_calibration(p: Panel, res: pd.DataFrame | None = None) -> pd.DataFrame:
    """Our corrected forecast at every calibration origin; the correction of an origin is fitted on earlier origins only."""
    if id(p) not in _OURS:
        calibration_frame(p, res)
        rows = _MEMBER_ROWS[id(p)].reset_index(drop=True)
        rows["ours"] = np.nan
        for o, idx in rows.groupby("Origin").groups.items():
            T = p.mpos[o]
            g = rows.loc[idx]
            F = np.zeros((p.S, C.HORIZON))
            F[g.s.values, g.h.values - 1] = g.base.values
            mask = np.zeros_like(F, dtype=bool)
            mask[g.s.values, g.h.values - 1] = True
            G = correction.correct(p, T, F, betas(p, T), mask)
            rows.loc[idx, "ours"] = G[g.s.values, g.h.values - 1]
        _OURS[id(p)] = rows[["Origin", "s", "t", "h", "actual", "ours"]]
    return _OURS[id(p)]


def stack_table(p: Panel, res: pd.DataFrame | None = None) -> pd.DataFrame:
    if id(p) not in _STACK:
        _STACK[id(p)] = stack.table(p, ours_calibration(p, res))
    return _STACK[id(p)]


def weights(p: Panel, T: int, res: pd.DataFrame | None = None) -> np.ndarray:
    """Stack weights for origin T: equal (production) or, with stack.FITTED, fitted on calibration origins before T
    with target months <= T."""
    key = (id(p), T)
    if key not in _W:
        _W[key] = stack.fit_weights(stack_table(p, res), T) if stack.FITTED else stack.equal_weights()
        WEIGHTS[p.months[T]] = {n: float(x) for n, x in zip(stack.NAMES, _W[key])}
    return _W[key]


def ensure_external(fresh: bool = False, verbose: bool = True) -> None:
    """Cached forecasts of the vendored external solutions at every calibration origin and at the final origin."""
    external.ensure(CALIB_ORIGINS, C.FINAL_ORIGIN, fresh=fresh, verbose=verbose)
    for d in (_STACK, _W):
        d.clear()


def combine_backtest(p: Panel, res: pd.DataFrame, parts: bool = False):
    """The stack for the backtest rows, with weights fitted on calibration origins before each fold (stack.py).
    parts=True also returns the component forecasts (columns ours, fable_structural, ...)."""
    ours = ours_backtest(p, res)
    if not external.available():
        print("WARNING: external forecasts are missing; the recipe falls back to our corrected forecast alone", flush=True)
        return (ours, pd.DataFrame({"ours": ours})) if parts else ours
    ext = external.component_frame(p)[["Origin", "s", "t"] + stack.EXTERNAL]
    comp = res[["Origin", "s", "t"]].merge(ext, on=["Origin", "s", "t"], how="left")
    comp.index = res.index
    comp["ours"] = ours
    for c in stack.EXTERNAL:
        comp[c] = comp[c].fillna(comp["ours"])
    final = ours.copy()
    for o, idx in res.groupby("Origin").groups.items():
        w = weights(p, p.mpos[o])
        final.loc[idx] = stack.blend(w, {n: comp.loc[idx, n].values for n in stack.NAMES})
    return (final, comp[stack.NAMES]) if parts else final


def forecast_mask(p: Panel, T: int, H: int) -> np.ndarray:
    """Cells forecast at T: test rows up to EOL (the backtest scores the same kind of cells)."""
    cols = np.arange(T + 1, T + H + 1)
    cols_c = np.minimum(cols, p.M - 1)
    return p.in_test[:, cols_c] & (cols[None, :] <= p.eol_idx[:, None]) & (cols[None, :] < p.M)


_CODE_FILES = ("features.py", "features_pooled.py", "features_level.py", "ensemble.py", "ensemble_level.py")


def _fingerprint(p: Panel, T: int) -> str:
    """Hash of everything the member models see at origin T: training data and weights, spans and lifecycle dates,
    customer per month and switches, events, attributes, macro, member specs and the feature / model code."""
    h = hashlib.md5()
    arrays = [p.Y[:, :T + 1], p.W[:, :T + 1], p.active, p.macro.values, p.launch_idx, p.eol_idx, p.switch_idx,
              p.cust_code_hist, p.helios_step, p.price_inc_next_jan] + [p.events[k] for k in sorted(p.events)]
    for a in arrays:
        h.update(np.ascontiguousarray(np.nan_to_num(np.asarray(a, dtype=np.float64), nan=-1.0)).tobytes())
    h.update(pd.util.hash_pandas_object(p.att.astype(str), index=False).values.tobytes())
    h.update(repr(sorted((k, sorted(v["params"].items()), v["rounds"], v.get("fb")) for k, v in
                         {**ensemble.MEMBERS, **ensemble_level.MEMBERS}.items())).encode())
    for fn in _CODE_FILES:
        h.update((Path(__file__).parent / fn).read_text(encoding="utf-8").encode())   # universal newlines
    h.update(",".join(MEMBER_NAMES).encode())
    return h.hexdigest()


def final_members(p: Panel, T: int, H: int, fresh: bool = False) -> dict:
    """Member forecasts at origin T, refitted unless outputs/backtest/final_members.npz holds a fit on the same
    inputs and code (_fingerprint)."""
    f = C.BACKTEST_DIR / "final_members.npz"
    key = _fingerprint(p, T)
    if not fresh and f.exists():
        z = np.load(f, allow_pickle=False)
        if str(z["fingerprint"]) == key and int(z["T"]) == T and z[MEMBER_NAMES[0]].shape[1] == H:
            return {n: z[n] for n in MEMBER_NAMES}
    e, le = _ens(p), _lens(p)
    e.fit(T)
    le.fit(T)
    m = {**{f"ens_{k}": v for k, v in e.predict_members(T, H).items()}, **le.predict_members(T, H)}
    np.savez_compressed(f, fingerprint=key, T=T, **{n: m[n].astype(np.float64) for n in MEMBER_NAMES})
    pd.DataFrame(e.feature_importance(T) + le.feature_importance(T)).to_csv(_IMP_PATH, index=False)
    return m


def predict_final(p: Panel, T: int, H: int, fresh: bool = False, parts: bool = False):
    """[S, H] stacked forecast at origin T; parts=True also returns our corrected forecast alone (used for the planned event)."""
    m = final_members(p, T, H, fresh)
    F = np.mean([np.clip(m[n], 0, None) for n in MEMBER_NAMES], axis=0)
    ours = correction.correct(p, T, F, betas(p, T), forecast_mask(p, T, H))
    if not external.available():
        return (ours, ours) if parts else ours
    final = stack.blend(weights(p, T), {"ours": ours, **external.final_matrices(p, T, H)})
    return (final, ours) if parts else final


def feature_importance(p: Panel, T: int) -> list[dict]:
    """Gain shares of the members fitted at T (saved with the final fit, so a cached run reports them too)."""
    rows = _ens(p).feature_importance(T) + _lens(p).feature_importance(T)
    if not rows and _IMP_PATH.exists():
        rows = pd.read_csv(_IMP_PATH).to_dict(orient="records")
    return rows


def describe() -> dict:
    d = {"label": METHOD_LABEL,
         "members": {**{f"ens_{k}": {"params": v["params"], "rounds": v["rounds"], "features": v["fb"],
                                      "training_origins": "T-1, T-3, ..."} for k, v in ensemble.MEMBERS.items()},
                     **{k: {"params": v["params"], "rounds": v["rounds"], "features": "level (features_level.py)",
                            "training_origins": "T-2, T-4, ..."} for k, v in ensemble_level.MEMBERS.items()}},
         "correction": {"signals": list(correction.FEATURES), "ridge": correction.RIDGE, "clip": list(correction.CLIP),
                        "aggregate_penalty": {"family_month": correction.LAM_FAM, "total_month": correction.LAM_TOT},
                        "ew_anchor": {"half_life": correction.EW_HALF_LIFE, "window": correction.EW_WINDOW,
                                      "min_months": correction.EW_MIN_MONTHS}},
         "calibration_origins": CALIB_ORIGINS,
         "stack": {"components": stack.NAMES, "weighting": "fitted on earlier origins" if stack.FITTED else "equal",
                   "external_solutions": {"fable": external.SOLUTION_COLUMNS["fable"], "astra": external.SOLUTION_COLUMNS["astra"]}}}
    if WEIGHTS:
        d["stack"]["weights_by_origin"] = {o: {k: round(v, 4) for k, v in w.items()} for o, w in sorted(WEIGHTS.items())}
    if FITTED:
        d["coefficients_by_origin"] = {o: {k: round(v, 4) for k, v in b.items()} for o, b in sorted(FITTED.items())}
    return d
