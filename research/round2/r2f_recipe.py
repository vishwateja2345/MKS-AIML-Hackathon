"""Production-shaped r2f recipe (prefix r2f): the three production learners (tw, twf2, twf2b: same LightGBM params,
rounds and seeds) trained on the r2f feature builder (production base/pooled features + ten r2f level / macro groups)
with parity-shifted training origins (T-2, T-4, ...), equal-weight mean, then the production post-model corrections
(celeris.models.postprocess.apply: macro 0.5, EV 0.25, anchor 0.2).

Drop-in for celeris/models/recipe.py (same contract as recipe.py):

    from research.round2 import r2f_recipe as R2
    BACKTEST_COMPONENTS = R2.BACKTEST_COMPONENTS     # {"r2f_p2_tw": f, "r2f_p2_twf2": f, "r2f_p2_twf2b": f}
    MEMBER_NAMES        = R2.MEMBER_NAMES
    combine_backtest    = R2.combine_backtest        # mean of members -> postprocess.apply per origin
    predict_final       = R2.predict_final           # refit at T, mean, postprocess.apply
    feature_importance  = R2.feature_importance
    describe            = R2.describe

Members (feature columns = the production member's columns + every column of R2F_GROUPS):
  r2f_p2_tw     production tw params    + base builder columns + r2f groups   (no pooled-growth columns, as tw)
  r2f_p2_twf2   production twf2 params  + pooled columns       + r2f groups
  r2f_p2_twf2b  production twf2b params + pooled columns       + r2f groups
START = 1 gives the production origin design (T-1, T-3, ...) with member names r2f_tw / r2f_twf2 / r2f_twf2b.

Leakage: features from research/round2/r2f_features.R2FFeatureBuilder (data <= T; switches via Panel.switch_at;
macro / EV paths known for every month); training origins < T and targets <= T via
celeris.models.features.training_set(max_target=T). Tests: research/round2/r2f_test_leakage.py.
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from celeris.models import ensemble, postprocess
from celeris.models.features import training_set
from celeris.models.features_pooled import EXTRA as POOLED_EXTRA
from celeris.panel import CATS, Panel

from .r2f_features import GROUPS, R2FFeatureBuilder, group_columns

R2F_GROUPS = ("lvl", "lvls", "lvlg", "ewm", "ds", "agg", "evp", "mdm", "gmr", "fmac")
METHOD_LABEL = "Global LightGBM ensemble on r2f level features x macro, EV-adoption and level-anchor adjustment"
# training-origin offset: 2 = T-2, T-4, ... (best variant, backtests saved as preds_r2f_p2_*.parquet);
# 1 = production design T-1, T-3, ... (backtests saved as preds_r2f_*.parquet)
START = 2
PREFIX = "r2f_p2_" if START == 2 else "r2f_"
MEMBERS = {f"{PREFIX}{k}": dict(v) for k, v in ensemble.MEMBERS.items()}
MEMBER_NAMES = list(MEMBERS)


def member_columns(all_cols, member: str) -> list[str]:
    """Production columns of the member (tw: no pooled-growth columns) + every r2f group column."""
    new = set(group_columns(GROUPS))
    cols = [c for c in all_cols if c not in new]
    if member.endswith("_tw"):          # the tw learner has no pooled-growth columns (as production)
        cols = [c for c in cols if c not in POOLED_EXTRA]
    return cols + [c for c in group_columns(R2F_GROUPS) if c in all_cols]


def train_origins(T: int, step: int = 2, start: int = 1) -> list[int]:
    """Training origins T-start, T-start-step, ... >= ensemble.FIRST_ORIGIN. start=1 is production (T-1, T-3, ...:
    never the forecast origin's calendar month); start=2 gives T-2, T-4, ..., which include T-12, T-24, ..."""
    return list(range(T - start, ensemble.FIRST_ORIGIN - 1, -step))[::-1]


class R2FEnsemble:
    def __init__(self, p: Panel, threads: int | None = None, step: int = 2, start: int = 1):
        self.p = p
        self.threads = threads
        self.step = step
        self.start = start
        self.fb = R2FFeatureBuilder(p, groups=R2F_GROUPS)
        self.models: dict[int, dict] = {}

    def fit(self, T: int, verbose: bool = True) -> dict:
        t0 = time.time()
        X, y, w, _ = training_set(self.fb, train_origins(T, self.step, self.start), max_target=T)
        X = X.astype({c: np.float32 for c in X.columns if X[c].dtype == np.float64})
        y = np.clip(y, 0, 20)
        out = {}
        for name, spec in MEMBERS.items():
            t1 = time.time()
            cols = member_columns(list(X.columns), name)
            params = dict(spec["params"])
            if self.threads:
                params["num_threads"] = self.threads
            ds = lgb.Dataset(X[cols], y, weight=w, categorical_feature=[c for c in CATS if c in cols],
                             free_raw_data=True)
            out[name] = (lgb.train(params, ds, num_boost_round=spec["rounds"]), cols)
            if verbose:
                print(f"    {name} @T={T}: {len(X):,} rows, {len(cols)} features, {time.time() - t1:.0f}s", flush=True)
        if verbose:
            print(f"  r2f ensemble @T={T}: {time.time() - t0:.0f}s", flush=True)
        self.models[T] = out
        return out

    def predict_members(self, T: int, H: int) -> dict[str, np.ndarray]:
        p = self.p
        models = self.models.get(T) or self.fit(T)
        X, s, t, sc = self.fb.build(T, np.arange(p.S), range(1, H + 1))
        X = X.astype({c: np.float32 for c in X.columns if X[c].dtype == np.float64})
        res = {}
        for name, (model, cols) in models.items():
            a = np.zeros((p.S, H))
            a[s, t - T - 1] = np.clip(model.predict(X[cols]), 0, None) * sc
            res[name] = a
        return res

    def predict(self, T: int, H: int) -> np.ndarray:
        return np.mean(np.stack(list(self.predict_members(T, H).values())), axis=0)


_ENS: dict = {}


def _ens(p: Panel, threads: int | None = None) -> R2FEnsemble:
    if id(p) not in _ENS:
        _ENS.clear()
        _ENS[id(p)] = R2FEnsemble(p, threads=threads, start=START)
    return _ENS[id(p)]


def _member(name: str):
    def predict(p: Panel, T: int, H: int) -> np.ndarray:
        e = _ens(p)
        if T not in e.models:
            e.fit(T)
        return e.predict_members(T, H)[name]
    return predict


BACKTEST_COMPONENTS = {name: _member(name) for name in MEMBER_NAMES}


def combine_backtest(p: Panel, res: pd.DataFrame, members=None) -> pd.Series:
    """Mean of the members, then the production post-model corrections fitted at each origin (as recipe.py)."""
    members = list(members or MEMBER_NAMES)
    base = res[members].mean(axis=1)
    out = base.copy()
    for o, idx in res.groupby("Origin").groups.items():
        T = p.mpos[o]
        g = res.loc[idx]
        F = np.zeros((p.S, 19))
        F[g.s.values, g.h.values - 1] = base.loc[idx].values
        G = postprocess.apply(p, T, F)
        out.loc[idx] = G[g.s.values, g.h.values - 1]
    return out


def predict_final(p: Panel, T: int, H: int) -> np.ndarray:
    e = _ens(p)
    e.fit(T)
    return postprocess.apply(p, T, e.predict(T, H))


def feature_importance(p: Panel, T: int) -> list[dict]:
    rows = []
    for name, (model, cols) in _ens(p).models.get(T, {}).items():
        gain = model.feature_importance("gain")
        tot = gain.sum() or 1.0
        for c, g in zip(cols, gain):
            rows.append(dict(Member=name, Feature=c, Gain_Share=float(g / tot)))
    return rows


def describe() -> dict:
    return {"label": METHOD_LABEL, "feature_groups": list(R2F_GROUPS), "train_origin_start": START,
            "members": {k: {"params": v["params"], "rounds": v["rounds"]} for k, v in MEMBERS.items()},
            "macro_shrink": postprocess.MACRO_SHRINK, "ev_shrink": postprocess.EV_SHRINK,
            "anchor_weight": postprocess.ANCHOR_W}
