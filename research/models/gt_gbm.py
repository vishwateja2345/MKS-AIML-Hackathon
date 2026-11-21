"""Tuned global direct multi-horizon LightGBM (prefix gt = GBM tuning).

Same model family as celeris/models/gbm.py (one LightGBM on (series, origin, horizon 1-19) examples, target =
demand / series scale at the origin, Tweedie loss), driven by a SPEC dict so loss, capacity, training-origin
spacing, recency weighting, feature groups, target clipping, seed bagging and horizon buckets can be varied and
measured. Features come from celeris/models/gt_features.py (frozen copy of features.py + optional extra groups).

Leakage rule (celeris/panel.py): at forecast origin T every training example comes from a training origin T' < T
and has a target month t = T' + h <= T; features of an example at T' only use actuals <= T'. Macro, calendar and
lifecycle inputs may be used for any month.

Usage
    from celeris.models import gt_gbm
    predict = gt_gbm.make_predict("best")          # or a spec dict built with gt_gbm.spec(...)
    F = predict(panel, T, H)                       # ndarray [S, H]
"""
from __future__ import annotations

import time
from math import gcd

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..panel import CATS, Panel
from .gt_features import EXTRA_GROUPS, FeatureBuilder

FIRST_ORIGIN = 14          # 2020-03, as gbm.py

BASE_PARAMS = dict(objective="tweedie", tweedie_variance_power=1.2, learning_rate=0.05, num_leaves=63,
                   min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                   verbose=-1, num_threads=2, seed=7)

# step/offsets: training origins T-1-offset, T-1-offset-step, ... (one member model per offset, averaged)
# tau: recency weight exp(-(T - T')/tau) on examples from training origin T' (None = off)
# extra: gt_features.EXTRA_GROUPS to add; drop: feature names (prefix* allowed) to remove
# clip: cap on the scaled target; seeds: one member per seed (averaged); hbuckets: [(h_lo, h_hi), ...] one member
# per bucket; wpow: example weight = Model_Weight * scale**wpow (0.5 = gbm_v2); max_age: only training origins with
# T - T' <= max_age
DEFAULT = dict(params=BASE_PARAMS, rounds=600, step=2, offsets=(0,), tau=None, extra=(), drop=(), clip=20.0,
               seeds=(7,), hbuckets=None, min_origin=FIRST_ORIGIN, wpow=0.5, max_age=None)


def spec(**kw) -> dict:
    """DEFAULT updated with kw. LightGBM params can be given as params={...} or as p_<name>=value."""
    s = dict(DEFAULT)
    pr = dict(BASE_PARAMS)
    pr.update(kw.pop("params", {}))
    for k in [k for k in kw if k.startswith("p_")]:
        pr[k[2:]] = kw.pop(k)
    s.update(kw)
    s["params"] = pr
    return s


SPECS: dict[str, dict] = {
    "base": spec(),          # replica of gbm_v2 (num_threads=2)
}


# ---------------------------------------------------------------------------------------------- data
_FB: dict[int, FeatureBuilder] = {}


def feature_builder(p: Panel) -> FeatureBuilder:
    if id(p) not in _FB:
        _FB.clear()
        _FB[id(p)] = FeatureBuilder(p, extra=tuple(EXTRA_GROUPS))
    return _FB[id(p)]


def _f32(X: pd.DataFrame) -> pd.DataFrame:
    """All columns float32 (categorical codes included), so LightGBM gets one float32 matrix (no float64 upcast)."""
    return X.astype(np.float32)


def superset_step(specs) -> int:
    """Origin spacing of a training superset that contains every origin the specs need."""
    g = 0
    for sp in specs:
        st = sp["step"] if tuple(sp["offsets"]) == (0,) else 1
        g = gcd(g, st)
    return max(g, 1)


def training_superset(p: Panel, T: int, step: int = 1, min_origin: int = FIRST_ORIGIN, hs=range(1, 20)) -> dict:
    """All training examples for forecast origin T from training origins T-1, T-1-step, ... >= min_origin, with
    every feature group. Targets are always <= T (leakage rule)."""
    fb = feature_builder(p)
    Xs, ys, Ws, scs, Tos, hs_ = [], [], [], [], [], []
    for To in range(T - 1, min_origin - 1, -step)[::-1]:
        ser = np.flatnonzero(p.alive_at(To, min_history=4))
        X, s, t, sc = fb.build(To, ser, hs)
        keep = t <= T
        X, s, t, sc = X[keep], s[keep], t[keep], sc[keep]
        y = p.Y[s, t]
        w = p.W[s, t]
        ok = ~np.isnan(y) & p.active[s, t] & (w > 0)
        Xs.append(_f32(X[ok].reset_index(drop=True)))
        ys.append((y[ok] / sc[ok]).astype(np.float64))
        Ws.append(w[ok].astype(np.float64))
        scs.append(sc[ok].astype(np.float64))
        Tos.append(np.full(int(ok.sum()), To, dtype=np.int16))
        hs_.append((t[ok] - To).astype(np.int16))
    return dict(X=pd.concat(Xs, ignore_index=True), y=np.concatenate(ys), W=np.concatenate(Ws),
                sc=np.concatenate(scs), To=np.concatenate(Tos), h=np.concatenate(hs_), T=T)


def feature_columns(all_cols, sp: dict) -> list[str]:
    extra_all = set(sum(EXTRA_GROUPS.values(), []))
    keep_extra = set(sum([EXTRA_GROUPS[g] for g in sp["extra"]], []))
    out = []
    for c in all_cols:
        if c in extra_all and c not in keep_extra:
            continue
        if any((d.endswith("*") and c.startswith(d[:-1])) or c == d for d in sp["drop"]):
            continue
        out.append(c)
    return out


def _row_mask(D: dict, sp: dict, offset: int, hb=None) -> np.ndarray:
    T, To, h = D["T"], D["To"].astype(int), D["h"].astype(int)
    m = ((T - 1 - To - offset) % sp["step"] == 0) & (To <= T - 1 - offset) & (To >= sp["min_origin"])
    if sp.get("max_age") is not None:
        m &= (T - To) <= sp["max_age"]
    if hb is not None:
        m &= (h >= hb[0]) & (h <= hb[1])
    return m


def _weights(D: dict, m: np.ndarray, sp: dict) -> np.ndarray:
    w = D["W"][m] * D["sc"][m] ** sp["wpow"]
    if sp["tau"]:
        w = w * np.exp(-(D["T"] - D["To"][m].astype(float)) / sp["tau"])
    return w


# ---------------------------------------------------------------------------------------------- fit / predict
def fit(p: Panel, T: int, sp: dict, D: dict | None = None, verbose: bool = True):
    """Train every member model of a spec at origin T. Returns a list of (booster, columns, h-bucket)."""
    t0 = time.time()
    if D is None:
        D = training_superset(p, T, step=superset_step([sp]), min_origin=sp["min_origin"])
    cols = feature_columns(D["X"].columns, sp)
    cats = [c for c in CATS if c in cols]
    members, nrows = [], 0
    for off in sp["offsets"]:
        for hb in (sp["hbuckets"] or [None]):
            m = _row_mask(D, sp, off, hb)
            nrows += int(m.sum())
            ds = lgb.Dataset(D["X"].loc[m, cols], np.clip(D["y"][m], 0, sp["clip"]), weight=_weights(D, m, sp),
                             categorical_feature=cats, free_raw_data=True)
            for sd in sp["seeds"]:
                # vary only the bagging / feature-sampling seeds: the constructed Dataset (bins) is shared
                prm = dict(sp["params"], bagging_seed=sd, feature_fraction_seed=sd)
                members.append((lgb.train(prm, ds, num_boost_round=sp["rounds"]), cols, hb))
            del ds
    if verbose:
        print(f"    fit @T={T}: {len(members)} model(s), {nrows:,} rows, {len(cols)} features, "
              f"{time.time() - t0:.0f}s", flush=True)
    return members


def prediction_frame(p: Panel, T: int, H: int):
    X, s, t, sc = feature_builder(p).build(T, np.arange(p.S), range(1, H + 1))
    return _f32(X), s, t, sc


def predict_with(p: Panel, members, T: int, H: int, PF=None, num_iteration: int | None = None) -> np.ndarray:
    X, s, t, sc = PF if PF is not None else prediction_frame(p, T, H)
    h = t - T
    pred, cnt = np.zeros(len(X)), np.zeros(len(X))
    for model, cols, hb in members:
        m = np.ones(len(X), dtype=bool) if hb is None else (h >= hb[0]) & (h <= hb[1])
        if m.any():
            pred[m] += np.clip(model.predict(X.loc[m, cols], num_iteration=num_iteration), 0, None)
            cnt[m] += 1
    out = np.zeros((p.S, H))
    out[s, h - 1] = pred / np.maximum(cnt, 1) * sc
    return out


def make_predict(sp="best", store: dict | None = None, verbose: bool = True):
    """Backtest-compatible predict(p, T, H) for a spec (a name in SPECS or a dict from spec())."""
    sp = SPECS[sp] if isinstance(sp, str) else sp

    def predict(p: Panel, T: int, H: int) -> np.ndarray:
        members = fit(p, T, sp, verbose=verbose)
        if store is not None:
            store[T] = members
        return predict_with(p, members, T, H)
    return predict
