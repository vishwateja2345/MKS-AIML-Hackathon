"""Experiment runner for the r2f feature study (twf2 learner spec, num_threads=2).

One training superset (all r2f groups) is built per origin and shared by every spec; a spec selects columns
(pooled base features + chosen groups - dropped columns) and optionally overrides LightGBM params / rounds / seed.
Training data and prediction features follow celeris.models.ensemble exactly (training_set per origin with
max_target = T, y clipped to [0, 20], weights from training_set, categorical CATS, predictions x series scale).

    from research.round2 import r2f_runner as R
    D = R.superset(p, T)                       # training superset at origin T (targets <= T)
    PF = R.prediction_frame(p, T)              # features of every series at T for h = 1..19
    F, model = R.fit_predict(p, T, spec, D, PF)   # [S, 19] forecast
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from celeris.backtest import eval_frame
from celeris.models import ensemble
from celeris.models.features import training_set
from celeris.models.features_pooled import EXTRA as POOLED_EXTRA
from celeris.panel import CATS, Panel

from .r2f_features import ALL_GROUPS, GROUPS, R2FFeatureBuilder, group_columns

H = 19
TWF2 = ensemble.MEMBERS["twf2"]
TWF2B = ensemble.MEMBERS["twf2b"]
TW = ensemble.MEMBERS["tw"]

_FB: dict = {}


def fb_key(spec: dict | None) -> tuple:
    """Builder identity of a spec: () = R2FFeatureBuilder with every group; ("scale", level, a) = R2FScaleBuilder."""
    fb = (spec or {}).get("fb")
    return tuple(fb) if fb else ()


def builder(p: Panel, groups=ALL_GROUPS, key: tuple = ()) -> R2FFeatureBuilder:
    k = (id(p), tuple(groups), tuple(key))
    if k not in _FB:
        if len(_FB) > 3:
            _FB.clear()
        if key and key[0] == "scale":
            from .r2f_scale import R2FScaleBuilder
            _FB[k] = R2FScaleBuilder(p, groups=groups, level=key[1], a=float(key[2]))
        else:
            _FB[k] = R2FFeatureBuilder(p, groups=groups)
    return _FB[k]


def _f32(X: pd.DataFrame) -> pd.DataFrame:
    return X.astype({c: np.float32 for c in X.columns if X[c].dtype == np.float64})


def train_origins(T: int, step: int = 2, start: int = 1) -> list[int]:
    """Training origins T-start, T-start-step, ... >= ensemble.FIRST_ORIGIN (start=1: production)."""
    return list(range(T - start, ensemble.FIRST_ORIGIN - 1, -step))[::-1]


def superset(p: Panel, T: int, step: int = 2, groups=ALL_GROUPS, key: tuple = (), start: int = 1) -> dict:
    """Training examples for forecast origin T (training origins T-start, T-start-step, ... >= 14; targets <= T)."""
    fb = builder(p, groups, key)
    X, y, w, meta = training_set(fb, train_origins(T, step, start), max_target=T)       # as Ensemble._data
    return dict(X=_f32(X), y=np.clip(y, 0, 20), w=w, meta=meta, T=T)


def prediction_frame(p: Panel, T: int, groups=ALL_GROUPS, key: tuple = ()):
    X, s, t, sc = builder(p, groups, key).build(T, np.arange(p.S), range(1, H + 1))
    return _f32(X), s, t, sc


def base_columns(all_cols, member: str = "twf2") -> list[str]:
    """Columns of a production member (tw: base builder; twf2/twf2b: pooled builder) in builder order."""
    new = set(group_columns(ALL_GROUPS)) | {"x_m12_rel"}
    cols = [c for c in all_cols if c not in new]
    if member == "tw":
        cols = [c for c in cols if c not in POOLED_EXTRA]
    return cols


def spec_columns(all_cols, spec: dict) -> list[str]:
    cols = base_columns(all_cols, spec.get("member", "twf2"))
    for g in spec.get("groups", ()):
        cols += [c for c in GROUPS[g] if c in all_cols and c not in cols]
    if fb_key(spec) and "x_m12_rel" in all_cols:
        cols.append("x_m12_rel")
    drop = spec.get("drop", ())
    return [c for c in cols if not any(c == d or (d.endswith("*") and c.startswith(d[:-1])) for d in drop)]


def member_params(spec: dict, threads: int = 2) -> tuple[dict, int]:
    m = {"tw": TW, "twf2": TWF2, "twf2b": TWF2B}[spec.get("member", "twf2")]
    prm = dict(m["params"])
    prm.update(spec.get("params", {}))
    prm["num_threads"] = threads
    return prm, int(spec.get("rounds", m["rounds"]))


def fit(p: Panel, spec: dict, D: dict, threads: int = 2, verbose: bool = True):
    t0 = time.time()
    cols = spec_columns(list(D["X"].columns), spec)
    prm, rounds = member_params(spec, threads)
    if spec.get("mono"):                  # {feature or prefix*: +1 / -1} monotone constraints
        mono = spec["mono"]

        def sign(c):
            for k, v in mono.items():
                if c == k or (k.endswith("*") and c.startswith(k[:-1])):
                    return int(v)
            return 0
        prm["monotone_constraints"] = [sign(c) for c in cols]
        prm.setdefault("monotone_constraints_method", "intermediate")
    ds = lgb.Dataset(D["X"][cols], D["y"], weight=D["w"], categorical_feature=[c for c in CATS if c in cols],
                     free_raw_data=True)
    model = lgb.train(prm, ds, num_boost_round=rounds)
    if verbose:
        print(f"    fit {spec.get('name', '?')} @T={D['T']}: {len(D['y']):,} rows, {len(cols)} features, "
              f"{time.time() - t0:.0f}s", flush=True)
    return model, cols


def predict(p: Panel, T: int, model, cols, PF) -> np.ndarray:
    X, s, t, sc = PF
    pred = np.clip(model.predict(X[cols]), 0, None) * sc
    out = np.zeros((p.S, H))
    out[s, t - T - 1] = pred
    return out


def fit_predict(p: Panel, T: int, spec: dict, D: dict, PF, threads: int = 2, verbose: bool = True):
    model, cols = fit(p, spec, D, threads, verbose)
    return predict(p, T, model, cols, PF), (model, cols)


def scored_frame(p: Panel, T: int, F: np.ndarray, origin: str) -> pd.DataFrame:
    """Same rows and clipping as celeris.backtest.run_backtest."""
    f = eval_frame(p, T)
    f["pred"] = np.clip(np.nan_to_num(F[f.s.values, f.h.values - 1], nan=0.0), 0, None)
    f["Origin"] = origin
    return f
