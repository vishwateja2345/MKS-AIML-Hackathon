"""Base GBM for the `lb` (level / bias) workstream.

Same model as celeris/models/gbm.py (gbm_v2: global direct multi-horizon LightGBM, Tweedie, scaled target), but
  * built on a frozen copy of the feature builder (lb_features_frozen.py) so later edits by other workstreams
    cannot silently change the base the level corrections were tuned on,
  * num_threads=2 by default (shared machine),
  * full [S, H] forecast matrices are cached on disk per origin (outputs/backtest/lb_cache/), so the post-model
    corrections in lb_level.py can be tuned without refitting.
"""
from __future__ import annotations

import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from .. import config as C
from ..panel import CATS, Panel
from .lb_features_frozen import FeatureBuilder, training_set

PARAMS = dict(objective="tweedie", tweedie_variance_power=1.2, learning_rate=0.05, num_leaves=63,
              min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              verbose=-1, num_threads=2, seed=7)
N_ROUNDS = 600
FIRST_ORIGIN = 14
CACHE_DIR = C.BACKTEST_DIR / "lb_cache"

_FB: dict[int, FeatureBuilder] = {}


def _fb(p: Panel) -> FeatureBuilder:
    if id(p) not in _FB:
        _FB.clear()
        _FB[id(p)] = FeatureBuilder(p)
    return _FB[id(p)]


def train_origins(T: int, step: int = 2) -> list[int]:
    return list(range(T - 1, FIRST_ORIGIN - 1, -step))[::-1]


def fit(p: Panel, T: int, params=None, n_rounds: int = N_ROUNDS, step: int = 2, verbose: bool = True):
    fb = _fb(p)
    t0 = time.time()
    X, y, w, meta = training_set(fb, train_origins(T, step), max_target=T)
    y = np.clip(y, 0, 20)
    cats = [c for c in CATS if c in X.columns]
    ds = lgb.Dataset(X, y, weight=w, categorical_feature=cats, free_raw_data=False)
    model = lgb.train(params or PARAMS, ds, num_boost_round=n_rounds)
    if verbose:
        print(f"    lb_gbm fit @T={T}: {len(X):,} rows, {X.shape[1]} features, {time.time() - t0:.0f}s", flush=True)
    return model, list(X.columns)


def predict_with(p: Panel, model, cols, T: int, H: int) -> np.ndarray:
    fb = _fb(p)
    X, s, t, sc = fb.build(T, np.arange(p.S), range(1, H + 1))
    pred = np.clip(model.predict(X[cols]), 0, None) * sc
    out = np.zeros((p.S, H))
    out[s, t - T - 1] = pred
    return out


def cache_path(T: int, tag: str = "base") -> Path:
    return CACHE_DIR / f"gbm_{tag}_T{T}.npy"


def base_forecast(p: Panel, T: int, H: int, tag: str = "base", params=None, refit: bool = False) -> np.ndarray:
    """Full [S, H] base GBM forecast at origin T (cached)."""
    f = cache_path(T, tag)
    if f.exists() and not refit:
        F = np.load(f)
        if F.shape == (p.S, H):
            return F
    model, cols = fit(p, T, params)
    F = predict_with(p, model, cols, T, H)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(f, F)
    return F


def predict(p: Panel, T: int, H: int) -> np.ndarray:
    """Backtest-compatible base forecast (equivalent to gbm_v2)."""
    return base_forecast(p, T, H)
