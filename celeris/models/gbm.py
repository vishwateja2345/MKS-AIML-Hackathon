"""Global direct multi-horizon gradient-boosting model (LightGBM, Tweedie loss on scaled demand).

One model is trained on (series, origin, horizon 1-19) examples pooled across all series, so short or noisy
series borrow strength from the rest. Training origins are spaced every `step` months up to the forecast
origin; targets never go beyond the origin (no look-ahead).
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np

from ..panel import CATS, Panel
from .features import FeatureBuilder, training_set

PARAMS = dict(objective="tweedie", tweedie_variance_power=1.2, learning_rate=0.05, num_leaves=63,
              min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              verbose=-1, num_threads=4, seed=7)
N_ROUNDS = 600
FIRST_ORIGIN = 14          # 2020-03: at least 14 months of history before the first training origin


def train_origins(T: int, step: int = 2) -> list[int]:
    return list(range(T - 1, FIRST_ORIGIN - 1, -step))[::-1]


_FB: dict[int, FeatureBuilder] = {}


def _fb(p: Panel) -> FeatureBuilder:
    if id(p) not in _FB:
        _FB.clear()
        _FB[id(p)] = FeatureBuilder(p)
    return _FB[id(p)]


def fit(p: Panel, T: int, params=None, n_rounds: int = N_ROUNDS, step: int = 2, verbose: bool = False):
    fb = _fb(p)
    t0 = time.time()
    X, y, w, meta = training_set(fb, train_origins(T, step), max_target=T)
    y = np.clip(y, 0, 20)
    cats = [c for c in CATS if c in X.columns]
    ds = lgb.Dataset(X, y, weight=w, categorical_feature=cats, free_raw_data=False)
    model = lgb.train(params or PARAMS, ds, num_boost_round=n_rounds)
    if verbose:
        print(f"    fit @T={T}: {len(X):,} rows, {X.shape[1]} features, {time.time() - t0:.0f}s", flush=True)
    return model, list(X.columns)


def predict_with(p: Panel, model, cols, T: int, H: int) -> np.ndarray:
    fb = _fb(p)
    ser = np.arange(p.S)
    X, s, t, sc = fb.build(T, ser, range(1, H + 1))
    pred = np.clip(model.predict(X[cols]), 0, None) * sc
    out = np.zeros((p.S, H))
    out[s, t - T - 1] = pred
    return out


def make_predict(params=None, n_rounds: int = N_ROUNDS, step: int = 2, store: dict | None = None):
    """Return a backtest-compatible predict(p, T, H) closure; trained models are kept in `store`."""
    def predict(p: Panel, T: int, H: int) -> np.ndarray:
        model, cols = fit(p, T, params, n_rounds, step, verbose=True)
        if store is not None:
            store[T] = (model, cols)
        return predict_with(p, model, cols, T, H)
    return predict
