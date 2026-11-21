"""Ensemble of global direct multi-horizon LightGBM learners.

Three diverse members, all trained on (series, origin, horizon 1-19) examples with targets scaled by the
series' 12-month mean and every training target <= the forecast origin (leakage rule of celeris/panel.py):

  tw      base features, Tweedie (power 1.2), 63 leaves                      (= the original gbm_v2 learner)
  twf2    base + pooled-growth features, Tweedie (power 1.2), 63 leaves
  twf2b   base + pooled-growth features, Tweedie (power 1.3), 127 leaves, min 300 rows per leaf,
          feature fraction 0.6, different seed

The research workflow found these three the best combination in a leave-one-fold-out search over eight
learners (L1 / median, log-L2, linear-weight Tweedie and two-part models were weaker in combination).
Averaging them reduces variance; each member makes different errors.

Training data are built once per origin and feature set and shared by members.
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np

from ..panel import CATS, Panel
from .features import FeatureBuilder, training_set
from .features_pooled import PooledFeatureBuilder

FIRST_ORIGIN = 14
BASE = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
            bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=6, seed=7)
MEMBERS = {
    "tw": dict(params=dict(BASE, objective="tweedie", tweedie_variance_power=1.2), rounds=600, fb="base"),
    "twf2": dict(params=dict(BASE, objective="tweedie", tweedie_variance_power=1.2), rounds=600, fb="pooled"),
    "twf2b": dict(params=dict(BASE, objective="tweedie", tweedie_variance_power=1.3, num_leaves=127,
                              min_data_in_leaf=300, feature_fraction=0.6, seed=11), rounds=500, fb="pooled"),
}


def train_origins(T: int, step: int = 2) -> list[int]:
    return list(range(T - 1, FIRST_ORIGIN - 1, -step))[::-1]


class Ensemble:
    def __init__(self, p: Panel, members=None, step: int = 2, threads: int | None = None):
        self.p = p
        self.members = dict(members or MEMBERS)
        self.step = step
        self.threads = threads
        self.fbs = {"base": FeatureBuilder(p), "pooled": PooledFeatureBuilder(p)}
        self.models: dict[int, dict] = {}

    def _data(self, T: int, kind: str):
        X, y, w, meta = training_set(self.fbs[kind], train_origins(T, self.step), max_target=T)
        X = X.astype({c: np.float32 for c in X.columns if X[c].dtype == np.float64})
        return X, np.clip(y, 0, 20), w

    def fit(self, T: int, verbose: bool = True) -> dict:
        out = {}
        cache = {}
        for name, spec in self.members.items():
            t0 = time.time()
            if spec["fb"] not in cache:
                cache[spec["fb"]] = self._data(T, spec["fb"])
            X, y, w = cache[spec["fb"]]
            params = dict(spec["params"])
            if self.threads:
                params["num_threads"] = self.threads
            ds = lgb.Dataset(X, y, weight=w, categorical_feature=[c for c in CATS if c in X.columns], free_raw_data=False)
            out[name] = (lgb.train(params, ds, num_boost_round=spec["rounds"]), list(X.columns))
            if verbose:
                print(f"    {name} @T={T}: {len(X):,} rows, {X.shape[1]} features, {time.time() - t0:.0f}s", flush=True)
        self.models[T] = out
        return out

    def predict_members(self, T: int, H: int) -> dict[str, np.ndarray]:
        p = self.p
        models = self.models.get(T) or self.fit(T)
        res = {}
        built = {}
        for name, (model, cols) in models.items():
            kind = self.members[name]["fb"]
            if kind not in built:
                built[kind] = self.fbs[kind].build(T, np.arange(p.S), range(1, H + 1))
            X, s, t, sc = built[kind]
            X = X[cols].astype({c: np.float32 for c in cols if X[c].dtype == np.float64})
            pred = np.clip(model.predict(X), 0, None) * sc
            a = np.zeros((p.S, H))
            a[s, t - T - 1] = pred
            res[name] = a
        return res

    def predict(self, T: int, H: int) -> np.ndarray:
        m = self.predict_members(T, H)
        return np.mean(np.stack(list(m.values())), axis=0)

    def feature_importance(self, T: int) -> list[dict]:
        rows = []
        for name, (model, cols) in self.models.get(T, {}).items():
            gain = model.feature_importance("gain")
            tot = gain.sum() or 1.0
            for c, g in zip(cols, gain):
                rows.append(dict(Member=name, Feature=c, Gain_Share=float(g / tot)))
        return rows
