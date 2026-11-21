"""Second set of three global LightGBM learners, on the level feature set (recipe v3).

The three learners repeat the production specs of celeris/models/ensemble.py (tw, twf2, twf2b: same LightGBM
parameters, rounds and seeds) but train on features_level.LevelFeatureBuilder: the pooled-growth features plus
ten groups of series-level and macro-path features (41 columns). tw keeps its lighter design without the
pooled-growth columns.

Training origins are T-2, T-4, ... instead of T-1, T-3, ... . This set therefore includes origins in the forecast
origin's calendar month (T-12, T-24, ...), and the two learner sets together use every past month as an origin.
The round-2 research found that the shift helps only together with the level features.

Every training target is <= the forecast origin (training_set(max_target=T)), as in ensemble.py.
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np

from ..panel import CATS, Panel
from .ensemble import FIRST_ORIGIN, MEMBERS as BASE_MEMBERS
from .features import training_set
from .features_level import LEVEL_COLUMNS, LevelFeatureBuilder
from .features_pooled import EXTRA as POOLED_EXTRA

MEMBERS = {f"lvl_{k}": dict(v) for k, v in BASE_MEMBERS.items()}
START = 2                      # first training origin T - START, then every second month


def train_origins(T: int, step: int = 2, start: int = START) -> list[int]:
    return list(range(T - start, FIRST_ORIGIN - 1, -step))[::-1]


def member_columns(all_cols, member: str) -> list[str]:
    """The member's production columns (tw: without pooled growth) followed by every level column."""
    level = set(LEVEL_COLUMNS)
    cols = [c for c in all_cols if c not in level]
    if member.endswith("_tw"):
        cols = [c for c in cols if c not in POOLED_EXTRA]
    return cols + [c for c in LEVEL_COLUMNS if c in all_cols]


def _f32(X):
    return X.astype({c: np.float32 for c in X.columns if X[c].dtype == np.float64})


class LevelEnsemble:
    def __init__(self, p: Panel, threads: int | None = None, step: int = 2, start: int = START):
        self.p = p
        self.threads = threads
        self.step = step
        self.start = start
        self.fb = LevelFeatureBuilder(p)
        self.models: dict[int, dict] = {}

    def fit(self, T: int, verbose: bool = True) -> dict:
        t0 = time.time()
        X, y, w, _ = training_set(self.fb, train_origins(T, self.step, self.start), max_target=T)
        X = _f32(X)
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
            print(f"  level ensemble @T={T}: {time.time() - t0:.0f}s", flush=True)
        self.models[T] = out
        return out

    def predict_members(self, T: int, H: int) -> dict[str, np.ndarray]:
        p = self.p
        models = self.models.get(T) or self.fit(T)
        X, s, t, sc = self.fb.build(T, np.arange(p.S), range(1, H + 1))
        X = _f32(X)
        res = {}
        for name, (model, cols) in models.items():
            a = np.zeros((p.S, H))
            a[s, t - T - 1] = np.clip(model.predict(X[cols]), 0, None) * sc
            res[name] = a
        return res

    def predict(self, T: int, H: int) -> np.ndarray:
        return np.mean(np.stack(list(self.predict_members(T, H).values())), axis=0)

    def feature_importance(self, T: int) -> list[dict]:
        rows = []
        for name, (model, cols) in self.models.get(T, {}).items():
            gain = model.feature_importance("gain")
            tot = gain.sum() or 1.0
            for c, g in zip(cols, gain):
                rows.append(dict(Member=name, Feature=c, Gain_Share=float(g / tot)))
        return rows
