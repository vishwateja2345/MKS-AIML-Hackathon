"""Second-learner variants of the global direct multi-horizon LightGBM (prefix ei = ensembles / intermittency).

Same examples and features as celeris/models/gbm.py (copied feature builder in ei_features.py so other work on
features.py cannot change these results), but different loss / target transform / weighting, so the learners
make different errors and can be blended:

  target "scaled"  y / scale(T)                        prediction = f * scale
  target "log1p"   log1p(y / scale(T))                 prediction = expm1(f) * scale  (median-type, no smearing)
  weight "sqrt"    Model_Weight * sqrt(scale)          (as gbm_v2)
  weight "lin"     Model_Weight * scale                (WAPE numerator = sum scale * |y/scale - f/scale|, so an L1
                                                        loss with this weight is the WAPE objective itself)

WAPE is minimised by the conditional median, so an L1 (quantile 0.5) learner with linear scale weights is
aligned with the metric, while the Tweedie learner estimates the mean.

predict(p, T, H) closures are built with make_predict(spec_name). Training origins are every `step` months up to
T and every training target is <= T (leakage rule of celeris/panel.py).
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np

from ..panel import CATS, Panel
from .ei_features import FeatureBuilder, training_set
from .ei_features2 import FeatureBuilder2

# v3 = v2 without the group-level growth ratios (family x region, powertrain, customer): those are the same for every
# series of a group at an origin, so they let the trees memorise the growth regime of each training period.
EXTRA_V3 = ["sku_yoy12", "sku_yoy6", "sku_yoy3", "own_yoy6", "own_yoy3", "ma36", "rel_size", "sku_age"]

FIRST_ORIGIN = 14

BASE = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
            bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=2, seed=7)

SPECS = {
    # replica of gbm_v2 (Tweedie, sqrt weights) for seed/thread-controlled comparisons
    "tw": dict(params=dict(BASE, objective="tweedie", tweedie_variance_power=1.2), target="scaled", weight="sqrt",
               rounds=600),
    # Tweedie with WAPE-aligned linear weights
    "twlin": dict(params=dict(BASE, objective="tweedie", tweedie_variance_power=1.2), target="scaled", weight="lin",
                  rounds=600),
    # median learner: L1 on scaled target, linear weights (= the WAPE objective)
    "l1lin": dict(params=dict(BASE, objective="l1"), target="scaled", weight="lin", rounds=800),
    "l1sqrt": dict(params=dict(BASE, objective="l1"), target="scaled", weight="sqrt", rounds=800),
    # log1p + L2 (geometric-mean / median type)
    "logl2": dict(params=dict(BASE, objective="l2"), target="log1p", weight="lin", rounds=600),
    # Huber on scaled target (robust mean)
    "huber": dict(params=dict(BASE, objective="huber", alpha=0.6), target="scaled", weight="lin", rounds=600),
    # gbm_v2 recipe + pooled growth features
    "twf2": dict(params=dict(BASE, objective="tweedie", tweedie_variance_power=1.2), target="scaled", weight="sqrt",
                 rounds=600, fb="v2"),
    # pooled-growth features, different tree shape / sampling / seed (diversity)
    "twf2b": dict(params=dict(BASE, objective="tweedie", tweedie_variance_power=1.3, num_leaves=127, min_data_in_leaf=300,
                              feature_fraction=0.6, seed=11), target="scaled", weight="sqrt", rounds=500, fb="v2"),
    # pooled-growth features + recency weighting of training origins
    "twf2r": dict(params=dict(BASE, objective="tweedie", tweedie_variance_power=1.2, seed=5), target="scaled",
                  weight="sqrt", rounds=600, fb="v2", tau=36),
    # gbm_v2 recipe + pooled growth features, trained on the origins twf2 skips (T-2, T-4, ...)
    "twf2s": dict(params=dict(BASE, objective="tweedie", tweedie_variance_power=1.2, seed=17), target="scaled",
                  weight="sqrt", rounds=600, fb="v2", offset=2),
    # two-part: occurrence (binary) x size (gamma on positive months), pooled-growth features
    "twopart": dict(twopart=True, clf_params=dict(BASE, objective="binary", num_leaves=31, min_data_in_leaf=200),
                    clf_rounds=300, params=dict(BASE, objective="gamma"), target="scaled", weight="sqrt", rounds=600,
                    fb="v2"),
    # SKU-level growth features only (no group-level growth ratios)
    "twf3": dict(params=dict(BASE, objective="tweedie", tweedie_variance_power=1.2, seed=23), target="scaled",
                 weight="sqrt", rounds=600, fb="v3"),
    # extremely randomised trees on pooled-growth features (diversity member)
    "twf2x": dict(params=dict(BASE, objective="tweedie", tweedie_variance_power=1.2, extra_trees=True, seed=29,
                              learning_rate=0.06), target="scaled", weight="sqrt", rounds=700, fb="v2"),
    # median learner on pooled-growth features (faster schedule)
    "l1f2": dict(params=dict(BASE, objective="l1", learning_rate=0.08, seed=3), target="scaled", weight="lin",
                 rounds=500, fb="v2"),
}


def train_origins(T: int, step: int = 2, offset: int = 1) -> list[int]:
    """Training origins T-offset, T-offset-step, ... (offset 2 gives the origins gbm_v2 skips)."""
    return list(range(T - offset, FIRST_ORIGIN - 1, -step))[::-1]


_FB: dict = {}


def feature_builder(p: Panel, kind: str = "v1") -> FeatureBuilder:
    """kind "v1" = gbm_v2 features (frozen copy), "v2" = + pooled growth features (ei_features2),
    "v3" = v1 + SKU-level / own growth features only."""
    if (id(p), kind) not in _FB:
        if any(k[0] != id(p) for k in _FB):
            _FB.clear()
        _FB[(id(p), kind)] = (FeatureBuilder(p) if kind == "v1" else FeatureBuilder2(p) if kind == "v2"
                              else FeatureBuilder2(p, extra=EXTRA_V3))
    return _FB[(id(p), kind)]


_TS: dict = {}


def train_data(p: Panel, T: int, step: int = 2, kind: str = "v1", offset: int = 1):
    """Training matrix for origin T (cached for the last origin requested)."""
    key = (id(p), T, step, kind, offset)
    if key not in _TS:
        _TS.clear()
        fb = feature_builder(p, kind)
        X, y, w, meta = training_set(fb, train_origins(T, step, offset), max_target=T)
        X = X.astype({c: np.float32 for c in X.columns if X[c].dtype == np.float64})
        _TS[key] = (X, y.astype(np.float64), w.astype(np.float64), meta.scale.values.astype(np.float64),
                    meta["T"].values.astype(np.int64))
    return _TS[key]


def _target(y_scaled: np.ndarray, kind: str) -> np.ndarray:
    y = np.clip(y_scaled, 0, 20)
    if kind == "scaled":
        return y
    if kind == "log1p":
        return np.log1p(y)
    raise ValueError(kind)


def _inverse(f: np.ndarray, kind: str) -> np.ndarray:
    if kind == "scaled":
        return np.clip(f, 0, None)
    if kind == "log1p":
        return np.clip(np.expm1(f), 0, None)
    raise ValueError(kind)


def _weight(w: np.ndarray, sc: np.ndarray, kind: str) -> np.ndarray:
    # training_set returns Model_Weight * sqrt(scale)
    if kind == "sqrt":
        return w
    if kind == "lin":
        return w * np.sqrt(sc)
    raise ValueError(kind)


def fit(p: Panel, T: int, spec: dict, step: int = 2, verbose: bool = True):
    t0 = time.time()
    X, y, w, sc, To = train_data(p, T, step, spec.get("fb", "v1"), spec.get("offset", 1))
    cats = [c for c in CATS if c in X.columns]
    wt = _weight(w, sc, spec["weight"])
    if spec.get("tau"):
        # recency weighting of training origins (half-weight after tau * ln 2 months)
        wt = wt * np.exp(-(T - To) / float(spec["tau"]))
    ds = lgb.Dataset(X, _target(y, spec["target"]), weight=wt, categorical_feature=cats, free_raw_data=False)
    model = lgb.train(spec["params"], ds, num_boost_round=spec["rounds"])
    if verbose:
        print(f"    fit @T={T}: {len(X):,} rows, {X.shape[1]} features, {time.time() - t0:.0f}s", flush=True)
    return model, list(X.columns)


def fit_twopart(p: Panel, T: int, spec: dict, step: int = 2, verbose: bool = True):
    """Occurrence model P(y > 0) (binary) and size model E[y / scale | y > 0] (gamma) on the same examples."""
    t0 = time.time()
    X, y, w, sc, To = train_data(p, T, step, spec.get("fb", "v1"), spec.get("offset", 1))
    cats = [c for c in CATS if c in X.columns]
    wt = _weight(w, sc, spec["weight"])
    yy = np.clip(y, 0, 20)
    pos = yy > 1e-9
    clf = lgb.train(spec["clf_params"], lgb.Dataset(X, pos.astype(float), weight=wt, categorical_feature=cats),
                    num_boost_round=spec["clf_rounds"])
    Xp = X[pos]
    size = lgb.train(spec["params"], lgb.Dataset(Xp, yy[pos], weight=wt[pos], categorical_feature=cats),
                     num_boost_round=spec["rounds"])
    if verbose:
        print(f"    two-part fit @T={T}: {len(X):,} rows ({pos.mean():.3f} positive), {time.time() - t0:.0f}s", flush=True)
    return (clf, size), list(X.columns)


def predict_twopart(p: Panel, models, cols, T: int, H: int, kind: str = "v1", mode: str = "mean") -> dict:
    fb = feature_builder(p, kind)
    X, s, t, sc = fb.build(T, np.arange(p.S), range(1, H + 1))
    X = X[cols].astype({c: np.float32 for c in cols if X[c].dtype == np.float64})
    pr = models[0].predict(X)
    sz = np.clip(models[1].predict(X), 0, None)
    out = {}
    for name, v in {"mean": pr * sz, "hard": np.where(pr >= 0.5, sz, 0.0),
                    "soft": np.where(pr >= 0.5, sz * np.minimum(1.0, pr / 0.75), pr * sz)}.items():
        a = np.zeros((p.S, H))
        a[s, t - T - 1] = v * sc
        out[name] = a
    return out


def predict_with(p: Panel, model, cols, T: int, H: int, target: str, kind: str = "v1") -> np.ndarray:
    fb = feature_builder(p, kind)
    X, s, t, sc = fb.build(T, np.arange(p.S), range(1, H + 1))
    X = X[cols].astype({c: np.float32 for c in cols if X[c].dtype == np.float64})
    pred = _inverse(model.predict(X), target) * sc
    out = np.zeros((p.S, H))
    out[s, t - T - 1] = pred
    return out


def make_predict(spec_name: str, step: int = 2, store: dict | None = None, **overrides):
    """Backtest-compatible predict(p, T, H) for one variant. `overrides` replace spec keys (e.g. rounds=1000)."""
    spec = dict(SPECS[spec_name])
    spec.update(overrides)

    def predict(p: Panel, T: int, H: int) -> np.ndarray:
        if spec.get("twopart"):
            models, cols = fit_twopart(p, T, spec, step)
            outs = predict_twopart(p, models, cols, T, H, spec.get("fb", "v1"))
            if store is not None:
                store[T] = outs
            return outs["mean"]
        model, cols = fit(p, T, spec, step)
        if store is not None:
            store[T] = (model, cols)
        return predict_with(p, model, cols, T, H, spec["target"], spec.get("fb", "v1"))
    return predict
