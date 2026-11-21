"""Leakage tests for the r2f research modules (same method as tests/test_leakage.py): features built at origin T must
not change when every actual after T is perturbed. Run:  python -m pytest research/round2/r2f_test_leakage.py -q"""
from __future__ import annotations

import copy

import numpy as np
import pytest

from celeris import config as C

needs = pytest.mark.skipif(not (C.CLEAN_DIR / "demand_history.parquet").exists(), reason="run the pipeline first")


@pytest.fixture(scope="module")
def panels():
    from celeris.panel import Panel
    p = Panel()
    out = {}
    rng = np.random.default_rng(0)
    for T in (p.mpos["2024-03"], 26):
        q = copy.deepcopy(p)
        for name in ("Y", "Yu", "Ys"):
            a = getattr(q, name)
            fut = a[:, T + 1:]
            a[:, T + 1:] = np.where(np.isnan(fut), fut, fut * rng.uniform(0.2, 5.0, fut.shape)).astype(a.dtype)
        out[T] = q
    return p, out


def _diff(Xa, Xb):
    return [c for c in Xa.columns if not np.allclose(Xa[c].values.astype(float), Xb[c].values.astype(float),
                                                     equal_nan=True)]


@needs
def test_r2f_features_do_not_read_the_future(panels):
    from research.round2.r2f_features import R2FFeatureBuilder
    p, qs = panels
    for T, q in qs.items():
        Xa, *_ = R2FFeatureBuilder(p).build(T, np.arange(p.S), range(1, 20))
        Xb, *_ = R2FFeatureBuilder(q).build(T, np.arange(p.S), range(1, 20))
        assert not _diff(Xa, Xb), f"T={T}: features reading actuals after T: {_diff(Xa, Xb)}"


@needs
def test_r2f_recipe_training_targets_stop_at_origin(panels):
    from celeris.models.features import training_set
    from research.round2 import r2f_recipe as R2
    p, _ = panels
    T = p.mpos["2024-03"]
    for start in (1, 2):
        e = R2.R2FEnsemble(p, start=start)
        X, y, w, meta = training_set(e.fb, R2.train_origins(T, 2, start)[-6:], max_target=T)
        assert meta.t.max() <= T and meta["T"].max() < T


@needs
def test_r2f_post_does_not_read_the_future(panels):
    from research.round2 import r2f_post_nested as PN
    p, qs = panels
    for T, q in qs.items():
        F = np.ones((p.S, 19)) * 10.0
        for level in ("sa36", "L36d"):
            a = PN.post_apply(p, T, F, 0.75, 0.5, level, 0.3)
            from research.round2 import r2f_anchor as AN, r2f_post as P
            AN._LV.clear(); AN._FB.clear(); P._PRE.clear()
            b = PN.post_apply(q, T, F, 0.75, 0.5, level, 0.3)
            AN._LV.clear(); AN._FB.clear(); P._PRE.clear()
            assert np.allclose(a, b), (T, level)
