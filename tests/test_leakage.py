"""Leakage tests: features built at origin T must not change when actuals after T change.

The test perturbs every target value after T and rebuilds the features; any feature that moves is reading the
future. It covers the base, pooled and level feature builders, the post-model corrections of recipe v2 and the nested
correction of recipe v3 (signals and fitted coefficients).
"""
from __future__ import annotations

import numpy as np
import pytest

from celeris import config as C

needs = pytest.mark.skipif(not (C.CLEAN_DIR / "demand_history.parquet").exists(), reason="run the pipeline first")


@pytest.fixture(scope="module")
def panels():
    import copy
    from celeris.panel import Panel
    p = Panel()
    q = copy.deepcopy(p)
    T = p.mpos["2024-03"]
    rng = np.random.default_rng(0)
    for name in ("Y", "Yu", "Ys"):
        a = getattr(q, name)
        fut = a[:, T + 1:]
        a[:, T + 1:] = np.where(np.isnan(fut), fut, fut * rng.uniform(0.2, 5.0, fut.shape)).astype(a.dtype)
    return p, q, T


@needs
@pytest.mark.parametrize("kind", ["base", "pooled", "level"])
def test_features_do_not_read_the_future(panels, kind):
    from celeris.models.features import FeatureBuilder
    from celeris.models.features_level import LevelFeatureBuilder
    from celeris.models.features_pooled import PooledFeatureBuilder
    p, q, T = panels
    cls = {"base": FeatureBuilder, "pooled": PooledFeatureBuilder, "level": LevelFeatureBuilder}[kind]
    series = np.arange(p.S)
    Xa, *_ = cls(p).build(T, series, range(1, 20))
    Xb, *_ = cls(q).build(T, series, range(1, 20))
    diff = [c for c in Xa.columns if not np.allclose(Xa[c].values.astype(float), Xb[c].values.astype(float),
                                                     equal_nan=True)]
    assert not diff, f"features reading actuals after T: {diff}"


@needs
def test_corrections_do_not_read_the_future(panels):
    from celeris.models import postprocess
    p, q, T = panels
    F = np.ones((p.S, 19)) * 10.0
    assert np.allclose(postprocess.apply(p, T, F), postprocess.apply(q, T, F))


@needs
def test_training_targets_stop_at_origin(panels):
    from celeris.models.features import FeatureBuilder, training_set
    p, _, T = panels
    X, y, w, meta = training_set(FeatureBuilder(p), [T - 20, T - 10, T - 1], max_target=T)
    assert meta.t.max() <= T


@needs
def test_switches_after_origin_are_unknown(panels):
    p, _, T = panels
    sw = p.switch_at(T)
    assert ((sw == -1) | (sw <= T)).all()
    assert (p.switch_idx > T).any()           # there are later switches, and they are hidden at T


@needs
def test_nested_correction_does_not_read_the_future(panels):
    from celeris.models import correction
    p, q, T = panels
    rng = np.random.default_rng(1)
    F = rng.uniform(0, 50, (p.S, 19))
    Za, Zb = correction.signals(p, T, F), correction.signals(q, T, F)
    assert all(np.allclose(Za[k], Zb[k]) for k in Za), [k for k in Za if not np.allclose(Za[k], Zb[k])]


@needs
def test_correction_coefficients_use_earlier_origins_only(panels):
    """Coefficients for origin T come from calibration rows with origin < T and target month <= T: rows after T,
    however wrong, do not change them."""
    import pandas as pd
    from celeris.backtest import eval_frame
    from celeris.models import correction
    p, _, T = panels
    rows = []
    for To in (T - 12, T - 6, T, T + 6):
        fr = eval_frame(p, To)
        rows.append(correction.calibration_rows(p, To, fr, np.full(len(fr), 10.0)))
    cal = pd.concat(rows, ignore_index=True)
    b1 = correction.fit(p, cal, T)
    bad = cal.copy()
    late = (bad["T"] >= T) | (bad.t > T)
    bad.loc[late, "actual"] = bad.loc[late, "actual"] * 7.0 + 100.0
    b2 = correction.fit(p, bad, T)
    assert np.allclose(list(b1.values()), list(b2.values()))
