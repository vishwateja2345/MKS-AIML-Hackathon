"""Tests for the stacked recipe (celeris/models/stack.py) and the vendored external forecasters (external/, models/external.py).

The weights of the stack must come from earlier origins only; the external solutions must not read demand after their origin.

Run:  python -m pytest tests -q
"""
from __future__ import annotations

import copy
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from celeris import config as C
from celeris.models import external, stack

needs_caches = pytest.mark.skipif(not external.available(), reason="run the pipeline first")
needs_raw = pytest.mark.skipif(not (C.RAW_DIR / "train.csv").exists(), reason="raw data missing")


def _table(n_origins: int = 6, per: int = 6000, seed: int = 0, comp_noise=(0.30, 0.45, 0.45, 0.45)) -> pd.DataFrame:
    """Synthetic stack table: the first component carries the signal, the others are noisier copies."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_origins):
        T = 30 + 6 * k
        truth = rng.uniform(5, 80, per)
        d = pd.DataFrame({"Origin": f"o{k}", "s": np.arange(per), "t": T + rng.integers(1, 20, per), "h": 1, "T": T,
                          "fam": rng.choice(["A", "B", "C"], per), "actual": truth * rng.lognormal(0, 0.25, per)})
        for name, sd in zip(stack.NAMES, comp_noise):
            d[name] = truth * rng.lognormal(0, sd, per)
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def test_stack_weights_are_a_convex_combination():
    w = stack.fit_weights(_table(), 30 + 6 * 5)
    assert len(w) == len(stack.NAMES)
    assert (w >= 0).all() and abs(w.sum() - 1) < 1e-9


def test_stack_weights_favour_the_most_accurate_component():
    w = stack.fit_weights(_table(), 30 + 6 * 5)
    assert w[0] == w.max()                     # component 0 has the smallest noise


def test_stack_weights_use_earlier_origins_only():
    """Rows of the forecast origin and later, and rows with target months after it, do not move the weights."""
    d = _table()
    T = 30 + 6 * 4
    w1 = stack.fit_weights(d, T)
    bad = d.copy()
    late = (bad["T"] >= T) | (bad.t > T)
    bad.loc[late, "actual"] = bad.loc[late, "actual"] * 9.0 + 50.0
    assert np.allclose(w1, stack.fit_weights(bad, T))


def test_stack_weights_fall_back_to_equal_weights_without_history():
    d = _table(n_origins=1, per=500)
    assert np.allclose(stack.fit_weights(d, 1000), 1.0 / len(stack.NAMES))


def test_blend_replaces_missing_components_with_ours():
    ours = np.array([10.0, 20.0, 30.0])
    parts = {"ours": ours, "fable_structural": np.array([np.nan, 40.0, 30.0]),
             "astra_dynamic_factors": np.array([10.0, np.nan, 30.0]), "astra_cadence": np.array([10.0, 20.0, np.nan])}
    w = np.array([0.4, 0.2, 0.2, 0.2])
    out = stack.blend(w, parts)
    assert np.allclose(out, [10.0, 0.4 * 20 + 0.2 * 40 + 0.2 * 20 + 0.2 * 20, 30.0])


@needs_caches
def test_external_forecasts_cover_every_calibration_origin_and_the_test_rows():
    from celeris.models import recipe
    from celeris.panel import get_panel
    p = get_panel()
    d = external.component_frame(p)
    assert set(recipe.CALIB_ORIGINS) | {C.FINAL_ORIGIN} <= set(d.Origin)
    cols = list(external.COMPONENTS)
    assert d[cols].notna().any().all()
    assert (d[cols].fillna(0) >= 0).all().all()
    final = d[d.Origin == C.FINAL_ORIGIN]
    te = pd.read_csv(C.RAW_DIR / "test.csv", dtype={"Date": str})
    s = np.array([p.kpos[k] for k in zip(te.SKU_ID, te.Region)])
    t = te.Date.map(p.mpos).to_numpy()
    have = pd.MultiIndex.from_arrays([final.s.values, final.t.values])
    want = pd.MultiIndex.from_arrays([s, t])
    assert want.isin(have).mean() > 0.99


@needs_raw
def test_fable_structure_does_not_read_demand_from_the_origin_on():
    """Perturb every shipped / demand / stockout value from the first forecast month on: the forecast must not move."""
    sys.path.insert(0, str(external.EXT_DIR / "fable"))
    try:
        from fable_celeris import config as FC
        from fable_celeris import panel as PN
        from fable_celeris import pipeline as PL
        from fable_celeris import structure as ST
    finally:
        sys.path.remove(str(external.EXT_DIR / "fable"))
    cl = PL.stage_clean(C.RAW_DIR, log=lambda *a, **k: None)
    pn = PN.build_panel(cl["train"], cl["test"], cl["master"], cl["stock"], cl["macro"], cl["events"])
    T0 = FC.ym_to_t("2024-03") + 1
    base = ST.forecast(pn, ST.fit_structure(pn, T0), FC.H_FC)
    q = copy.deepcopy(pn)
    rng = np.random.default_rng(3)
    for name in ("U", "D"):
        a = getattr(q, name)
        a[:, T0:] = a[:, T0:] * rng.uniform(0.2, 5.0, a[:, T0:].shape)
    late = q.stockouts.t >= T0
    for c in ("requested", "shipped", "lost", "backordered"):
        q.stockouts.loc[late, c] = q.stockouts.loc[late, c] * rng.uniform(0.2, 5.0, int(late.sum()))
    moved = ST.forecast(q, ST.fit_structure(q, T0), FC.H_FC)
    assert np.array_equal(base, moved, equal_nan=True)


@needs_raw
@needs_caches
def test_astra_forecast_does_not_read_demand_after_the_origin(tmp_path):
    """Randomise every raw demand value delivered or loaded after the origin (and the later stockout ledger): the Astra
    forecasts at that origin must be identical to the cached ones."""
    origin = "2024-03"
    run = external.EXT_DIR / "astra" / "run_origins.py"
    raw = tmp_path / "raw"
    subprocess.run([sys.executable, "-P", str(external.EXT_DIR / "astra" / "lookahead_perturb.py"), "--src", str(C.RAW_DIR),
                    "--dst", str(raw), "--origin", origin], check=True, capture_output=True)
    out = tmp_path / "astra.parquet"
    work = tmp_path / "work"
    subprocess.run([sys.executable, "-P", str(run), "--raw", str(raw), "--work", str(work), "--out", str(out),
                    "--names", *external.SOLUTION_COLUMNS["astra"], "--origins", origin], check=True, capture_output=True)
    new = pd.read_parquet(out)
    old = pd.read_parquet(external._cache_path("astra"))
    old = old[old.Origin == origin]
    key = ["Origin", "Date", "SKU_ID", "Region"]
    m = new.merge(old, on=key, suffixes=("_new", "_old"))
    assert len(m) == len(new) == len(old)
    for c in external.SOLUTION_COLUMNS["astra"]:
        assert np.array_equal(m[c + "_new"].values, m[c + "_old"].values), c
