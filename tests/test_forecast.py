"""Tests for stage 4 outputs: the submission and the forecast business rules.

Run:  python -m pytest tests -q
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from celeris import config as C

SUB = C.SUBMISSION_PATH
DET = C.FORECAST_DIR / "forecast_detail.parquet"
needs_fc = pytest.mark.skipif(not (SUB.exists() and DET.exists()), reason="run the pipeline first")


@pytest.fixture(scope="module")
def sub():
    return pd.read_csv(SUB, dtype={"Date": str})


@pytest.fixture(scope="module")
def test_rows():
    return pd.read_csv(C.RAW_DIR / "test.csv", dtype={"Date": str})


@pytest.fixture(scope="module")
def det():
    return pd.read_parquet(DET)


@needs_fc
def test_submission_format(sub, test_rows):
    assert list(sub.columns) == ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]
    assert len(sub) == len(test_rows) == 58219
    assert (sub[["Date", "SKU_ID", "Region"]].values == test_rows[["Date", "SKU_ID", "Region"]].values).all()
    assert sub.Units_Sold_Forecast.notna().all()
    assert (sub.Units_Sold_Forecast >= 0).all()
    assert pd.api.types.is_integer_dtype(sub.Units_Sold_Forecast)


@needs_fc
def test_quantiles_ordered(det):
    assert (det.P10 <= det.P50).all() and (det.P50 <= det.P90).all()
    assert (det.P10 >= 0).all()


@needs_fc
def test_no_sales_after_eol_or_before_launch(det):
    sm = pd.read_csv(C.CLEAN_DIR / "sku_master_clean.csv").set_index("SKU_ID")
    eol = det.SKU_ID.map(sm.Effective_EOL)
    after = eol.notna() & (det.Date > eol.astype(str))
    assert after.any()                     # test.csv contains post-EOL rows for EOL-announced SKUs
    assert (det.loc[after, "P50"] == 0).all() and (det.loc[after, "P90"] == 0).all()
    launch = det.SKU_ID.map(sm.Effective_Launch)
    before = launch.notna() & (det.Date < launch.astype(str))
    assert (det.loc[before, "P50"] == 0).all()


@needs_fc
def test_planned_launches_have_demand(det):
    for sku in ["PTC-029", "PMP-020", "THM-012"]:
        assert det[det.SKU_ID.eq(sku)].P50.sum() > 0, sku


@needs_fc
def test_hierarchy_adds_up(sub):
    agg = pd.read_csv(C.FORECAST_DIR / "forecast_aggregates.csv")
    total = agg[agg.Level.eq("Total")].P50.sum()
    assert total == sub.Units_Sold_Forecast.sum()
    for lvl in ["Product_Family", "Region", "Sales_Channel", "Family_Region", "Customer_Name"]:
        assert agg[agg.Level.eq(lvl)].P50.sum() == total, lvl
    by_month = agg[agg.Level.eq("Total")].set_index("Date").P50
    fam_month = agg[agg.Level.eq("Product_Family")].groupby("Date").P50.sum()
    assert (by_month.sort_index() == fam_month.sort_index()).all()


@needs_fc
def test_revenue_consistent(det):
    assert np.allclose(det.Revenue_P50_USD, det.P50 * det.Unit_Price_USD, atol=0.011)
    # one price per SKU and year, rising on 1 January
    assert det.groupby(["SKU_ID", "Year"]).Unit_Price_USD.nunique().max() == 1


@needs_fc
def test_forecast_plausible_vs_history(sub):
    s = json.loads((C.FORECAST_DIR / "forecast_summary.json").read_text())
    assert -0.25 < s["forecast_vs_last_19m"] < 0.25


@needs_fc
def test_backtest_metrics_present():
    m = pd.read_csv(C.BACKTEST_DIR / "backtest_metrics.csv")
    ov = m[m.Level.eq("Overall")].set_index("Method")
    assert {"naive_seasonal", "ma12", "final"} <= set(ov.index)
    assert ov.loc["final", "WAPE"] < ov.loc["naive_seasonal", "WAPE"]
    assert ov.loc["final", "WAPE"] < ov.loc["ma12", "WAPE"]
    assert set(m.Level) >= {"Product_Family", "Region", "Horizon", "Origin"}


def test_integer_rule_and_event_factor():
    """Last-mile steps (celeris/models/lastmile.py): integer rounding with a zero threshold, and the shutdown factor
    fitted on backtest rows of the analogue held by the customer at the time."""
    import numpy as np
    import pandas as pd
    from celeris.models import lastmile
    assert list(lastmile.integerise([0.4, 0.5, 1.5, 2.9, 3.0, 3.49, 3.5], 3.0)) == [0, 0, 0, 0, 3, 3, 4]
    assert list(lastmile.integerise([0.4, 0.5, 1.5, 2.5], 0.0)) == [0, 1, 2, 3]
    # z minimises the absolute error on the given rows
    a, f = np.array([0, 0, 0, 5, 7]), np.array([1.2, 2.4, 0.8, 5.2, 6.9])
    assert lastmile.fit_zero_threshold(a, f) >= 2.5
    out = lastmile.submission_p50([1.2, 1.2, 9.6, 4.0], [True, False, True, True], [False, False, False, True], 3.0)
    assert list(out) == [0, 1, 10, 0]
    hist = pd.DataFrame({"Date": ["2023-10", "2023-11"], "SKU_ID": ["A", "A"], "Region": ["Europe", "Europe"],
                         "Customer_Name": ["Nexon Motor Group"] * 2})
    bt = pd.DataFrame({"Date": ["2023-10", "2023-11", "2023-12"], "SKU_ID": ["A"] * 3, "Region": ["Europe"] * 3,
                       "actual": [20.0, 20.0, 100.0], "final": [100.0, 100.0, 100.0]})
    assert abs(lastmile.shutdown_factor(bt, hist) - 0.2) < 1e-9
    assert lastmile.shutdown_factor(bt.iloc[2:], hist) is None


@needs_fc
def test_submission_uses_integer_rule():
    s = json.loads((C.FORECAST_DIR / "forecast_summary.json").read_text())
    r = s["integer_rule"]
    assert r["backtest_wape_integer_nested"] <= r["backtest_wape_rounded"] + 1e-6
    det = pd.read_parquet(DET)
    plain = det.Method.astype(str).str.startswith("Global LightGBM") & ~det.Method.astype(str).str.contains("x event")
    assert not ((det.P50 > 0) & (det.P50 < r["zero_threshold"]) & plain).any()
    assert s["future_event"]["factor_source"] == "backtest" and 0.05 <= s["future_event"]["factor"] <= 0.4
