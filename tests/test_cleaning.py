"""Tests for stage 1 (cleaning) and stage 2 (anomalies / unconstrained demand).

Unit tests cover the normalisers. Output tests check the business rules on the files the pipeline wrote;
they are skipped when the pipeline has not been run yet.

Run:  python -m pytest tests -q
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from celeris import config as C
from celeris.cleaning import CustomerNormalizer, norm_channel, norm_period, norm_region, norm_sku, to_num


# ------------------------------------------------------------------ normalisers
@pytest.mark.parametrize("raw", ["2023-01", "2023/01", "2023-01-15", "01/2023", "01-2023", "Jan 2023", "Jan-2023",
                                 " 2023-1 ", "January 2023"])
def test_norm_period_variants(raw):
    assert norm_period(raw) == "2023-01"


@pytest.mark.parametrize("raw", ["13/2023", "garbage", "", None, "2023-13"])
def test_norm_period_rejects(raw):
    assert norm_period(raw) is None


@pytest.mark.parametrize("raw", ["HYD-012", "HYD012", "hyd_12", " HYD-12", "HYD 012", "hyd-012 "])
def test_norm_sku(raw):
    assert norm_sku(raw) == "HYD-012"


def test_norm_sku_rejects():
    assert norm_sku("XX-1") is None and norm_sku("HYDR-001") is None


@pytest.mark.parametrize("raw,exp", [("APAC", "Asia Pacific"), ("asia-pacific", "Asia Pacific"),
                                     ("N. America", "North America"), ("NA", "North America"),
                                     ("LATAM", "Latin America"), ("Latin-America", "Latin America"),
                                     ("EU", "Europe"), ("ME&A", "Middle East & Africa"),
                                     ("Middle East and Africa", "Middle East & Africa"), ("INDIA", "India")])
def test_norm_region(raw, exp):
    assert norm_region(raw) == exp


@pytest.mark.parametrize("raw,exp", [("T1 Distributor", "Tier-1 Distributor"), ("tier 1 distributor", "Tier-1 Distributor"),
                                     ("OEM Direct", "Direct OEM"), ("DIRECT OEM", "Direct OEM"),
                                     ("After-market", "Aftermarket"), ("AfterMarket", "Aftermarket"),
                                     ("EXPORT", "Export")])
def test_norm_channel(raw, exp):
    assert norm_channel(raw) == exp


@pytest.mark.parametrize("raw", ["VANTARA AUTO", "Vantara  Auto", "Vantara Auto Inc.", "Vntara Auto", "VantaraAuto",
                                 "Vantara uto"])
def test_customer_normalizer(raw):
    assert CustomerNormalizer()(raw) == "Vantara Auto"


def test_customer_normalizer_distinguishes_customers():
    cn = CustomerNormalizer()
    assert cn("Helis Auto Parts") == "Helios Auto Parts"
    assert cn("Atlas Mideast Compnents") == "Atlas Mideast Components"
    assert cn("Totally Different Name") is None


def test_to_num():
    s = to_num(pd.Series(["4,400", "-", "", "12", "-35", "1,060"]))
    assert s.iloc[0] == 4400 and np.isnan(s.iloc[1]) and np.isnan(s.iloc[2]) and s.iloc[4] == -35 and s.iloc[5] == 1060


# ------------------------------------------------------------------ cleaning outputs
HIST = C.CLEAN_DIR / "history_clean.parquet"
needs_clean = pytest.mark.skipif(not HIST.exists(), reason="run the pipeline first")


@pytest.fixture(scope="module")
def hist():
    return pd.read_parquet(HIST)


@needs_clean
def test_one_row_per_date_sku_region(hist):
    assert not hist.duplicated(["Date", "SKU_ID", "Region"]).any()


@needs_clean
def test_labels_canonical(hist):
    assert set(hist.Region) == set(C.REGIONS)
    assert set(hist.Sales_Channel) <= set(C.CHANNELS)
    assert set(hist.Customer_Name) <= set(C.CUSTOMERS)
    assert hist.Date.str.fullmatch(r"\d{4}-\d{2}").all()
    assert hist.Date.min() >= C.HIST_START and hist.Date.max() <= C.HIST_END
    assert hist.SKU_ID.str.fullmatch(r"[A-Z]{3}-\d{3}").all()


@needs_clean
def test_family_and_bu_consistent(hist):
    assert (hist.Product_Family == hist.SKU_ID.str[:3].map(C.FAMILY_CODES)).all()
    assert (hist.Business_Unit == hist.Product_Family.map(C.FAMILY_BU)).all()


@needs_clean
def test_units_valid(hist):
    u = hist.Units_Sold.dropna()
    assert (u >= 0).all() and (u % 1 == 0).all()


@needs_clean
def test_revenue_reconciles(hist):
    ok = hist.Units_Sold.notna()
    diff = (hist.Revenue_USD[ok] - hist.Units_Sold[ok] * hist.Unit_Price_USD[ok]).abs()
    assert (diff < 0.011).all()


@needs_clean
def test_one_list_price_per_sku_year_same_in_every_region(hist):
    assert hist.groupby(["SKU_ID", "Year"]).List_Price_USD.nunique().max() == 1


@needs_clean
def test_surcharge_only_in_window(hist):
    r = (hist.Unit_Price_USD / hist.List_Price_USD).round(3)
    inside = hist.Date.between(C.SURCHARGE_START, C.SURCHARGE_END)
    assert (r[inside] == 1.06).all() and (r[~inside] == 1.0).all()


@needs_clean
def test_missing_rows_are_not_zero(hist):
    miss = hist.Row_Status.eq("missing_row")
    assert miss.any()
    assert hist.loc[miss, "Units_Sold"].isna().all()


@needs_clean
def test_lifecycle_rule5(hist):
    sm = pd.read_csv(C.CLEAN_DIR / "sku_master_clean.csv").set_index("SKU_ID")
    eol = hist.SKU_ID.map(sm.Effective_EOL)
    after = eol.notna() & (hist.Date > eol.astype(str))
    assert (hist.loc[after, "Units_Sold"].fillna(0) == 0).all()
    launch = hist.SKU_ID.map(sm.Effective_Launch)
    before = launch.notna() & (hist.Date < launch.astype(str))
    assert (hist.loc[before, "Units_Sold"].fillna(0) == 0).all()


@needs_clean
def test_mea_starts_2022(hist):
    assert hist[hist.Region.eq("Middle East & Africa")].Date.min() >= "2022-01"


@needs_clean
def test_stockout_shipped_matches_history():
    so = pd.read_csv(C.CLEAN_DIR / "stockouts_clean.csv")
    m = so.Units_Sold.notna()
    assert (so.Units_Sold[m] == so.Shipped_Units[m]).all()
    assert (so.Lost_Units == so.Requested_Units + so.Carried_In_Units - so.Shipped_Units - so.Backordered_Units).all()


@needs_clean
def test_macro_clean():
    m = pd.read_csv(C.CLEAN_DIR / "macro_clean.csv")
    assert m.Date.is_unique and len(m) == 113
    assert m.drop(columns=["Date"]).notna().all().all()
    assert m.ISM_Manufacturing_PMI.between(35, 70).all()
    assert m.loc[m.Date.lt("2020-01"), "Auto_Production_YoY_Pct"].abs().max() > 1   # fraction fixed


@needs_clean
def test_dq_report_machine_readable():
    rep = json.loads((C.DQ_DIR / "dq_report.json").read_text())
    assert {"files", "issues", "checks", "quality_before_after"} <= set(rep)
    assert all(v is True for k, v in rep["checks"].items() if isinstance(v, bool))
    iss = pd.read_parquet(C.DQ_DIR / "dq_issues.parquet")
    assert {"File", "Issue_Type", "Category", "Action"} <= set(iss.columns)
    assert len(iss) > 10000


# ------------------------------------------------------------------ demand outputs
DEM = C.CLEAN_DIR / "demand_history.parquet"
needs_demand = pytest.mark.skipif(not DEM.exists(), reason="run the pipeline first")


@needs_demand
def test_unconstrained_at_least_shipped_in_stockouts():
    d = pd.read_parquet(DEM)
    s = pd.read_csv(C.CLEAN_DIR / "stockouts_clean.csv")
    d = d.merge(s[["Date", "SKU_ID", "Region", "Carried_In_Units"]], on=["Date", "SKU_ID", "Region"], how="left")
    # shipped units in a stockout month may include last month's backorder (Carried_In), so demand for the
    # month itself is at least shipped minus carried-in
    so = d.Stockout_Flag.isin(["recorded", "inferred"])
    carried = d.Carried_In_Units.fillna(0)
    assert (d.Demand_Unconstrained[so] >= d.Units_Sold[so] - carried[so] - 1e-9).all()
    assert (d.Demand_Unconstrained.dropna() >= 0).all()
    assert (d.Demand_Model.dropna() >= 0).all()


@needs_demand
def test_recorded_stockouts_use_requested_units():
    d = pd.read_parquet(DEM)
    so = pd.read_csv(C.CLEAN_DIR / "stockouts_clean.csv")
    m = d.merge(so[["Date", "SKU_ID", "Region", "Requested_Units"]], on=["Date", "SKU_ID", "Region"])
    assert (m.Demand_Unconstrained == m.Requested_Units).all()


@needs_demand
def test_register_and_profile():
    r = pd.read_csv(C.ANOMALY_DIR / "anomaly_register.csv")
    assert r.Anomaly_ID.is_unique
    assert {"Data error", "Supply constraint", "Real demand", "Structural change"} <= set(r.Category)
    assert r.Is_Error.dtype == bool
    p = pd.read_csv(C.ANOMALY_DIR / "series_profile.csv")
    assert not p.duplicated(["SKU_ID", "Region"]).any()
    assert set(p.Intermittency_Class) <= {"Smooth", "Intermittent", "Erratic", "Lumpy", "Insufficient"}
