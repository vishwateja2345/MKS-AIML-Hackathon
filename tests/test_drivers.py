"""Tests for stage 3 (drivers): schema and sanity checks on the output files."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from celeris import config as C

D = C.DRIVERS_DIR
needs = pytest.mark.skipif(not (D / "drivers_summary.json").exists(), reason="run the pipeline first")


@needs
def test_leadlag_schema_and_ranges():
    ll = pd.read_csv(D / "macro_leadlag.csv")
    assert {"Product_Family", "Indicator", "Lag", "Period", "Corr", "N"} <= set(ll.columns)
    assert ll.Lag.between(0, 12).all()
    assert ll.Corr.dropna().between(-1, 1).all()
    assert set(ll.Period) == {"all", "2019-2022", "2023-2026"}


@needs
def test_one_best_lag_per_family_indicator():
    b = pd.read_csv(D / "macro_best_lag.csv")
    assert not b.duplicated(["Product_Family", "Indicator"]).any()
    assert b.Best_Lag.between(0, 12).all()


@needs
def test_hydraulic_follows_pmi():
    s = pd.read_csv(D / "macro_sensitivity.csv")
    r = s[(s.Product_Family == "Hydraulic Systems") & (s.Indicator == "ISM_Manufacturing_PMI")].iloc[0]
    assert r.Elasticity > 0 and r.Partial_R2 > 0.5 and 1 <= r.Lag <= 5


@needs
def test_seasonal_index_averages_one():
    s = pd.read_csv(D / "seasonality.csv")
    m = s.groupby(["Region", "Product_Family"]).Seasonal_Index.mean()
    assert np.allclose(m.values, 1.0, atol=1e-6)
    eu_aug = s[(s.Region == "Europe") & (s.Product_Family == "All") & (s.Month == 8)].Seasonal_Index.iloc[0]
    assert eu_aug < 0.6


@needs
def test_ev_shift_and_events():
    ev = pd.read_csv(D / "ev_shift.csv")
    assert set(ev.Powertrain_Application) == {"EV", "ICE", "Universal"}
    sh = ev.groupby("Date").Share.sum()
    assert np.allclose(sh.values, 1.0, atol=1e-6)
    e = pd.read_csv(D / "event_effects.csv")
    assert e.Event_ID.is_unique and len(e) == 68
    chip = e[e.Event_ID == "EV-019"].iloc[0]
    assert chip.Ratio_To_Level_Shipped < chip.Ratio_To_Level          # supply constraint, not a demand drop
    summ = json.loads((D / "drivers_summary.json").read_text())
    assert summ["ev_shift"]["corr_ev_share_vs_ev_adoption_index"] > 0.8
