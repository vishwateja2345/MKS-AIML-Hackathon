"""Loaders for pipeline outputs. Every stage and the dashboard read data through these functions,
so file locations and dtypes live in one place."""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C

KEY = ["Date", "SKU_ID", "Region"]


def _read(path):
    if str(path).endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


@lru_cache(maxsize=None)
def load_history() -> pd.DataFrame:
    """Clean history: one row per Date-SKU-Region over each series' active span (stage 1)."""
    return pd.read_parquet(C.CLEAN_DIR / "history_clean.parquet")


@lru_cache(maxsize=None)
def load_master() -> pd.DataFrame:
    return pd.read_csv(C.CLEAN_DIR / "sku_master_clean.csv")


@lru_cache(maxsize=None)
def load_macro() -> pd.DataFrame:
    return pd.read_csv(C.CLEAN_DIR / "macro_clean.csv")


@lru_cache(maxsize=None)
def load_events() -> pd.DataFrame:
    return pd.read_csv(C.CLEAN_DIR / "events_clean.csv", keep_default_na=False)


@lru_cache(maxsize=None)
def load_event_months() -> pd.DataFrame:
    return pd.read_csv(C.CLEAN_DIR / "event_months.csv")


@lru_cache(maxsize=None)
def load_stockouts() -> pd.DataFrame:
    return pd.read_csv(C.CLEAN_DIR / "stockouts_clean.csv")


@lru_cache(maxsize=None)
def load_test() -> pd.DataFrame:
    return pd.read_csv(C.RAW_DIR / "test.csv", dtype={"Date": str})


def demand_path():
    return C.CLEAN_DIR / "demand_history.parquet"


@lru_cache(maxsize=None)
def load_demand() -> pd.DataFrame:
    """History with unconstrained demand and the model target (stage 2).

    Columns guaranteed (see docs/OUTPUT_CONTRACT.md):
      Date, Year, Month, Product_Family, Business_Unit, SKU_ID, SKU_Description, Customer_Name, Sales_Channel,
      Region, Units_Sold, Unit_Price_USD, Revenue_USD, Row_Status, Demand_Unconstrained, Demand_Model, Model_Weight,
      Stockout_Flag, Lost_Units

    If stage 2 has not run yet, a provisional version is built from stage 1: requested units replace shipped
    units in months listed in the stockout file, and the model target equals that demand.
    """
    p = demand_path()
    if p.exists():
        return pd.read_parquet(p)
    h = load_history().copy()
    so = load_stockouts()[KEY + ["Requested_Units", "Lost_Units"]]
    h = h.merge(so, on=KEY, how="left")
    h["Demand_Unconstrained"] = np.where(h.Requested_Units.notna(), h.Requested_Units, h.Units_Sold)
    h["Demand_Model"] = h.Demand_Unconstrained
    h["Model_Weight"] = 1.0
    h["Stockout_Flag"] = np.where(h.Requested_Units.notna(), "recorded", "")
    h["Lost_Units"] = h.Lost_Units.fillna(0.0)
    return h.drop(columns=["Requested_Units"])


@lru_cache(maxsize=None)
def load_series_profile() -> pd.DataFrame | None:
    p = C.ANOMALY_DIR / "series_profile.csv"
    return pd.read_csv(p) if p.exists() else None


def load_json(path) -> dict:
    return json.loads(open(path, encoding="utf-8").read())


def clear_caches() -> None:
    for f in (load_history, load_master, load_macro, load_events, load_event_months, load_stockouts, load_test,
              load_demand, load_series_profile):
        f.cache_clear()
