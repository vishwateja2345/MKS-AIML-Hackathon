"""Dense series x month panel shared by every forecasting model, the backtest and the final forecast.

All arrays are indexed [series, month] with months 2019-01 .. 2028-05 (113 months). Index 93 is
2026-10 (last history month). Series are every SKU-region in history or in test.csv.

Leakage rule for models: at origin T a model may use
  - target / actual arrays only in columns <= T  (use Panel.history(T) to get a masked copy),
  - static attributes, lifecycle dates (Launch/EOL, Replaces_SKU), the events calendar and the
    macro indicators for ANY month (the macro file includes the forecast window; the calendar is known),
  - nothing derived from actuals after T.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C
from .data import load_demand, load_event_months, load_macro, load_master, load_series_profile, load_test
from .utils import month_range, ym_to_idx

MACRO_COLS = ["ISM_Manufacturing_PMI", "Auto_Production_YoY_Pct", "Vehicle_Inventory_Days",
              "Raw_Material_Cost_Index", "New_Vehicle_Orders_Index", "Industrial_Util_Rate_Pct",
              "Fuel_Price_Index", "EV_Adoption_Index"]
CATS = ["Product_Family", "Region", "Sales_Channel", "Customer_Name", "Powertrain_Application", "Size_Class"]
EVENT_CHANNELS = ["holiday", "disruption", "supply", "customer", "logistics", "system", "market_entry",
                  "marketing", "price_change", "announcement"]
_EVTYPE = {"Holiday": "holiday", "Disruption": "disruption", "Supply Constraint": "supply",
           "Customer Event": "customer", "Logistics": "logistics", "System": "system",
           "Market Entry": "market_entry", "Marketing": "marketing", "Price Change": "price_change",
           "Announcement": "announcement", "Corporate": None}


class Panel:
    def __init__(self):
        d = load_demand()
        te = load_test()
        sm = load_master()
        prof = load_series_profile()
        self.months = month_range(C.HIST_START, C.FC_END)
        self.M = len(self.months)
        self.mpos = {m: i for i, m in enumerate(self.months)}
        self.T_end = self.mpos[C.HIST_END]
        self.month_num = np.array([int(m[5:]) for m in self.months])
        self.year_num = np.array([int(m[:4]) for m in self.months])

        keys = pd.concat([d[["SKU_ID", "Region"]], te[["SKU_ID", "Region"]]]).drop_duplicates()
        keys = keys.sort_values(["SKU_ID", "Region"]).reset_index(drop=True)
        self.keys = keys
        self.S = len(keys)
        self.kpos = {(s, r): i for i, (s, r) in enumerate(zip(keys.SKU_ID, keys.Region))}
        si = np.array([self.kpos[k] for k in zip(d.SKU_ID, d.Region)])
        mi = d.Date.map(self.mpos).values

        def mat(col, dtype=np.float32):
            a = np.full((self.S, self.M), np.nan, dtype=dtype)
            a[si, mi] = d[col].values
            return a

        self.Y = mat("Demand_Model")               # training target (spikes capped, stockouts unconstrained)
        self.Yu = mat("Demand_Unconstrained")      # evaluation actual: what customers asked for
        self.Ys = mat("Units_Sold")                # shipped units as recorded (after cleaning)
        self.W = np.nan_to_num(mat("Model_Weight"), nan=0.0)
        self.active = np.zeros((self.S, self.M), dtype=bool)
        self.active[si, mi] = True                 # inside the series' active history span
        tsi = np.array([self.kpos[k] for k in zip(te.SKU_ID, te.Region)])
        tmi = te.Date.map(self.mpos).values
        self.in_test = np.zeros((self.S, self.M), dtype=bool)
        self.in_test[tsi, tmi] = True
        self.test_rows = te.assign(s=tsi, t=tmi)
        obs = ~np.isnan(self.Y)
        self.first = np.where(self.active.any(1), self.active.argmax(1), self.M)
        self.first_obs = np.where(obs.any(1), obs.argmax(1), self.M)
        self.last_hist = np.where(self.active.any(1), self.M - 1 - self.active[:, ::-1].argmax(1), -1)

        # ---------------- static attributes (forecast-window values from test.csv, else last history)
        last = d.sort_values("Date").groupby(["SKU_ID", "Region"]).last()
        tfirst = te.sort_values("Date").groupby(["SKU_ID", "Region"]).first()
        att = keys.set_index(["SKU_ID", "Region"])
        for c in ["Product_Family", "Customer_Name", "Sales_Channel"]:
            att[c] = tfirst[c].reindex(att.index).fillna(last[c].reindex(att.index))
        att = att.reset_index().merge(
            sm[["SKU_ID", "Powertrain_Application", "Size_Class", "Lifecycle_Status", "Effective_Launch",
                "Effective_EOL", "Replaces_SKU", "Business_Unit", "SKU_Description"]], on="SKU_ID", how="left")
        if prof is not None:
            att = att.merge(prof[["SKU_ID", "Region", "Intermittency_Class", "Ordering_Cycle", "Cycle_Last_12m",
                                  "Lost_Account", "Last_Switch_Date", "Customer_Switches"]],
                            on=["SKU_ID", "Region"], how="left")
        else:
            for c, v in [("Intermittency_Class", "New"), ("Ordering_Cycle", "unknown"), ("Cycle_Last_12m", "unknown"),
                         ("Lost_Account", False), ("Last_Switch_Date", ""), ("Customer_Switches", 0)]:
                att[c] = v
        att["Intermittency_Class"] = att.Intermittency_Class.fillna("New")
        att["Lost_Account"] = att.Lost_Account.fillna(False).astype(bool)
        att["Last_Switch_Date"] = att.Last_Switch_Date.fillna("")
        self.att = att
        self.cat_codes = {}
        for c in CATS:
            vals = att[c].fillna("NA").astype(str)
            extra = set(d[c].dropna().astype(str).unique()) if c in d.columns else set()
            cats = sorted(set(vals.unique()) | extra)
            self.cat_codes[c] = cats
            att[c + "_code"] = vals.map({v: i for i, v in enumerate(cats)}).astype(int).values
        self.launch_idx = np.array([ym_to_idx(x) if isinstance(x, str) else -999 for x in att.Effective_Launch])
        self.eol_idx = np.array([ym_to_idx(x) if isinstance(x, str) else 9999 for x in att.Effective_EOL])
        self.switch_idx = np.array([ym_to_idx(x) if isinstance(x, str) and x else -1 for x in att.Last_Switch_Date])
        # customer code per month (forward filled inside each series): models use the customer known at the origin
        ccode = {v: i for i, v in enumerate(self.cat_codes["Customer_Name"])}
        ch = np.full((self.S, self.M), -1, dtype=np.int32)
        ch[si, mi] = d.Customer_Name.astype(str).map(ccode).fillna(-1).astype(int).values
        chf = pd.DataFrame(np.where(ch >= 0, ch, np.nan).T).ffill().T.values
        self.cust_code_hist = np.where(np.isnan(chf), -1, chf).astype(np.int32)
        self.family = att.Product_Family.values
        self.region = att.Region.values

        # ---------------- macro (all months, cleaned)
        mac = load_macro().set_index("Date").reindex(self.months)[MACRO_COLS]
        self.macro = mac.interpolate(limit_direction="both")

        # ---------------- events: share of month covered, broadcast to series by scope
        self.events = {k: np.zeros((self.S, self.M), dtype=np.float32) for k in EVENT_CHANNELS}
        em = load_event_months()
        reg, fam = self.region, self.family
        chan, cust = att.Sales_Channel.values, att.Customer_Name.values
        self.event_series = {}
        for eid, g in em.groupby("Event_ID"):
            e = g.iloc[0]
            ch = _EVTYPE.get(e.Event_Type)
            if ch is None:
                continue
            st = e.Scope_Type
            if st == "Region":
                rows = reg == e.Scope_Value
            elif st == "Product_Family":
                rows = fam == e.Scope_Value
            elif st == "Channel":
                rows = chan == e.Scope_Value
            elif st == "Customer":
                rows = (cust == e.Scope_Customer) & (reg == e.Scope_Region)
            else:
                rows = np.ones(self.S, dtype=bool)
            if ch == "customer" and "permanent" in str(e.Description).lower():
                continue                      # level shift, not a temporary event (Helios EV-052)
            cols = [self.mpos[m] for m in g.Date if m in self.mpos]
            vals = g.Share_Of_Month.values[[m in self.mpos for m in g.Date]]
            if ch == "price_change":
                vals = vals * _price_pct(e.Description)
            self.events[ch][np.ix_(rows, cols)] += vals.astype(np.float32)
            self.event_series[eid] = (rows, cols)
        # permanent capacity step for Helios Auto Parts India from 2025-09 (EV-052)
        self.helios_step = np.zeros((self.S, self.M), dtype=np.float32)
        hel = (cust == "Helios Auto Parts") & (reg == "India")
        self.helios_step[np.ix_(hel, np.arange(self.M) >= self.mpos["2025-09"])] = 1.0
        # price increase taking effect next January, as seen in months Sep-Dec (pre-buy driver)
        self.price_inc_next_jan = np.array([C.PRICE_INCREASE_PCT.get(y + 1, 3.0) if m >= 9 else 0.0
                                            for y, m in zip(self.year_num, self.month_num)], dtype=np.float32)

    # ------------------------------------------------------------------------------
    def history(self, T: int, which: str = "Y") -> np.ndarray:
        """Copy of a target array with every column after T set to NaN (no look-ahead)."""
        a = getattr(self, which).copy()
        a[:, T + 1:] = np.nan
        return a

    def switch_at(self, T: int) -> np.ndarray:
        """Index of the latest customer switch known at origin T (-1 if none yet). Every series switches at most
        once, so a switch after T is simply not known yet (no look-ahead)."""
        return np.where((self.switch_idx >= 0) & (self.switch_idx <= T), self.switch_idx, -1)

    def customer_code_at(self, T: int, series: np.ndarray) -> np.ndarray:
        """Customer code of each series at origin T (static test-window code for series without history at T)."""
        c = self.cust_code_hist[series, min(T, self.M - 1)]
        return np.where(c >= 0, c, self.att["Customer_Name_code"].values[series])

    def alive_at(self, T: int, min_history: int = 3) -> np.ndarray:
        """Series with at least `min_history` active months up to T and not past EOL at T."""
        n_act = self.active[:, :T + 1].sum(1)
        return (n_act >= min_history) & (self.eol_idx > T)

    def series_index(self, sku: str, region: str) -> int:
        return self.kpos[(sku, region)]


def _price_pct(desc: str) -> float:
    import re
    m = re.search(r"(\d+(?:\.\d+)?)%", str(desc))
    return float(m.group(1)) if m else 0.0


@lru_cache(maxsize=1)
def get_panel() -> Panel:
    return Panel()
