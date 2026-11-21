"""Stage 2 - anomalies, unconstrained demand and series structure (Workstream 2).

Data errors were fixed in stage 1; they enter the register here with Is_Error = True so the
dashboard shows errors and real events side by side. This stage decides, for every unusual
point, whether it is modelled, excluded from the training target, or corrected to unconstrained
demand (what customers asked for), and profiles each series (ordering cycle, intermittency,
customer switches, lost accounts).

Outputs
  outputs/clean/demand_history.parquet   history + Demand_Unconstrained, Demand_Model, Model_Weight, flags
  outputs/anomalies/anomaly_register.csv one row per flagged point or series-level event
  outputs/anomalies/series_profile.csv   one row per SKU-region
  outputs/anomalies/anomaly_summary.json counts and calibration numbers

Run:  python -m celeris.demand
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import config as C
from .data import load_events, load_event_months, load_history, load_master, load_stockouts
from .utils import ym_to_idx

KEY = ["Date", "SKU_ID", "Region"]
SKEY = ["SKU_ID", "Region"]
COVID = ("2020-02", "2020-09")
PREBUY_MONTHS = ("2022-11", "2022-12")      # deliveries ahead of the +9% Jan-2023 increase (EV-030 / EV-031)
PAYBACK_MONTHS = ("2023-01", "2023-02")
SPIKE_RATIO = 4.0
DIP_RATIO = 0.35


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _level(df: pd.DataFrame, col: str, window: int = 13) -> pd.Series:
    """Centred rolling median of positive values per series (robust local level of an order)."""
    v = df[col].where(df[col] > 0)
    g = v.groupby([df.SKU_ID, df.Region])
    lvl = g.transform(lambda s: s.rolling(window, center=True, min_periods=4).median())
    return lvl.fillna(g.transform("median"))


def _monthly_level(df: pd.DataFrame, col: str, window: int = 13) -> pd.Series:
    """Centred rolling mean including zeros: average demand per month (ordering cycle neutral)."""
    v = df[col]
    g = v.groupby([df.SKU_ID, df.Region])
    return g.transform(lambda s: s.rolling(window, center=True, min_periods=6).mean())


def _cycle_from_zero_share(z: float) -> str:
    if np.isnan(z):
        return "unknown"
    if z < 0.2:
        return "monthly"
    if z < 0.58:
        return "bi-monthly"
    if z < 0.8:
        return "quarterly"
    return "sporadic"


def _syntetos_boylan(x: np.ndarray) -> tuple[float, float, str]:
    """ADI (average inter-demand interval) and CV^2 of non-zero sizes -> SBC class."""
    x = x[~np.isnan(x)]
    nz = x[x > 0]
    if len(nz) < 2:
        return np.nan, np.nan, "Insufficient"
    adi = len(x) / len(nz)
    cv2 = float((nz.std(ddof=0) / nz.mean()) ** 2)
    if adi < 1.32:
        cls = "Smooth" if cv2 < 0.49 else "Erratic"
    else:
        cls = "Intermittent" if cv2 < 0.49 else "Lumpy"
    return float(adi), cv2, cls


def _event_ids_per_row(h: pd.DataFrame, em: pd.DataFrame) -> pd.Series:
    """Semicolon-joined Event_IDs whose scope covers each history row (demand-relevant types)."""
    rel = em[em.Event_Type.isin(["Disruption", "Holiday", "Customer Event", "Logistics", "Supply Constraint",
                                 "System", "Market Entry", "Price Change", "Announcement"])]
    out = pd.Series("", index=h.index, dtype=object)
    for eid, g in rel.groupby("Event_ID"):
        e = g.iloc[0]
        m = h.Date.isin(set(g.Date))
        st = e.Scope_Type
        if st == "Region":
            m &= h.Region.eq(e.Scope_Value)
        elif st == "Product_Family":
            m &= h.Product_Family.eq(e.Scope_Value)
        elif st == "Channel":
            m &= h.Sales_Channel.eq(e.Scope_Value)
        elif st == "Customer":
            m &= h.Customer_Name.eq(e.Scope_Customer) & h.Region.eq(e.Scope_Region)
        out[m] = out[m] + eid + ";"
    return out.str.rstrip(";")


class Register:
    def __init__(self):
        self.parts: list[pd.DataFrame] = []

    def add(self, rows: pd.DataFrame, category: str, typ: str, reason, action: str, is_error: bool,
            observed=None, expected=None, event_id="") -> None:
        if len(rows) == 0:
            return
        f = pd.DataFrame({
            "Date": rows.Date.values, "SKU_ID": rows.SKU_ID.values, "Region": rows.Region.values,
            "Product_Family": rows.Product_Family.values if "Product_Family" in rows else "(all)",
            "Customer_Name": rows.Customer_Name.values if "Customer_Name" in rows else "(all)",
            "Sales_Channel": rows.Sales_Channel.values if "Sales_Channel" in rows else "(all)",
        })
        f["Category"], f["Type"], f["Action"], f["Is_Error"] = category, typ, action, is_error
        f["Reason"] = reason.values if isinstance(reason, pd.Series) else reason
        f["Units_Observed"] = observed.values if isinstance(observed, pd.Series) else observed
        f["Units_Expected"] = expected.values if isinstance(expected, pd.Series) else expected
        f["Event_ID"] = event_id.values if isinstance(event_id, pd.Series) else event_id
        self.parts.append(f)

    def frame(self) -> pd.DataFrame:
        r = pd.concat(self.parts, ignore_index=True)
        r = r.sort_values(["Date", "SKU_ID", "Region", "Category"], kind="stable").reset_index(drop=True)
        r.insert(0, "Anomaly_ID", [f"AN-{i:06d}" for i in range(1, len(r) + 1)])
        cols = ["Anomaly_ID", "Date", "SKU_ID", "Region", "Product_Family", "Customer_Name", "Sales_Channel",
                "Category", "Type", "Units_Observed", "Units_Expected", "Reason", "Action", "Event_ID", "Is_Error"]
        return r[cols]


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def run(verbose: bool = True) -> dict:
    t0 = time.time()
    C.ensure_dirs()
    h = load_history().copy()
    sm = load_master()
    so = load_stockouts()
    em = load_event_months()
    ev = load_events()
    dq = pd.read_parquet(C.DQ_DIR / "dq_issues.parquet")
    reg = Register()
    h = h.sort_values(SKEY + ["Date"]).reset_index(drop=True)
    h["mi"] = ym_to_idx(h.Date).values
    h["Event_IDs"] = _event_ids_per_row(h, em)
    calib: dict = {}

    # ------------------------------------------------------------ data errors -> register
    VALUE_ERRORS = ["Negative Units_Sold", "Units_Sold off by a power of ten", "Units recorded in packs of 10",
                    "Unit price recorded in cents", "Unit price in EUR", "Zero unit price", "Unit price differs",
                    "Revenue_USD off by a power of ten", "Revenue_USD != Units_Sold", "Units_Sold blank but revenue",
                    "Units_Sold contradicts Shipped_Units", "Impossible year", "Record_ID loaded twice",
                    "Units_Sold blank or '-'", "Units_Sold blank and not recoverable",
                    "Month missing from the extract", "Missing units or row also listed"]
    d = dq[dq.File.eq("train.csv") & dq.Region.notna() & dq.Date.notna()]
    d = d[d.Issue_Type.str.startswith(tuple(VALUE_ERRORS))]
    d = d.merge(h[KEY + ["Product_Family", "Customer_Name", "Sales_Channel"]], on=KEY, how="inner")
    gap = d.Issue_Type.str.startswith(("Month missing", "Units_Sold blank and not recoverable"))
    for is_gap, g in d.groupby(gap):
        reg.add(g, "Data gap" if is_gap else "Data error", g.Issue_Type,
                g.Value_Before.fillna("").astype(str).str.slice(0, 40) + " -> " +
                g.Value_After.fillna("").astype(str).str.slice(0, 40),
                g.Action, is_error=True, observed=pd.to_numeric(g.Value_Before, errors="coerce"),
                expected=pd.to_numeric(g.Value_After, errors="coerce"),
                event_id=np.where(g.Issue_Type.str.startswith(("Month missing", "Units_Sold blank and not"))
                                  & g.Region.eq("Latin America") & g.Date.between("2023-03", "2023-05"),
                                  "EV-033", ""))

    # ------------------------------------------------------------ recorded stockouts
    sok = so.set_index(KEY)
    key = pd.MultiIndex.from_frame(h[KEY])
    listed = key.isin(sok.index)
    req = pd.Series(sok.Requested_Units.reindex(key).values, index=h.index)
    h["Demand_Unconstrained"] = h.Units_Sold.astype(float)
    h.loc[listed, "Demand_Unconstrained"] = req[listed]
    h["Stockout_Flag"] = np.where(listed, "recorded", "")
    h["Lost_Units"] = 0.0
    h.loc[listed, "Lost_Units"] = sok.Lost_Units.reindex(key[listed]).values
    h["Backorder_In"] = 0.0
    so_ = so.copy()
    so_["mi_next"] = ym_to_idx(so_.Date).values + 1
    bo = so_[so_.Backordered_Units > 0].set_index(["SKU_ID", "Region", "mi_next"]).Backordered_Units
    k2 = pd.MultiIndex.from_frame(h[["SKU_ID", "Region", "mi"]])
    catch = k2.isin(bo.index) & ~listed & h.Units_Sold.notna()
    h.loc[catch, "Backorder_In"] = bo.reindex(k2[catch]).values
    h.loc[catch, "Demand_Unconstrained"] = (h.Units_Sold[catch] - h.Backorder_In[catch]).clip(lower=0)
    h.loc[catch, "Stockout_Flag"] = "catch_up"
    calib["recorded_stockout_months"] = int(listed.sum())
    calib["backorder_catch_up_months"] = int(catch.sum())

    rows = h[listed]
    reg.add(rows, "Supply constraint", "Stockout (recorded)",
            "Fill rate " + sok.Fill_Rate_Pct.reindex(key[listed]).round(1).astype(str).values + "%, reason: "
            + sok.Reason.reindex(key[listed]).values, "Demand = Requested_Units (unconstrained)", False,
            rows.Units_Sold, rows.Demand_Unconstrained,
            np.where(rows.Product_Family.eq("Electrical Assemblies") & rows.Date.between(C.CHIP_SHORTAGE_START,
                                                                                         C.CHIP_SHORTAGE_END),
                     "EV-019", ""))
    rows = h[catch]
    reg.add(rows, "Supply constraint", "Backorder catch-up",
            "Prior-month backorder of " + rows.Backorder_In.astype(int).astype(str) + " units shipped this month",
            "Demand = shipped - backorder carried in", False, rows.Units_Sold, rows.Demand_Unconstrained)

    # ------------------------------------------------------------ inferred stockouts (chip shortage EV-019)
    # The stockout file lists ~69% of Electrical Assemblies series-months in the shortage window. The rest show
    # the same depression, so they were constrained too. Their demand is estimated from the series reference level
    # (geometric mean of pre- and post-shortage levels) times the request ratio measured on listed months.
    ela = h.Product_Family.eq("Electrical Assemblies")
    win = ela & h.Date.between(C.CHIP_SHORTAGE_START, C.CHIP_SHORTAGE_END)
    pos_u = h.Units_Sold.where(h.Units_Sold > 0)
    pre = pos_u[ela & h.Date.between("2020-09", "2021-02")].groupby([h.SKU_ID, h.Region]).median()
    post = pos_u[ela & h.Date.between("2022-10", "2023-03")].groupby([h.SKU_ID, h.Region]).median()
    ref = pd.concat([pre.rename("pre"), post.rename("post")], axis=1)
    ref["ref"] = np.sqrt(ref.pre * ref.post).fillna(ref.pre).fillna(ref.post)
    sk = pd.MultiIndex.from_frame(h[SKEY])
    h["Chip_Ref"] = np.where(win, ref.ref.reindex(sk).values, np.nan)
    lw = win & listed & h.Chip_Ref.gt(0)
    req_rel = (h.Demand_Unconstrained / h.Chip_Ref)[lw].groupby(h.Date[lw]).median()
    ship_rel_l = (h.Units_Sold / h.Chip_Ref)[lw & h.Units_Sold.gt(0)].groupby(h.Date[lw]).median()
    unl = win & ~listed & h.Units_Sold.gt(0) & h.Chip_Ref.gt(0) & ~catch
    ship_rel_u = (h.Units_Sold / h.Chip_Ref)[unl].groupby(h.Date[unl]).median()
    fr_m = (so[so.SKU_ID.str.startswith("ELA") & so.Date.between(C.CHIP_SHORTAGE_START, C.CHIP_SHORTAGE_END)]
            .groupby("Date").apply(lambda g: g.Shipped_Units.sum() / (g.Requested_Units + g.Carried_In_Units).sum(),
                                   include_groups=False))
    # A month in the window that is not listed is constrained when it ships clearly below what customers ask for.
    exp_req = h.Chip_Ref * h.Date.map(req_rel).astype(float)
    infer = unl & (h.Units_Sold < 0.9 * exp_req)
    fill = h.Date.map(fr_m).astype(float)
    est = np.maximum(h.Units_Sold / fill, h.Units_Sold).where(infer)
    est = np.minimum(est, exp_req * 1.5).round()
    h.loc[infer, "Lost_Units"] = (est - h.Units_Sold)[infer].clip(lower=0)
    h.loc[infer, "Demand_Unconstrained"] = est[infer]
    h.loc[infer, "Stockout_Flag"] = "inferred"
    calib["chip_shortage"] = {
        "listed_share_of_window_months": float(listed[win].mean()),
        "inferred_months": int(infer.sum()),
        "listed_shipped_over_ref_median": float(ship_rel_l.median()),
        "unlisted_shipped_over_ref_median": float(ship_rel_u.median()),
        "requested_over_ref_by_month": {k: round(float(v), 3) for k, v in req_rel.items()},
        "fill_rate_by_month": {k: round(float(v), 3) for k, v in fr_m.items()},
    }
    rows = h[infer]
    reg.add(rows, "Supply constraint", "Stockout (inferred, not in stockout file)",
            "Inside EV-019 shortage; shipped " + (rows.Units_Sold / rows.Chip_Ref).round(2).astype(str)
            + "x reference level; fill rate that month " + rows.Date.map(fr_m).round(2).astype(str),
            "Demand = shipped / measured fill rate of the month (capped)", False, rows.Units_Sold,
            rows.Demand_Unconstrained, "EV-019")

    # ------------------------------------------------------------ spikes and dips (real demand)
    h["Level"] = _level(h, "Demand_Unconstrained")
    u = h.Demand_Unconstrained
    lvl = h.Level
    is_supply = h.Stockout_Flag.ne("")
    spike = u.gt(SPIKE_RATIO * lvl) & (u - lvl).gt(25) & ~is_supply
    prebuy = h.Date.between(*PREBUY_MONTHS)
    h["Spike_Type"] = ""
    h.loc[spike & prebuy, "Spike_Type"] = "pre_buy"
    h.loc[spike & ~prebuy, "Spike_Type"] = "one_off"
    rows = h[spike]
    reg.add(rows, "Real demand",
            np.where(rows.Spike_Type.eq("pre_buy"), "Pre-buy ahead of 9% price rise", "One-off / bulk order"),
            (rows.Demand_Unconstrained / rows.Level).round(1).astype(str) + "x local level; revenue reconciles",
            "Kept in history; capped at local level in the training target", False, rows.Units_Sold, rows.Level,
            np.where(rows.Spike_Type.eq("pre_buy"), "EV-030", ""))

    has_ev = h.Event_IDs.ne("")
    dip = u.notna() & u.gt(0) & u.lt(DIP_RATIO * lvl) & lvl.gt(10) & ~is_supply
    rows = h[dip & has_ev]
    reg.add(rows, "Real demand", "Event-driven dip", "Events " + rows.Event_IDs + "; " +
            (rows.Demand_Unconstrained / rows.Level).round(2).astype(str) + "x local level",
            "Kept; modelled with event features", False, rows.Units_Sold, rows.Level, rows.Event_IDs)
    rows = h[dip & ~has_ev]
    reg.add(rows, "Unexplained", "Unexplained dip",
            (rows.Demand_Unconstrained / rows.Level).round(2).astype(str) + "x local level, no event in scope",
            "Kept as demand; listed for review with sales (possible unrecorded stockout)", False, rows.Units_Sold,
            rows.Level)
    h["Dip_Flag"] = np.where(dip & has_ev, "event", np.where(dip, "unexplained", ""))

    # COVID and holiday zeros are real: register them once per event scope (series-level rows would flood it)
    for eid, title in [("EV-009", "COVID-19 lockdown"), ("EV-010", "COVID-19 lockdown"), ("EV-011", "COVID-19 lockdown"),
                       ("EV-012", "COVID-19 lockdown"), ("EV-013", "COVID-19 lockdown")]:
        m = h.Event_IDs.str.contains(eid, regex=False)
        if m.any():
            g = h[m].groupby("Region").agg(Date=("Date", "min"), obs=("Demand_Unconstrained", "sum"),
                                           exp=("Level", "sum")).reset_index()
            g["SKU_ID"] = "(all)"
            reg.add(g, "Real demand", "Disruption (region level)", title + ": demand " +
                    (g.obs / g.exp).round(2).astype(str) + "x normal level during the event",
                    "Kept in history; event months down-weighted in the training target", False, g.obs, g.exp, eid)

    # ------------------------------------------------------------ series structure
    prof = []
    msm = sm.set_index("SKU_ID")
    for (s, rg), g in h.groupby(SKEY, sort=False):
        d_ = g.Demand_Unconstrained.values.astype(float)
        dates = g.Date.values
        known = ~np.isnan(d_)
        nz = d_ > 0
        zs = float((d_[known] == 0).mean()) if known.any() else np.nan
        last12 = known & (g.mi.values > g.mi.values.max() - 12)
        z12 = float((d_[last12] == 0).mean()) if last12.any() else np.nan
        # yearly cycle sequence
        yrs = g.Year.values
        cyc = {}
        for y in np.unique(yrs):
            sel = (yrs == y) & known
            if sel.sum() >= 8:
                cyc[int(y)] = _cycle_from_zero_share(float((d_[sel] == 0).mean()))
        seq = [(y, c) for y, c in cyc.items() if c in ("monthly", "bi-monthly", "quarterly")]
        changes = [(seq[i][0], seq[i - 1][1], seq[i][1]) for i in range(1, len(seq)) if seq[i][1] != seq[i - 1][1]]
        # trailing zero run (unknown months skipped)
        tz = 0
        for x in d_[known][::-1]:
            if x > 0:
                break
            tz += 1
        prior = d_[known][:-tz] if tz else d_[known]
        prior_nz = float((prior > 0).mean()) if len(prior) else 0.0
        # lost account: the series kept ordering on its cycle, then went silent for at least two full cycles
        cyc_len = {"monthly": 1, "bi-monthly": 2, "quarterly": 3}.get(seq[-1][1] if seq else "monthly", 1)
        lost = (tz >= max(6, 3 * cyc_len)) and prior_nz > 0.25 and dates[-1] == C.HIST_END
        adi, cv2, cls = _syntetos_boylan(d_[known][-36:])
        cust = g.Customer_Name.values
        sw_idx = [i for i in range(1, len(cust)) if cust[i] != cust[i - 1]]
        lc = msm.loc[s]
        prof.append(dict(
            SKU_ID=s, Region=rg, Product_Family=g.Product_Family.iloc[0], Customer_Last=cust[-1],
            Channel_Last=g.Sales_Channel.values[-1], Powertrain_Application=lc.Powertrain_Application,
            Lifecycle_Status=lc.Lifecycle_Status, First_Month=dates[0], Last_Month=dates[-1],
            Months_Observed=int(known.sum()), Zero_Share=zs, Zero_Share_Last_12m=z12,
            Ordering_Cycle=_cycle_from_zero_share(zs), Cycle_Last_12m=_cycle_from_zero_share(z12),
            Cycle_Changes="; ".join(f"{y}: {a} -> {b}" for y, a, b in changes), N_Cycle_Changes=len(changes),
            Trailing_Zeros=tz, Lost_Account=bool(lost), Customer_Switches=len(sw_idx),
            Last_Switch_Date=dates[sw_idx[-1]] if sw_idx else "",
            Previous_Customer=cust[sw_idx[-1] - 1] if sw_idx else "",
            ADI=adi, CV2=cv2, Intermittency_Class=cls,
            Mean_Last_12m=float(np.nanmean(d_[last12])) if last12.any() else np.nan,
            Mean_Prev_12m=float(np.nanmean(d_[known & (g.mi.values <= g.mi.values.max() - 12)
                                             & (g.mi.values > g.mi.values.max() - 24)]))
            if (known & (g.mi.values <= g.mi.values.max() - 12)).any() else np.nan,
        ))
        first = g.iloc[0]
        for y, a, b in changes:
            reg.add(pd.DataFrame([{"Date": f"{y}-01", "SKU_ID": s, "Region": rg, "Product_Family": first.Product_Family,
                                   "Customer_Name": cust[-1], "Sales_Channel": first.Sales_Channel}]),
                    "Structural change", "Ordering-cycle change", f"{a} -> {b}",
                    "Forecast phases orders on the latest cycle; level measured per month, not per order", False)
        for i in sw_idx:
            b = np.nanmean(d_[max(0, i - 12):i])
            a = np.nanmean(d_[i:i + 12])
            reg.add(pd.DataFrame([{"Date": dates[i], "SKU_ID": s, "Region": rg, "Product_Family": first.Product_Family,
                                   "Customer_Name": cust[i], "Sales_Channel": g.Sales_Channel.values[i]}]),
                    "Structural change", "Customer switch",
                    f"{cust[i - 1]} -> {cust[i]}; 12-month mean {b:.0f} -> {a:.0f} ({a / b - 1:+.0%})" if b > 0 else
                    f"{cust[i - 1]} -> {cust[i]}",
                    "Level after the switch drives the forecast; pre-switch history down-weighted", False, a, b)
        if lost:
            reg.add(pd.DataFrame([{"Date": dates[known][-tz], "SKU_ID": s, "Region": rg,
                                   "Product_Family": first.Product_Family, "Customer_Name": cust[-1],
                                   "Sales_Channel": g.Sales_Channel.values[-1]}]),
                    "Structural change", "Lost account",
                    f"{tz} consecutive months without orders up to {C.HIST_END} after ordering {prior_nz:.0%} of months",
                    "Forecast 0 (account lost); listed in planner exceptions", False, 0.0,
                    float(np.nanmean(prior[-12:])) if len(prior) else np.nan)
    prof = pd.DataFrame(prof)

    # ------------------------------------------------------------ level shifts and market entry
    hel = h[h.Customer_Name.eq("Helios Auto Parts") & h.Region.eq("India")]
    hb = hel[hel.Date.between("2024-09", "2025-08")].groupby("Date").Demand_Unconstrained.sum().mean()
    ha = hel[hel.Date.between("2025-09", C.HIST_END)].groupby("Date").Demand_Unconstrained.sum().mean()
    reg.add(pd.DataFrame([{"Date": "2025-09", "SKU_ID": "(all)", "Region": "India",
                           "Product_Family": "(all)", "Customer_Name": "Helios Auto Parts", "Sales_Channel": "(all)"}]),
            "Structural change", "Level shift (capacity increase)",
            f"EV-052 second assembly line: monthly demand {hb:.0f} -> {ha:.0f} ({ha / hb - 1:+.0%})",
            "Post-break level used; pre-break history down-weighted for this customer", False, ha, hb, "EV-052")
    calib["helios_india_step"] = float(ha / hb - 1)
    mea = h[h.Region.eq("Middle East & Africa")]
    reg.add(pd.DataFrame([{"Date": "2022-01", "SKU_ID": "(all)", "Region": "Middle East & Africa",
                           "Product_Family": "(all)", "Customer_Name": "(all)", "Sales_Channel": "(all)"}]),
            "Structural change", "New region (market entry)",
            f"EV-024: region opened Jan 2022; first-year demand {mea[mea.Year.eq(2022)].Demand_Unconstrained.sum():,.0f} units",
            "Series start 2022-01; region age is a model feature", False, event_id="EV-024")
    nex = h[h.Customer_Name.eq("Nexon Motor Group") & h.Region.eq("Europe")].groupby("Date").Demand_Unconstrained.sum()
    nb_ = nex.loc["2023-06":"2023-09"].mean()
    reg.add(pd.DataFrame([{"Date": "2023-10", "SKU_ID": "(all)", "Region": "Europe", "Product_Family": "(all)",
                           "Customer_Name": "Nexon Motor Group", "Sales_Channel": "(all)"}]),
            "Real demand", "Customer event (strike)",
            f"EV-038 labour strike: Oct-Nov 2023 at {nex.loc['2023-10':'2023-11'].mean() / nb_:.0%} of normal, "
            f"Dec at {nex.loc['2023-12'] / nb_:.0%}", "Kept; excluded from the training target", False,
            nex.loc["2023-10":"2023-11"].mean(), nb_, "EV-038")
    calib["nexon_strike_ratio"] = float(nex.loc["2023-10":"2023-11"].mean() / nb_)

    # pre-buy at total level (all families): ratio of Nov-Dec 2022 and Jan-Feb 2023 to normal seasonality
    tot = h.groupby("Date").Demand_Unconstrained.sum()
    ma = tot.rolling(12, center=True).mean()
    ratio = tot / ma
    mon = pd.Series([d[5:] for d in tot.index], index=tot.index)
    seas = ratio[(tot.index < "2022-06") | (tot.index > "2023-06")].groupby(mon).median()
    adj = ratio / mon.map(seas)
    calib["prebuy_index"] = {k: round(float(v), 3) for k, v in adj.loc["2022-09":"2023-03"].items()}
    reg.add(pd.DataFrame([{"Date": "2022-12", "SKU_ID": "(all)", "Region": "(all)", "Product_Family": "(all)",
                           "Customer_Name": "(all)", "Sales_Channel": "(all)"}]),
            "Real demand", "Pre-buy before price increase",
            f"9% increase announced 15 Nov 2022 (EV-030): Dec 2022 at {adj['2022-12']:.2f}x and Jan 2023 at "
            f"{adj['2023-01']:.2f}x seasonal normal", "Kept in history; Dec-2022/Jan-2023 excess removed from target",
            False, event_id="EV-030")

    # master data vs transactions
    raw_sm = pd.read_csv(C.RAW_DIR / "sku_master.csv", dtype=str, keep_default_na=False).set_index("SKU_ID")
    for r in sm.itertuples():
        raw_bu = raw_sm.Business_Unit.get(r.SKU_ID, r.Business_Unit)
        if raw_bu != r.Business_Unit:
            reg.add(pd.DataFrame([{"Date": C.HIST_START, "SKU_ID": r.SKU_ID, "Region": "(all)",
                                   "Product_Family": r.Product_Family, "Customer_Name": "", "Sales_Channel": ""}]),
                    "Master data", "Business unit contradicts transactions",
                    f"Master says {raw_bu}; every transaction and every other {r.Product_Family} SKU says "
                    f"{r.Business_Unit}", "Business unit taken from transactions; master flagged for correction", True)
    for r in sm[sm.First_Sale.notna() & (sm.First_Sale < sm.Launch_Date)].itertuples():
        reg.add(pd.DataFrame([{"Date": r.First_Sale, "SKU_ID": r.SKU_ID, "Region": "(all)",
                               "Product_Family": r.Product_Family, "Customer_Name": "", "Sales_Channel": ""}]),
                "Master data", "Transactions before Launch_Date",
                f"Master Launch_Date {r.Launch_Date}; first transaction {r.First_Sale}",
                "Effective launch = first transaction; master flagged for correction", True)
    for r in sm[sm.Lifecycle_Status.eq("Planned Launch")].itertuples():
        reg.add(pd.DataFrame([{"Date": r.Launch_Date, "SKU_ID": r.SKU_ID, "Region": "(all)",
                               "Product_Family": r.Product_Family, "Customer_Name": "", "Sales_Channel": ""}]),
                "Lifecycle", "Planned launch (no history)", f"Replaces {r.Replaces_SKU}",
                "Forecast from predecessor level x launch ramp learned from past replacements", False)
    for r in sm[sm.EOL_Date.notna()].itertuples():
        reg.add(pd.DataFrame([{"Date": r.EOL_Date, "SKU_ID": r.SKU_ID, "Region": "(all)",
                               "Product_Family": r.Product_Family, "Customer_Name": "", "Sales_Channel": ""}]),
                "Lifecycle", f"EOL ({r.Lifecycle_Status})", f"EOL {r.EOL_Date}",
                "Zero after EOL (rule 5); run-down after successor launch", False)

    # ------------------------------------------------------------ training target
    # Demand_Model is what the forecaster learns from: unconstrained demand with one-off spikes, the
    # Dec-2022 pre-buy/Jan-2023 payback and the Nexon strike replaced by the local monthly level.
    # Model_Weight down-weights COVID months and history before a customer switch / the Helios step.
    dm = h.Demand_Unconstrained.copy()
    one_off = h.Spike_Type.ne("")
    dm[one_off] = h.Level[one_off]
    mlev = _monthly_level(h.assign(_d=dm), "_d")
    pb = h.Date.isin(["2022-12", "2023-01"]) & h.Demand_Unconstrained.notna()
    pb_fac = h.Date.map({"2022-12": adj["2022-12"], "2023-01": adj["2023-01"]}).astype(float)
    dm[pb] = (h.Demand_Unconstrained[pb] / pb_fac[pb]).round()
    strike = h.Customer_Name.eq("Nexon Motor Group") & h.Region.eq("Europe") & h.Date.between("2023-10", "2023-12")
    dm[strike & mlev.notna()] = mlev[strike & mlev.notna()].round()
    h["Demand_Model"] = dm
    w = pd.Series(1.0, index=h.index)
    w[h.Date.between(*COVID)] = 0.3
    w[strike] = 0.3
    # (history before a customer switch is down-weighted to 0.5 inside the model's training set, using only
    #  switches known at each training origin; see celeris/models/features.training_set)
    w[h.Customer_Name.eq("Helios Auto Parts") & h.Region.eq("India") & (h.Date < "2025-09")] *= 0.7
    w[h.Demand_Unconstrained.isna()] = 0.0
    h["Model_Weight"] = w.round(2)

    # anomaly types per row for the dashboard
    regdf = reg.frame()
    at = (regdf[regdf.SKU_ID.ne("(all)") & regdf.Region.ne("(all)")].groupby(KEY).Type
          .agg(lambda s: "; ".join(sorted({str(x) for x in s if pd.notna(x)}))))
    h = h.join(at.rename("Anomaly_Types"), on=KEY)
    h["Anomaly_Types"] = h.Anomaly_Types.fillna("")
    h = h.drop(columns=["mi", "Chip_Ref"])
    h.to_parquet(C.CLEAN_DIR / "demand_history.parquet", index=False)
    regdf.to_csv(C.ANOMALY_DIR / "anomaly_register.csv", index=False)
    prof.to_csv(C.ANOMALY_DIR / "series_profile.csv", index=False)

    summ = (regdf.groupby(["Category", "Type", "Is_Error"]).size().rename("Count").reset_index()
            .sort_values(["Category", "Count"], ascending=[True, False]))
    out = {
        "by_type": summ.to_dict(orient="records"),
        "by_category": regdf.groupby("Category").size().to_dict(),
        "errors_vs_real": {"errors": int(regdf.Is_Error.sum()), "real_or_structural": int((~regdf.Is_Error).sum())},
        "shipped_units_total": float(h.Units_Sold.sum()),
        "unconstrained_units_total": float(h.Demand_Unconstrained.sum()),
        "lost_units_recorded": float(h.Lost_Units[h.Stockout_Flag.eq("recorded")].sum()),
        "lost_units_inferred": float(h.Lost_Units[h.Stockout_Flag.eq("inferred")].sum()),
        "ordering_cycles": prof.Ordering_Cycle.value_counts().to_dict(),
        "cycle_last_12m": prof.Cycle_Last_12m.value_counts().to_dict(),
        "intermittency_classes": prof.Intermittency_Class.value_counts().to_dict(),
        "lost_accounts": int(prof.Lost_Account.sum()),
        "customer_switches": int(prof.Customer_Switches.sum()),
        "series_with_cycle_change": int((prof.N_Cycle_Changes > 0).sum()),
        "calibration": calib,
        "runtime_s": round(time.time() - t0, 1),
    }
    (C.ANOMALY_DIR / "anomaly_summary.json").write_text(json.dumps(out, indent=2, default=str))
    if verbose:
        pd.set_option("display.width", 250)
        print(summ.to_string(index=False))
        print(json.dumps({k: v for k, v in out.items() if k not in ("by_type",)}, indent=1, default=str)[:4000])
        print(f"demand stage done in {time.time() - t0:.0f}s")
    return {"demand": h, "register": regdf, "profile": prof, "summary": out}


if __name__ == "__main__":
    run()
