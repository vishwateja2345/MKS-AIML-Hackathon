"""Stage 2 - the demand panel: one row per SKU-region series, one column per month.

``U`` = cleaned shipped units, ``D`` = unconstrained demand (what customers asked to have delivered).
NaN means "no usable observation" (no row, or quantity not recoverable) - never zero (business rule 3).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from . import config as C


@dataclass
class Panel:
    keys: pd.DataFrame            # one row per series (index = sid)
    U: np.ndarray                 # S x T_HIST shipped units
    D: np.ndarray                 # S x T_HIST unconstrained demand
    cust: np.ndarray              # S x T_ALL customer name ('' = no row)
    status: np.ndarray            # S x T_HIST int8: 0 observed, 1 no row, 2 quantity missing, 3 recovered from stockout file
    stockouts: pd.DataFrame       # per affected series-month: requested / shipped / lost / reason / listed
    macro: pd.DataFrame = field(default=None)
    events: pd.DataFrame = field(default=None)
    master: pd.DataFrame = field(default=None)

    @property
    def S(self):
        return len(self.keys)


def build_panel(train: pd.DataFrame, test: pd.DataFrame, master: pd.DataFrame, stock: pd.DataFrame,
                macro: pd.DataFrame, events: pd.DataFrame) -> Panel:
    tr = train[["SKU_ID", "Region", "t", "Units_Sold", "Customer_Name", "Sales_Channel"]].copy()
    te = test.copy()
    te["t"] = te["Date"].map(C.ym_to_t)
    k1 = tr.groupby(["SKU_ID", "Region"]).agg(first=("t", "min"), last=("t", "max"), channel=("Sales_Channel", "last"))
    k2 = te.groupby(["SKU_ID", "Region"]).agg(tfirst=("t", "min"), tlast=("t", "max"), tchannel=("Sales_Channel", "first"))
    keys = k1.join(k2, how="outer").reset_index()
    keys["in_train"] = keys["first"].notna()
    keys["in_test"] = keys["tfirst"].notna()
    keys["first"] = keys["first"].fillna(keys["tfirst"]).astype(int)
    keys["last"] = keys["last"].fillna(-1).astype(int)
    keys["channel"] = keys["channel"].fillna(keys["tchannel"])
    m = master.set_index("SKU_ID")
    for col, src in [("family", "Product_Family"), ("pt", "Powertrain_Application"), ("size", "Size_Class"),
                     ("status", "Lifecycle_Status"), ("replaces", "Replaces_SKU"), ("desc", "SKU_Description")]:
        keys[col] = keys["SKU_ID"].map(m[src])
    keys["fam"] = keys["SKU_ID"].str[:3]
    keys["launch_t"] = keys["SKU_ID"].map(m["Launch_Date"]).map(C.ym_to_t)
    keys["eol_t"] = keys["SKU_ID"].map(m["EOL_Date"]).map(lambda s: C.ym_to_t(s) if isinstance(s, str) else 10 ** 6)
    # start of the series' life in this region (launch month, or later regional entry)
    keys["start"] = np.where(keys["first"] > 0, keys["first"], np.minimum(keys["launch_t"], 0))
    keys = keys.sort_values(["SKU_ID", "Region"]).reset_index(drop=True)
    keys["sid"] = np.arange(len(keys))
    sid = {(a, b): i for i, (a, b) in enumerate(zip(keys["SKU_ID"], keys["Region"]))}
    S = len(keys)

    U = np.full((S, C.T_HIST), np.nan)
    status = np.ones((S, C.T_HIST), np.int8)
    cust = np.full((S, C.T_ALL), "", dtype=object)
    ix = np.array([sid[k] for k in zip(tr["SKU_ID"], tr["Region"])])
    U[ix, tr["t"].values] = tr["Units_Sold"].values
    status[ix, tr["t"].values] = np.where(tr["Units_Sold"].isna(), 2, 0)
    cust[ix, tr["t"].values] = tr["Customer_Name"].values
    ixe = np.array([sid[k] for k in zip(te["SKU_ID"], te["Region"])])
    cust[ixe, te["t"].values] = te["Customer_Name"].values

    # ---------------- unconstrained demand
    D = U.copy()
    so = stock.copy()
    so["t"] = so["Date"].map(C.ym_to_t)
    so["sid"] = [sid.get(k, -1) for k in zip(so["SKU_ID"], so["Region"])]
    so = so[so["sid"] >= 0].sort_values(["sid", "t"])
    listed = np.zeros((S, C.T_HIST), bool)
    listed[so["sid"].values, so["t"].values] = True
    rec = []
    for r in so.itertuples():
        i, t = r.sid, r.t
        if np.isnan(U[i, t]) or U[i, t] != r.Shipped_Units:
            # row missing in the ERP extract, or pack-of-10 rounding: the stockout file holds the exact shipment
            if np.isnan(U[i, t]):
                status[i, t] = 3
            U[i, t] = r.Shipped_Units
        D[i, t] = r.Requested_Units
        rec.append((i, t, r.Requested_Units, r.Shipped_Units, r.Lost_Units, r.Backordered_Units, r.Reason, 1))
        # back-orders are shipped the following month: that month's shipments overstate its own demand
        if r.Backordered_Units > 0 and t + 1 < C.T_HIST and not listed[i, t + 1] and not np.isnan(U[i, t + 1]):
            D[i, t + 1] = max(U[i, t + 1] - r.Backordered_Units, 0.0)
    # the stockout file is incomplete: during the semiconductor allocation every Electrical Assemblies shipment
    # was rationed. Unlisted months are corrected with the fill rate observed on the listed rows of the month.
    a, b = C.ym_to_t(C.ELA_SHORTAGE[0]), C.ym_to_t(C.ELA_SHORTAGE[1])
    fam_ela = (keys["fam"] == "ELA").values
    sem = so[(so["Reason"] == "Semiconductor allocation") & (so["Requested_Units"] > 0)]
    fill = sem.groupby("t").apply(lambda g: g["Shipped_Units"].sum() / (g["Requested_Units"] + g["Carried_In_Units"]).sum(),
                                  include_groups=False)
    for t in range(a, b + 1):
        if t not in fill.index:
            continue
        idx = np.where(fam_ela & ~listed[:, t] & (U[:, t] > 0))[0]
        est = np.round(U[idx, t] / fill[t])
        D[idx, t] = est
        rec += [(int(i), t, float(e), float(U[i, t]), float(e - U[i, t]), 0.0, "Semiconductor allocation (estimated)", 0)
                for i, e in zip(idx, est)]
    stockouts = pd.DataFrame(rec, columns=["sid", "t", "requested", "shipped", "lost", "backordered", "reason", "listed"])
    return Panel(keys=keys, U=U, D=D, cust=cust, status=status, stockouts=stockouts, macro=macro, events=events,
                 master=master)


def current_customer(panel: Panel, upto: int | None = None) -> np.ndarray:
    """Customer active in the last month with a row before ``upto`` and the month that customer started."""
    T = panel.cust.shape[1] if upto is None else upto
    cur = np.full(panel.S, "", dtype=object)
    since = np.zeros(panel.S, int)
    for i in range(panel.S):
        row = panel.cust[i, :T]
        nz = np.flatnonzero(row != "")
        if len(nz) == 0:
            continue
        c = row[nz[-1]]
        cur[i] = c
        j = len(nz) - 1
        while j > 0 and row[nz[j - 1]] == c:
            j -= 1
        since[i] = nz[j]
    return cur, since


def event_scope(panel: Panel, ev) -> np.ndarray:
    """Boolean vector over series: is the series in the scope of an events_calendar row (customer scope uses the
    customer active at the event start)."""
    k = panel.keys
    st, sv = ev.Scope_Type, ev.Scope_Value
    if st == "Global":
        return np.ones(panel.S, bool)
    if st == "Region":
        return np.array(k["Region"] == sv)
    if st == "Product_Family":
        return np.array(k["family"] == sv)
    if st == "Channel":
        return np.array(k["channel"] == sv)
    if st == "Customer":
        name, region = [x.strip() for x in sv.split("|")]
        t = min(C.ym_to_t(ev.start_month), C.T_ALL - 1)
        cu = panel.cust[:, t].copy()
        blank = cu == ""
        if blank.any():                      # no row that month: use the nearest earlier customer
            cur, _ = current_customer(panel, t + 1)
            cu[blank] = cur[blank]
        return np.array((cu == name) & (k["Region"] == region).values)
    return np.zeros(panel.S, bool)
