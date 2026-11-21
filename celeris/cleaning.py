"""Stage 1 - cleaning (Workstream 1).

Turns the raw ERP extract into one clean row per Date-SKU-Region, cleans the reference files
and writes a machine-readable data-quality report.

Outputs
  outputs/clean/history_clean.parquet (+ .csv)  one row per Date-SKU-Region over each series' active
                                                span 2019-01..2026-10. Months absent from the extract are
                                                kept with Row_Status='missing_row' and Units_Sold=NaN (rule 3).
  outputs/clean/macro_clean.csv                 8 indicators, 2019-01..2028-05
  outputs/clean/sku_master_clean.csv            master data + effective launch / EOL + flags
  outputs/clean/stockouts_clean.csv             stockout file, validated, joined to history
  outputs/clean/events_clean.csv                events with month spans and parsed scope
  outputs/clean/event_months.csv                one row per event x month with share of month covered
  outputs/dq/dq_issues.parquet (+ .csv)         one row per issue x record
  outputs/dq/dq_summary.csv                     issues by file and type: rows affected and action
  outputs/dq/dq_report.json                     before/after profiles, issue summary, validation checks

Run:  python -m celeris.cleaning
"""
from __future__ import annotations

import difflib
import json
import re
import time

import numpy as np
import pandas as pd

from . import config as C
from .utils import idx_to_ym, month_range, ym_to_idx

# --------------------------------------------------------------------------------------
# Normalisers (unit-tested in tests/test_cleaning.py)
# --------------------------------------------------------------------------------------
_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def norm_period(v) -> str | None:
    """Parse the date variants of the extract to 'YYYY-MM'. Returns None when unparseable."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip()
    if not s:
        return None
    m = re.fullmatch(r"(\d{4})[-/](\d{1,2})(?:[-/]\d{1,2})?", s)            # 2023-01, 2023/01, 2023-01-15
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
    else:
        m = re.fullmatch(r"(\d{1,2})[-/](\d{4})", s)                          # 01/2023, 01-2023
        if m:
            mo, y = int(m.group(1)), int(m.group(2))
        else:
            m = re.fullmatch(r"([A-Za-z]{3})[A-Za-z]*[\s\-]+(\d{4})", s)       # Jan 2023, Jan-2023, January 2023
            if not m or m.group(1).lower() not in _MONTHS:
                return None
            mo, y = _MONTHS[m.group(1).lower()], int(m.group(2))
    if not (1 <= mo <= 12 and 1900 <= y <= 2100):
        return None
    return f"{y:04d}-{mo:02d}"


def norm_sku(v) -> str | None:
    """'THM008', ' HYD-041', 'HYD_006', 'PMP-55', 'bss-6' -> 'FAM-NNN'."""
    if v is None:
        return None
    m = re.fullmatch(r"\s*([A-Za-z]{3})\s*[-_ ]?\s*(\d{1,3})\s*", str(v))
    if not m:
        return None
    return f"{m.group(1).upper()}-{int(m.group(2)):03d}"


_REGION_ALIASES = {
    "north america": "North America", "n. america": "North America", "n america": "North America",
    "na": "North America", "noram": "North America", "north-america": "North America",
    "europe": "Europe", "eu": "Europe", "emea": "Europe",
    "asia pacific": "Asia Pacific", "asia-pacific": "Asia Pacific", "apac": "Asia Pacific", "ap": "Asia Pacific",
    "india": "India",
    "latin america": "Latin America", "latin-america": "Latin America", "latam": "Latin America",
    "middle east & africa": "Middle East & Africa", "middle east and africa": "Middle East & Africa",
    "me&a": "Middle East & Africa", "mea": "Middle East & Africa", "middle-east & africa": "Middle East & Africa",
}

_CHANNEL_ALIASES = {
    "direct oem": "Direct OEM", "direct-oem": "Direct OEM", "oem direct": "Direct OEM", "oem": "Direct OEM",
    "tier-1 distributor": "Tier-1 Distributor", "tier 1 distributor": "Tier-1 Distributor",
    "t1 distributor": "Tier-1 Distributor", "tier1 distributor": "Tier-1 Distributor",
    "aftermarket": "Aftermarket", "after-market": "Aftermarket", "after market": "Aftermarket",
    "export": "Export",
}


def _squash(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()


def norm_region(v) -> str | None:
    if v is None:
        return None
    return _REGION_ALIASES.get(_squash(v).lower())


def norm_channel(v) -> str | None:
    if v is None:
        return None
    return _CHANNEL_ALIASES.get(_squash(v).lower())


class CustomerNormalizer:
    """Maps case/spacing/'Inc.' variants and typos onto the 12 canonical customer names."""

    def __init__(self, canonical=C.CUSTOMERS, cutoff: float = 0.75):
        self.canonical = list(canonical)
        self._keys = {self._key(c): c for c in self.canonical}
        self.cutoff = cutoff
        self._cache: dict[str, str | None] = {}

    @staticmethod
    def _key(s: str) -> str:
        s = _squash(s)
        s = re.sub(r"[\s,]+(inc|ltd|llc|corp|co)\.?$", "", s, flags=re.I)
        return re.sub(r"[^a-z]", "", s.lower())

    def __call__(self, v) -> str | None:
        if v is None:
            return None
        if v in self._cache:
            return self._cache[v]
        k = self._key(v)
        out = self._keys.get(k)
        if out is None and k:
            best = difflib.get_close_matches(k, list(self._keys), n=1, cutoff=self.cutoff)
            out = self._keys[best[0]] if best else None
        self._cache[v] = out
        return out


def to_num(s: pd.Series) -> pd.Series:
    """'4,400' -> 4400.0 ; '' / '-' -> NaN."""
    t = s.astype(str).str.replace(",", "", regex=False).str.strip()
    t = t.where(~t.isin(["", "-", "nan", "None", "NA", "N/A"]))
    return pd.to_numeric(t, errors="coerce")


# --------------------------------------------------------------------------------------
# Issue log
# --------------------------------------------------------------------------------------
class IssueLog:
    """Collects one record per (issue, row). Categories: Duplicate, Format, Label, Missing value,
    Missing row, Value error, Reconciliation, Reference data."""

    COLS = ["File", "Issue_Type", "Category", "Severity", "Action", "Record_ID", "Date", "SKU_ID",
            "Region", "Field", "Value_Before", "Value_After", "Rows"]

    def __init__(self):
        self.frames: list[pd.DataFrame] = []

    def add(self, file: str, issue: str, category: str, action: str, rows: pd.DataFrame | None = None,
            field: str = "", before=None, after=None, severity: str = "error", n: int | None = None):
        if rows is not None:
            if len(rows) == 0:
                return
            f = pd.DataFrame(index=rows.index)
            for c in ["Record_ID", "Date", "SKU_ID", "Region"]:
                f[c] = rows[c].astype(object).values if c in rows else None

            def _val(v):
                if v is None:
                    return ""
                if isinstance(v, pd.Series):
                    return v.reindex(rows.index).astype(str).values
                return str(v)
            f["Value_Before"] = _val(before)
            f["Value_After"] = _val(after)
            f["Rows"] = 1
        else:
            if not n:
                return
            f = pd.DataFrame([{c: None for c in ["Record_ID", "Date", "SKU_ID", "Region"]}])
            f["Value_Before"] = f"<{n} rows>"
            f["Value_After"] = ""
            f["Rows"] = int(n)
        f["File"], f["Issue_Type"], f["Category"] = file, issue, category
        f["Severity"], f["Action"], f["Field"] = severity, action, field
        self.frames.append(f.reset_index(drop=True))

    def frame(self) -> pd.DataFrame:
        if not self.frames:
            return pd.DataFrame(columns=self.COLS)
        return pd.concat(self.frames, ignore_index=True)[self.COLS]


def profile(df: pd.DataFrame, label_cols=()) -> dict:
    blank = df.isna() | df.astype(str).apply(lambda s: s.str.strip()).eq("")
    out = {"rows": int(len(df)), "columns": int(df.shape[1]),
           "blank_cells": {c: int(v) for c, v in blank.sum().items() if v}}
    out["distinct_values"] = {c: int(df[c].nunique()) for c in label_cols if c in df}
    return out


def _ref_rows(df: pd.DataFrame, date=None) -> pd.DataFrame:
    """Rows of a reference file shaped for IssueLog."""
    out = pd.DataFrame(index=df.index)
    out["Record_ID"] = df["Event_ID"] if "Event_ID" in df else None
    out["Date"] = date if date is not None else (df["Date"] if "Date" in df else None)
    out["SKU_ID"] = df["SKU_ID"] if "SKU_ID" in df else None
    out["Region"] = df["Region"] if "Region" in df else None
    return out


# --------------------------------------------------------------------------------------
# Reference files
# --------------------------------------------------------------------------------------
def load_master_raw() -> pd.DataFrame:
    return pd.read_csv(C.RAW_DIR / "sku_master.csv", dtype=str, keep_default_na=False)


def clean_master(log: IssueLog, raw: pd.DataFrame, first_sale: pd.Series | None = None,
                 last_sale: pd.Series | None = None) -> pd.DataFrame:
    F = "sku_master.csv"
    sm = raw.copy()
    sm["SKU_ID"] = sm.SKU_ID.map(norm_sku)
    for c in ["Launch_Date", "EOL_Date"]:
        sm[c] = sm[c].map(norm_period)
    sm["Replaces_SKU"] = sm.Replaces_SKU.map(lambda v: norm_sku(v) if str(v).strip() else None)
    fam = sm.SKU_ID.str[:3].map(C.FAMILY_CODES)
    bad = sm.Product_Family.ne(fam)
    log.add(F, "Product_Family contradicts SKU family code", "Reference data", "Replaced from SKU code",
            _ref_rows(sm[bad]), "Product_Family", sm.Product_Family[bad], fam[bad])
    sm["Product_Family"] = fam
    bu = fam.map(C.FAMILY_BU)
    bad = sm.Business_Unit.ne(bu)
    log.add(F, "Business_Unit contradicts transactions (each family belongs to one BU)", "Reference data",
            "Replaced with the BU used in every transaction of the family", _ref_rows(sm[bad]), "Business_Unit",
            sm.Business_Unit[bad], bu[bad])
    sm["Business_Unit"] = bu

    sm["Effective_Launch"] = sm.Launch_Date
    sm["Effective_EOL"] = sm.EOL_Date
    if first_sale is not None:
        sm["First_Sale"] = sm.SKU_ID.map(first_sale)
        sm["Last_Sale"] = sm.SKU_ID.map(last_sale)
        early = sm.First_Sale.notna() & (sm.First_Sale < sm.Launch_Date) & (sm.Launch_Date > C.HIST_START)
        log.add(F, "Transactions before master Launch_Date", "Reference data",
                "Effective launch = first transaction month (transactions kept)",
                _ref_rows(sm[early], sm.First_Sale[early]), "Launch_Date", sm.Launch_Date[early],
                sm.First_Sale[early])
        sm.loc[early, "Effective_Launch"] = sm.loc[early, "First_Sale"]
        late = sm.Last_Sale.notna() & sm.EOL_Date.notna() & (sm.Last_Sale > sm.EOL_Date)
        log.add(F, "Transactions after master EOL_Date", "Reference data", "Flagged",
                _ref_rows(sm[late], sm.Last_Sale[late]), "EOL_Date", sm.EOL_Date[late], sm.Last_Sale[late])
        planned_sold = sm.Lifecycle_Status.eq("Planned Launch") & sm.First_Sale.notna()
        log.add(F, "Planned launch already has transactions", "Reference data", "Flagged",
                _ref_rows(sm[planned_sold]))
    disc_no_eol = sm.Lifecycle_Status.eq("Discontinued") & (sm.EOL_Date.isna() | (sm.EOL_Date > C.HIST_END))
    log.add(F, "Discontinued SKU without a past EOL_Date", "Reference data", "Flagged", _ref_rows(sm[disc_no_eol]))
    eol_past = sm.Lifecycle_Status.eq("EOL Announced") & sm.EOL_Date.notna() & (sm.EOL_Date <= C.HIST_END)
    log.add(F, "EOL Announced but EOL_Date already passed", "Reference data", "Flagged", _ref_rows(sm[eol_past]))
    rep_missing = sm.Replaces_SKU.notna() & ~sm.Replaces_SKU.isin(sm.SKU_ID)
    log.add(F, "Replaces_SKU not in master", "Reference data", "Flagged", _ref_rows(sm[rep_missing]))
    sm["Powertrain_Application"] = sm.Powertrain_Application.str.strip()
    return sm


def clean_macro(log: IssueLog) -> tuple[dict, pd.DataFrame]:
    F = "macro_indicators.csv"
    m = pd.read_csv(C.RAW_DIR / "macro_indicators.csv", dtype=str, keep_default_na=False)
    before = profile(m)
    cols = [c for c in m.columns if c not in ("Date", "Year", "Month")]
    m["Date"] = m.Date.map(norm_period)
    for c in cols:
        m[c] = to_num(m[c])
    # duplicated month: keep the version consistent with its neighbours
    drop_idx = []
    scale = m[cols].std()
    for d in m.Date[m.Date.duplicated()].unique():
        rows = m.index[m.Date.eq(d)]
        nb_dates = [idx_to_ym(ym_to_idx(d) - 1), idx_to_ym(ym_to_idx(d) + 1)]
        nb = m[m.Date.isin(nb_dates)][cols].mean()
        dist = [float((((m.loc[i, cols] - nb) / scale) ** 2).sum()) for i in rows]
        keep = rows[int(np.argmin(dist))]
        for i in rows:
            if i == keep:
                continue
            drop_idx.append(i)
            changed = [c for c in cols if m.at[i, c] != m.at[keep, c]]
            log.add(F, "Duplicate month with conflicting values", "Duplicate",
                    "Kept the row consistent with neighbouring months", _ref_rows(m.loc[[i]]), ",".join(changed),
                    "; ".join(f"{c}={m.at[i, c]}" for c in changed),
                    "; ".join(f"{c}={m.at[keep, c]}" for c in changed))
    m = m.drop(index=drop_idx).sort_values("Date").reset_index(drop=True)
    # Auto_Production_YoY_Pct stored as a fraction in 2019 (-0.015 instead of -1.5)
    c = "Auto_Production_YoY_Pct"
    frac = m[c].abs().lt(0.1) & m[c].ne(0) & m.Date.lt("2020-01")
    log.add(F, f"{c} stored as a fraction, not percent", "Value error", "Multiplied by 100", _ref_rows(m[frac]), c,
            m.loc[frac, c], m.loc[frac, c] * 100)
    m.loc[frac, c] = m.loc[frac, c] * 100
    # decimal-shift errors: about 1/10 (or 10x) of both neighbours
    for c in cols:
        nb = pd.concat([m[c].shift(1), m[c].shift(-1)], axis=1).median(axis=1)
        r = m[c] / nb
        for mask, f, txt in [(r.between(0.07, 0.14) & nb.abs().gt(1), 10.0, "x0.1"),
                             (r.between(7, 14) & nb.abs().gt(1), 0.1, "x10")]:
            if mask.any():
                log.add(F, f"{c} decimal-shift error ({txt})", "Value error", "Rescaled by a power of ten",
                        _ref_rows(m[mask]), c, m.loc[mask, c], m.loc[mask, c] * f)
                m.loc[mask, c] = m.loc[mask, c] * f
    full = pd.DataFrame({"Date": month_range(C.HIST_START, C.FC_END)})
    missing_months = sorted(set(full.Date) - set(m.Date))
    if missing_months:
        log.add(F, "Missing month", "Missing row", "Interpolated", _ref_rows(pd.DataFrame({"Date": missing_months})))
    m = full.merge(m.drop(columns=["Year", "Month"]), on="Date", how="left")
    for c in cols:
        na = m[c].isna()
        log.add(F, f"Missing value in {c}", "Missing value", "Linear interpolation", _ref_rows(m[na]), c)
        m[c] = m[c].interpolate(limit_direction="both")
    m.insert(1, "Year", m.Date.str[:4].astype(int))
    m.insert(2, "Month", m.Date.str[5:].astype(int))
    m["Is_Forecast_Window"] = m.Date >= C.FC_START
    return before, m


def clean_stockouts(log: IssueLog) -> tuple[dict, pd.DataFrame]:
    F = "inventory_stockouts.csv"
    so = pd.read_csv(C.RAW_DIR / "inventory_stockouts.csv", dtype={"Date": str, "SKU_ID": str, "Region": str})
    before = profile(so)
    so["Date"] = so.Date.map(norm_period)
    so["SKU_ID"] = so.SKU_ID.map(norm_sku)
    so["Region"] = so.Region.map(norm_region)
    dup = so.duplicated(["Date", "SKU_ID", "Region"], keep="last")
    log.add(F, "Duplicate Date-SKU-Region", "Duplicate", "Dropped", _ref_rows(so[dup]))
    so = so[~dup].copy()
    lost = so.Requested_Units + so.Carried_In_Units - so.Shipped_Units - so.Backordered_Units
    bad = lost.ne(so.Lost_Units)
    log.add(F, "Lost_Units does not reconcile", "Reconciliation", "Recomputed", _ref_rows(so[bad]), "Lost_Units",
            so.Lost_Units[bad], lost[bad])
    so["Lost_Units"] = lost
    so["Fill_Rate_Pct_Reported"] = so.Fill_Rate_Pct
    denom = (so.Requested_Units + so.Carried_In_Units)
    undefined = denom.eq(0)
    log.add(F, "Fill_Rate_Pct reported although nothing was requested or carried in", "Reconciliation",
            "Fill rate set to blank (undefined); month treated as zero demand", _ref_rows(so[undefined]),
            "Fill_Rate_Pct", so.Fill_Rate_Pct[undefined], "", severity="warning")
    fr = (100 * so.Shipped_Units / denom.where(~undefined)).round(1)
    # the file's rate looks computed before units were rounded: allow half a unit of rounding either way
    tol = 100 * 0.5 / denom.where(~undefined) * (1 + fr.fillna(0) / 100) + 0.15
    bad = ~undefined & (fr - so.Fill_Rate_Pct).abs().gt(tol)
    log.add(F, "Fill_Rate_Pct does not reconcile with Shipped / (Requested + Carried_In)", "Reconciliation",
            "Recomputed from units", _ref_rows(so[bad]), "Fill_Rate_Pct", so.Fill_Rate_Pct[bad], fr[bad])
    so["Fill_Rate_Pct"] = fr
    return before, so.reset_index(drop=True)


def clean_events(log: IssueLog) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    F = "events_calendar.csv"
    ev = pd.read_csv(C.RAW_DIR / "events_calendar.csv", dtype=str, keep_default_na=False)
    before = profile(ev)
    ev["Start_Month"] = ev.Start_Date.map(norm_period)
    ev["End_Month"] = ev.End_Date.map(norm_period)
    open_ended = ev.End_Month.isna()
    log.add(F, "Open-ended event (blank End_Date)", "Missing value", "Treated as permanent from Start_Date",
            _ref_rows(ev[open_ended], ev.Start_Month[open_ended]), severity="info")
    ev["Day_Level"] = ev.Start_Date.str.len().eq(10)
    ev["Scope_Value"] = ev.Scope_Value.str.strip()
    cust, reg = [], []
    for st, sv in zip(ev.Scope_Type, ev.Scope_Value):
        if st == "Customer":
            a, b = [x.strip() for x in sv.split("|")]
            cust.append(a)
            reg.append(b)
        else:
            cust.append(None)
            reg.append(sv if st == "Region" else None)
    ev["Scope_Customer"], ev["Scope_Region"] = cust, reg
    ev["Scope_Family"] = np.where(ev.Scope_Type.eq("Product_Family"), ev.Scope_Value, None)
    ev["Scope_Channel"] = np.where(ev.Scope_Type.eq("Channel"), ev.Scope_Value, None)
    rows = []
    for e in ev.itertuples():
        if e.Day_Level:
            s = pd.Timestamp(e.Start_Date)
            en = pd.Timestamp(e.End_Date) if str(e.End_Date).strip() else s
            for d in pd.date_range(s, en, freq="D"):
                rows.append((e.Event_ID, d.strftime("%Y-%m"), 1.0 / d.days_in_month))
        else:
            end = e.End_Month if isinstance(e.End_Month, str) else C.FC_END
            for mth in month_range(e.Start_Month, min(end, C.FC_END)):
                rows.append((e.Event_ID, mth, 1.0))
    em = (pd.DataFrame(rows, columns=["Event_ID", "Date", "Share_Of_Month"])
          .groupby(["Event_ID", "Date"], as_index=False).Share_Of_Month.sum())
    em["Share_Of_Month"] = em.Share_Of_Month.clip(upper=1).round(4)
    em = em.merge(ev[["Event_ID", "Event_Type", "Scope_Type", "Scope_Value", "Scope_Customer", "Scope_Region",
                      "Scope_Family", "Scope_Channel", "Description"]], on="Event_ID")
    em["In_Forecast_Window"] = em.Date.between(C.FC_START, C.FC_END)
    return before, ev, em


# --------------------------------------------------------------------------------------
# train.csv
# --------------------------------------------------------------------------------------
LABELS = ["Date", "SKU_ID", "Region", "Sales_Channel", "Customer_Name", "Product_Family", "Business_Unit",
          "SKU_Description"]


def _rid_num(s: pd.Series) -> pd.Series:
    return s.str.extract(r"(\d+)")[0].astype(int)


def _recover_regions(df: pd.DataFrame, log: IssueLog) -> pd.DataFrame:
    """Record_IDs are issued contiguously per SKU -> Region -> month. A row with a blank Region takes
    the region of its Record_ID neighbours when they belong to the same SKU and bracket its month."""
    df = df.copy()
    rid = _rid_num(df.Record_ID)
    known = df.Region.notna()
    k = pd.DataFrame({"rid": rid[known].values, "sku": df.SKU_ID[known].values,
                      "reg": df.Region[known].values, "mi": df.mi[known].values}).sort_values("rid")
    krid, ksku, kreg, kmi = k.rid.values, k.sku.values, k.reg.values, k.mi.values
    taken = set(zip(df.Date[known], df.SKU_ID[known], df.Region[known]))
    acct = (df[known].groupby(["SKU_ID", "Customer_Name", "Sales_Channel"]).Region
            .agg(lambda s: s.iloc[0] if s.nunique() == 1 else None))
    method, fill = {}, {}
    for i in df.index[~known]:
        r, sku, mi, date = rid[i], df.at[i, "SKU_ID"], df.at[i, "mi"], df.at[i, "Date"]
        pos = np.searchsorted(krid, r)
        cands = []
        for j, side in ((pos - 1, -1), (pos, 1)):
            if 0 <= j < len(krid) and ksku[j] == sku:
                dm = mi - kmi[j]
                if (side == -1 and dm > 0) or (side == 1 and dm < 0):
                    cands.append((kreg[j], abs(dm) == abs(r - krid[j])))
        regs = {c[0] for c in cands}
        choice = None
        if len(regs) == 1:
            choice = next(iter(regs))
        elif len(regs) == 2:
            cons = [c[0] for c in cands if c[1]]
            choice = cons[0] if len(cons) == 1 else None
        if choice is not None and (date, sku, choice) in taken:
            choice = None
        how = "Record_ID sequence"
        if choice is None:
            a = acct.get((sku, df.at[i, "Customer_Name"], df.at[i, "Sales_Channel"]))
            if a is not None and (date, sku, a) not in taken:
                choice, how = a, "SKU+customer+channel account"
        if choice is not None:
            fill[i] = choice
            method[i] = how
            taken.add((date, sku, choice))
    if fill:
        df.loc[list(fill), "Region"] = pd.Series(fill)
    for how in ["Record_ID sequence", "SKU+customer+channel account"]:
        sel = [i for i in fill if method[i] == how]
        log.add("train.csv", "Region blank", "Missing value", f"Recovered from {how}", df.loc[sel], "Region", "",
                df.loc[sel, "Region"])
    unres = df.Region.isna()
    log.add("train.csv", "Region blank and not recoverable", "Missing value", "Row dropped", df[unres], "Region")
    return df[~unres]


def _series_level(df: pd.DataFrame, col: str) -> pd.Series:
    """Robust local level of positive values per SKU-region (centred 13-month median)."""
    d = df[["SKU_ID", "Region", "mi", col]].copy()
    d["v"] = d[col].where(d[col] > 0)
    d = d.sort_values(["SKU_ID", "Region", "mi"])
    lvl = d.groupby(["SKU_ID", "Region"]).v.transform(lambda s: s.rolling(13, center=True, min_periods=3).median())
    lvl = lvl.fillna(d.groupby(["SKU_ID", "Region"]).v.transform("median"))
    return lvl.reindex(df.index)


def _near_int(x: pd.Series, tol: float = 0.02) -> pd.Series:
    return (x - x.round()).abs().lt(tol)


def _close(r: pd.Series, k: float, tol: float = 0.01) -> pd.Series:
    return (r / k - 1).abs().lt(tol)


def clean_train(log: IssueLog, master: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    raw = pd.read_csv(C.RAW_DIR / "train.csv", dtype=str, keep_default_na=False)
    before = profile(raw, LABELS)
    F = "train.csv"
    df = raw.copy()

    # 1. duplicates --------------------------------------------------------------------
    exact = df.duplicated(keep="first")
    log.add(F, "Exact duplicate row (same Record_ID, values and Load_Timestamp)", "Duplicate",
            "Extra copy dropped", df[exact])
    df = df[~exact]
    df = df.sort_values(["Record_ID", "Load_Timestamp"], kind="stable")
    restated = df.duplicated("Record_ID", keep="last")
    kept_units = df.drop_duplicates("Record_ID", keep="last").set_index("Record_ID").Units_Sold
    log.add(F, "Record_ID loaded twice with different values", "Duplicate",
            "Kept the row with the latest Load_Timestamp (rule 2)", df[restated], "Units_Sold",
            df.Units_Sold[restated], df.Record_ID[restated].map(kept_units))
    df = df[~restated].copy()

    # 2. dates -------------------------------------------------------------------------
    parsed = df.Date.map(norm_period)
    nonstd = parsed.notna() & parsed.ne(df.Date.str.strip())
    log.add(F, "Non-standard Date format", "Format", "Parsed to YYYY-MM", df[nonstd], "Date", df.Date[nonstd],
            parsed[nonstd])
    unparsed = parsed.isna()
    log.add(F, "Unparseable Date", "Format", "Row dropped", df[unparsed], "Date", df.Date[unparsed])
    df, parsed = df[~unparsed].copy(), parsed[~unparsed]
    year_col = pd.to_numeric(df.Year, errors="coerce")
    load_m = pd.to_datetime(df.Load_Timestamp, errors="coerce").dt.strftime("%Y-%m")
    out_rng = (parsed < C.HIST_START) | (parsed > C.HIST_END)
    alt = year_col.astype("Int64").astype(str) + "-" + parsed.str[5:]
    alt_ok = out_rng & alt.between(C.HIST_START, C.HIST_END) & (load_m > alt)
    log.add(F, "Impossible year in Date (digits transposed, e.g. 2062 for 2026)", "Value error",
            "Year taken from Year column; confirmed by Load_Timestamp", df[alt_ok], "Date", df.Date[alt_ok],
            alt[alt_ok])
    parsed = parsed.where(~alt_ok, alt)
    still = (parsed < C.HIST_START) | (parsed > C.HIST_END)
    log.add(F, "Date outside history window", "Value error", "Row dropped", df[still], "Date", parsed[still])
    df, parsed = df[~still].copy(), parsed[~still]
    df["Date"] = parsed
    y, mth = df.Date.str[:4].astype(int), df.Date.str[5:].astype(int)
    bad_y = pd.to_numeric(df.Year, errors="coerce").ne(y)
    bad_m = pd.to_numeric(df.Month, errors="coerce").ne(mth)
    log.add(F, "Year disagrees with Date", "Reconciliation", "Recomputed from Date (rule 1)", df[bad_y], "Year",
            df.Year[bad_y], y[bad_y])
    log.add(F, "Month disagrees with Date", "Reconciliation", "Recomputed from Date (rule 1)", df[bad_m], "Month",
            df.Month[bad_m], mth[bad_m])
    df["Year"], df["Month"] = y, mth
    df["mi"] = ym_to_idx(df.Date).values
    load_m = load_m.reindex(df.index)

    # 3. labels ------------------------------------------------------------------------
    sku = df.SKU_ID.map(norm_sku)
    chg = sku.ne(df.SKU_ID)
    log.add(F, "SKU_ID format (case, separator, padding, spaces)", "Format", "Standardised to FAM-NNN", df[chg],
            "SKU_ID", df.SKU_ID[chg], sku[chg])
    df["SKU_ID"] = sku
    unknown = ~df.SKU_ID.isin(master.SKU_ID)
    log.add(F, "SKU_ID not in sku_master", "Reference data", "Row dropped", df[unknown], "SKU_ID")
    df = df[~unknown].copy()

    reg = df.Region.map(norm_region)
    chg = reg.notna() & reg.ne(df.Region)
    log.add(F, "Region label variant", "Label", "Mapped to one of 6 regions", df[chg], "Region", df.Region[chg],
            reg[chg])
    bad = reg.isna() & df.Region.str.strip().ne("")
    log.add(F, "Unknown Region label", "Label", "Treated as blank", df[bad], "Region", df.Region[bad])
    df["Region"] = reg

    ch = df.Sales_Channel.map(norm_channel)
    chg = ch.notna() & ch.ne(df.Sales_Channel)
    log.add(F, "Sales_Channel label variant", "Label", "Mapped to one of 4 channels", df[chg], "Sales_Channel",
            df.Sales_Channel[chg], ch[chg])
    df["Sales_Channel"] = ch

    cn = CustomerNormalizer()
    cust = df.Customer_Name.map(cn)
    chg = cust.notna() & cust.ne(df.Customer_Name)
    log.add(F, "Customer_Name variant (case, spacing, 'Inc.', typo)", "Label", "Matched to canonical customer",
            df[chg], "Customer_Name", df.Customer_Name[chg], cust[chg])
    df["Customer_Name"] = cust

    msm = master.set_index("SKU_ID")
    fam = df.SKU_ID.str[:3].map(C.FAMILY_CODES)
    blank = df.Product_Family.str.strip().eq("")
    log.add(F, "Product_Family blank", "Missing value", "Filled from SKU code / sku_master", df[blank],
            "Product_Family", "", fam[blank])
    wrong = ~blank & df.Product_Family.str.strip().ne(fam)
    log.add(F, "Product_Family contradicts SKU code", "Reference data", "Replaced from SKU code", df[wrong],
            "Product_Family", df.Product_Family[wrong], fam[wrong])
    df["Product_Family"] = fam
    bu = fam.map(C.FAMILY_BU)
    wrong = df.Business_Unit.str.strip().ne(bu)
    log.add(F, "Business_Unit blank or inconsistent with family", "Reference data", "Set from family", df[wrong],
            "Business_Unit", df.Business_Unit[wrong], bu[wrong])
    df["Business_Unit"] = bu
    desc = df.SKU_ID.map(msm.SKU_Description)
    blank = df.SKU_Description.str.strip().eq("")
    log.add(F, "SKU_Description blank", "Missing value", "Filled from sku_master", df[blank], "SKU_Description", "",
            desc[blank])
    wrong = ~blank & df.SKU_Description.str.strip().ne(desc)
    log.add(F, "SKU_Description contradicts sku_master", "Reference data", "Replaced from sku_master", df[wrong],
            "SKU_Description", df.SKU_Description[wrong], desc[wrong])
    df["SKU_Description"] = desc

    # 4. blank regions -----------------------------------------------------------------
    df = _recover_regions(df, log)
    dupkey = df.duplicated(["Date", "SKU_ID", "Region"], keep="last")
    log.add(F, "Several rows for one Date-SKU-Region", "Duplicate", "Kept latest load", df[dupkey])
    df = df[~dupkey].copy()
    load_m = load_m.reindex(df.index)

    # 5. numbers -----------------------------------------------------------------------
    u_txt = df.Units_Sold.str.strip()
    u = to_num(df.Units_Sold)
    p = to_num(df.Unit_Price_USD)
    r = to_num(df.Revenue_USD)
    df["Units_Raw"], df["Price_Raw"], df["Revenue_Raw"] = u_txt, df.Unit_Price_USD, df.Revenue_USD
    status = pd.Series("reported", index=df.index, dtype=object)
    comma = u_txt.str.contains(",", regex=False)
    log.add(F, "Units_Sold with thousands separator", "Format", "Parsed as a number, then checked against revenue",
            df[comma], "Units_Sold", u_txt[comma], u[comma], severity="warning")

    # list price per SKU-year: one price for all regions, x1.06 during the Jul-Dec 2022 surcharge (EV-027)
    sur = pd.Series(np.where(df.Date.between(C.SURCHARGE_START, C.SURCHARGE_END), C.SURCHARGE_FACTOR, 1.0),
                    index=df.index)
    base = (p / sur).round(2)
    pos = p > 0
    med = base.where(pos).groupby([df.SKU_ID, df.Year]).transform("median")
    plaus = pos & (base / med).between(0.97, 1.03)
    lp = (base.where(plaus).groupby([df.SKU_ID, df.Year])
          .agg(lambda s: s.dropna().mode().iloc[0] if s.notna().any() else np.nan))
    list_price = pd.Series([lp.get(k, np.nan) for k in zip(df.SKU_ID, df.Year)], index=df.index)
    if list_price.isna().any():   # SKU-year without a usable price: nearest year of the SKU, indexed
        lp_df = lp.dropna().reset_index()
        lp_df.columns = ["SKU_ID", "Year", "lp"]
        for i in df.index[list_price.isna()]:
            cand = lp_df[lp_df.SKU_ID.eq(df.at[i, "SKU_ID"])]
            if len(cand):
                j = (cand.Year - df.at[i, "Year"]).abs().idxmin()
                yrs = range(min(cand.at[j, "Year"], df.at[i, "Year"]) + 1, max(cand.at[j, "Year"], df.at[i, "Year"]) + 1)
                f = np.prod([1 + C.PRICE_INCREASE_PCT.get(yy, 3.0) / 100 for yy in yrs])
                list_price.at[i] = cand.at[j, "lp"] * (f if df.at[i, "Year"] > cand.at[j, "Year"] else 1 / f)
    exp_price = (list_price * sur).round(2)
    ratio = p / exp_price

    zero_sig = p.fillna(0).eq(0) & r.fillna(0).eq(0)
    flag = pd.Series("", index=df.index, dtype=object)
    flag[pos & _close(ratio, 100)] = "price_x100"
    flag[pos & _close(ratio, 10)] = "pack_of_10"
    flag[pos & _close(ratio, 0.89, 0.02)] = "eur"
    flag[p.eq(0) & u.gt(0)] = "zero_price"
    other = pos & flag.eq("") & ~_close(ratio, 1, 0.003)
    flag[other] = "price_other"
    for f_, issue, action in [
        ("price_x100", "Unit price recorded in cents (x100)", "Set to SKU list price"),
        ("pack_of_10", "Units recorded in packs of 10 (price x10, units /10; India Jul-Dec 2021)",
         "Units x10 (exact Shipped_Units where in stockout file); price set to list price"),
        ("eur", "Unit price in EUR, not USD (x0.89; Europe Jan-Mar 2022)", "Set to USD list price"),
        ("zero_price", "Zero unit price on a shipped row", "Set to SKU list price"),
        ("price_other", "Unit price differs from SKU list price", "Set to SKU list price"),
    ]:
        sel = flag.eq(f_)
        log.add(F, issue, "Value error", action, df[sel], "Unit_Price_USD", p[sel], exp_price[sel])

    # (a) blank / '-' units with the zero-order signature (price 0 and revenue 0/blank) -> 0
    fix0 = u.isna() & zero_sig
    log.add(F, "Units_Sold blank or '-' on a zero-order row (price 0, revenue 0)", "Missing value",
            "Set to 0 (every zero-order row in the file carries price 0)", df[fix0], "Units_Sold", u_txt[fix0], "0")
    u[fix0] = 0
    status[fix0] = "zero_order_inferred"
    # (b) sign errors
    neg = u < 0
    log.add(F, "Negative Units_Sold", "Value error", "Sign flipped (magnitude matches the series level)", df[neg],
            "Units_Sold", u[neg], -u[neg])
    u[neg] = -u[neg]
    r = r.where(~(r < 0), -r)
    status[neg] = "corrected"
    # (c) pack-of-10 unit of measure
    pk = flag.eq("pack_of_10") & u.notna()
    u[pk] = u[pk] * 10
    status[pk] = "corrected"

    df["_u"] = u
    lvl = _series_level(df, "_u").fillna(1.0)

    def closer_to_level(a: pd.Series, b: pd.Series) -> pd.Series:
        return np.abs(np.log((a + 0.5) / (lvl + 0.5))) < np.abs(np.log((b + 0.5) / (lvl + 0.5)))

    # (d) blank units recoverable from revenue
    need = u.isna() & r.gt(0)
    c1 = r / p.where(pos)
    c2 = r / exp_price
    ok1 = need & _near_int(c1) & c1.gt(0)
    ok2 = need & _near_int(c2) & c2.gt(0)
    pick1 = ok1 & (~ok2 | closer_to_level(c1.fillna(0), c2.fillna(0)))
    rec = pd.Series(np.nan, index=df.index)
    rec[pick1] = c1[pick1].round()
    rec[ok2 & ~pick1] = c2[ok2 & ~pick1].round()
    rec[flag.eq("pack_of_10") & pick1] = rec[flag.eq("pack_of_10") & pick1] * 10
    got = rec.notna()
    log.add(F, "Units_Sold blank but revenue present", "Missing value", "Units = Revenue / Unit price", df[got],
            "Units_Sold", "", rec[got])
    u[got] = rec[got]
    status[got] = "recovered_from_revenue"

    # (e) units and revenue disagree by a power of ten -> keep the side closer to the series level
    imp = r / exp_price
    imp[flag.eq("eur")] = (r / p)[flag.eq("eur")]
    imp[flag.eq("pack_of_10")] = (r / p * 10)[flag.eq("pack_of_10")]
    rr = u / imp
    pow10 = u.gt(0) & imp.gt(0) & ~got & (
        _close(rr, 10, 0.03) | _close(rr, 100, 0.03) | _close(rr, 0.1, 0.03) | _close(rr, 0.01, 0.03))
    fix_u = pow10 & closer_to_level(imp, u)
    fix_r = pow10 & ~fix_u
    log.add(F, "Units_Sold off by a power of ten (revenue consistent with list price)", "Value error",
            "Units = Revenue / Unit price", df[fix_u], "Units_Sold", u[fix_u], imp[fix_u].round())
    u[fix_u] = imp[fix_u].round()
    status[fix_u] = "corrected"
    log.add(F, "Revenue_USD off by a power of ten (units consistent with series)", "Reconciliation",
            "Revenue = Units x Unit price", df[fix_r], "Revenue_USD", r[fix_r], (u * exp_price)[fix_r].round(2))

    still_missing = u.isna()
    log.add(F, "Units_Sold blank and not recoverable", "Missing value",
            "Kept as missing (not zero, rule 3); excluded from training targets", df[still_missing], "Units_Sold",
            severity="warning")
    status[still_missing] = "missing"

    rev = (u * exp_price).round(2)
    mism = r.notna() & u.notna() & ~fix_r & ~fix_u & flag.eq("") & ((rev - r).abs() > 0.01 * rev.abs() + 0.05)
    log.add(F, "Revenue_USD != Units_Sold x Unit_Price_USD", "Reconciliation", "Revenue recomputed", df[mism],
            "Revenue_USD", r[mism], rev[mism])
    rmiss = r.isna() & u.notna()
    log.add(F, "Revenue_USD blank", "Missing value", "Revenue recomputed", df[rmiss], "Revenue_USD", "", rev[rmiss])

    df["Units_Sold"] = u
    df["Unit_Price_USD"] = exp_price
    df["List_Price_USD"] = list_price.round(2)
    df["Revenue_USD"] = rev
    df["Units_Status"] = status
    df["Price_Flag"] = flag
    df["Load_Lag_Months"] = (ym_to_idx(load_m.fillna(df.Date)) - df.mi).values
    df = df.drop(columns=["_u"])
    return df, before, raw


def build_panel(obs: pd.DataFrame, master: pd.DataFrame, so: pd.DataFrame, log: IssueLog) -> pd.DataFrame:
    """Reindex each SKU-region to every month of its active span. Months absent from the extract
    become explicit missing rows (rule 3); months listed in the stockout file are filled from it."""
    F = "train.csv"
    msm = master.set_index("SKU_ID")
    keys = obs[["SKU_ID", "Region"]].drop_duplicates().reset_index(drop=True)
    start = keys.SKU_ID.map(msm.Effective_Launch).fillna(C.HIST_START).clip(lower=C.HIST_START)
    ro = keys.Region.map(C.REGION_OPEN)
    start = np.where(ro.notna(), np.maximum(start.values.astype(str), ro.fillna("").values.astype(str)),
                     start.values)
    end = keys.SKU_ID.map(msm.Effective_EOL).fillna(C.HIST_END).clip(upper=C.HIST_END)
    keys = keys.assign(start=start, end=end.values)
    span = obs.groupby(["SKU_ID", "Region"]).Date.agg(["min", "max"]).reset_index()
    keys = keys.merge(span, on=["SKU_ID", "Region"])
    outside = keys["min"].lt(keys.start) | keys["max"].gt(keys.end)
    if outside.any():
        log.add(F, "Observed rows outside the expected SKU-region span", "Reference data",
                "Span widened to cover observed rows", n=int(outside.sum()), severity="warning")
    keys["start"] = np.minimum(keys.start.values.astype(str), keys["min"].values.astype(str))
    keys["end"] = np.maximum(keys.end.values.astype(str), keys["max"].values.astype(str))
    grid = [(k.SKU_ID, k.Region, mth) for k in keys.itertuples() for mth in month_range(k.start, k.end)]
    grid = pd.DataFrame(grid, columns=["SKU_ID", "Region", "Date"])
    h = grid.merge(obs.drop(columns=["Year", "Month", "mi"]), on=["SKU_ID", "Region", "Date"], how="left",
                   indicator=True)
    missing = h._merge.eq("left_only")
    h["Row_Status"] = np.where(missing, "missing_row", "observed")
    h = h.drop(columns="_merge")
    h["Year"], h["Month"] = h.Date.str[:4].astype(int), h.Date.str[5:].astype(int)
    h["mi"] = ym_to_idx(h.Date).values
    h = h.sort_values(["SKU_ID", "Region", "mi"]).reset_index(drop=True)
    for c in ["Customer_Name", "Sales_Channel"]:
        h[c] = h.groupby(["SKU_ID", "Region"])[c].transform(lambda s: s.ffill().bfill())
    h["Product_Family"] = h.SKU_ID.str[:3].map(C.FAMILY_CODES)
    h["Business_Unit"] = h.Product_Family.map(C.FAMILY_BU)
    h["SKU_Description"] = h.SKU_ID.map(msm.SKU_Description)
    lp = h.groupby(["SKU_ID", "Year"]).List_Price_USD.transform("median")
    h["List_Price_USD"] = h.List_Price_USD.fillna(lp)
    sur = np.where(h.Date.between(C.SURCHARGE_START, C.SURCHARGE_END), C.SURCHARGE_FACTOR, 1.0)
    h["Unit_Price_USD"] = h.Unit_Price_USD.fillna((h.List_Price_USD * sur).round(2))
    h["Units_Status"] = h.Units_Status.fillna("missing")
    h["Price_Flag"] = h.Price_Flag.fillna("")
    log.add(F, "Month missing from the extract inside a SKU-region's active span", "Missing row",
            "Added as an explicit missing row (not zero, rule 3)", h[missing], severity="warning")

    sok = so.set_index(["Date", "SKU_ID", "Region"])
    key = pd.MultiIndex.from_frame(h[["Date", "SKU_ID", "Region"]])
    listed = key.isin(sok.index)
    shipped = pd.Series(sok.Shipped_Units.reindex(key).values, index=h.index)
    fill = listed & h.Units_Sold.isna()
    log.add(F, "Missing units or row also listed in stockout file", "Missing value",
            "Units_Sold = Shipped_Units from inventory_stockouts.csv", h[fill], "Units_Sold", "", shipped[fill])
    h.loc[fill, "Units_Sold"] = shipped[fill]
    h.loc[fill & h.Row_Status.eq("missing_row"), "Row_Status"] = "filled_from_stockouts"
    h.loc[fill, "Units_Status"] = "from_stockout_file"
    diff = listed & h.Units_Sold.notna() & h.Units_Sold.ne(shipped)
    log.add(F, "Units_Sold contradicts Shipped_Units in stockout file", "Reconciliation",
            "Units_Sold = Shipped_Units (stockout file is the shipment record)", h[diff], "Units_Sold",
            h.Units_Sold[diff], shipped[diff])
    h.loc[diff, "Units_Sold"] = shipped[diff]
    h.loc[diff, "Units_Status"] = "corrected_from_stockout_file"
    h["Revenue_USD"] = (h.Units_Sold * h.Unit_Price_USD).round(2)
    orphan = ~sok.index.isin(key)
    if orphan.any():
        log.add("inventory_stockouts.csv", "Stockout row outside any SKU-region active span", "Reference data",
                "Ignored", _ref_rows(so[orphan]))
    return h


def run(verbose: bool = True) -> dict:
    t0 = time.time()
    C.ensure_dirs()
    log = IssueLog()
    sm_raw = load_master_raw()
    b_sm = profile(sm_raw)
    master0 = clean_master(IssueLog(), sm_raw)
    obs, b_train, raw = clean_train(log, master0)
    pos_obs = obs[obs.Units_Sold.fillna(0) > 0]
    master = clean_master(log, sm_raw, pos_obs.groupby("SKU_ID").Date.min(), pos_obs.groupby("SKU_ID").Date.max())
    b_so, so = clean_stockouts(log)
    h = build_panel(obs, master, so, log)
    b_m, macro = clean_macro(log)
    b_ev, ev, em = clean_events(log)

    msm = master.set_index("SKU_ID")
    after_eol = h.Date.gt(h.SKU_ID.map(msm.Effective_EOL).fillna("9999")) & h.Units_Sold.fillna(0).gt(0)
    log.add("train.csv", "Sales after EOL_Date", "Reference data", "Set to 0 (rule 5)", h[after_eol], "Units_Sold",
            h.Units_Sold[after_eol], "0")
    h.loc[after_eol, "Units_Sold"] = 0
    h["Revenue_USD"] = (h.Units_Sold * h.Unit_Price_USD).round(2)

    so = so.merge(h[["Date", "SKU_ID", "Region", "Product_Family", "Customer_Name", "Sales_Channel", "Units_Sold"]],
                  on=["Date", "SKU_ID", "Region"], how="left")
    so["Matches_History"] = so.Units_Sold.eq(so.Shipped_Units)

    issues = log.frame()
    rowflags = (issues[issues.File.eq("train.csv") & issues.Date.notna() & issues.Region.notna()]
                .groupby(["Date", "SKU_ID", "Region"]).Issue_Type.agg(lambda s: "; ".join(sorted(set(s)))))
    h = h.join(rowflags.rename("DQ_Issues"), on=["Date", "SKU_ID", "Region"])
    h["DQ_Issues"] = h.DQ_Issues.fillna("")

    cols = ["Date", "Year", "Month", "Product_Family", "Business_Unit", "SKU_ID", "SKU_Description", "Customer_Name",
            "Sales_Channel", "Region", "Units_Sold", "Unit_Price_USD", "List_Price_USD", "Revenue_USD", "Row_Status",
            "Units_Status", "Price_Flag", "DQ_Issues", "Record_ID", "Load_Timestamp", "Load_Lag_Months",
            "Units_Raw", "Price_Raw", "Revenue_Raw"]
    h = h[cols].sort_values(["SKU_ID", "Region", "Date"]).reset_index(drop=True)

    h.to_parquet(C.CLEAN_DIR / "history_clean.parquet", index=False)
    h.drop(columns=["Units_Raw", "Price_Raw", "Revenue_Raw"]).to_csv(C.CLEAN_DIR / "history_clean.csv", index=False)
    macro.to_csv(C.CLEAN_DIR / "macro_clean.csv", index=False)
    master.to_csv(C.CLEAN_DIR / "sku_master_clean.csv", index=False)
    so.to_csv(C.CLEAN_DIR / "stockouts_clean.csv", index=False)
    ev.to_csv(C.CLEAN_DIR / "events_clean.csv", index=False)
    em.to_csv(C.CLEAN_DIR / "event_months.csv", index=False)

    issues = log.frame()
    issues.to_parquet(C.DQ_DIR / "dq_issues.parquet", index=False)
    issues.to_csv(C.DQ_DIR / "dq_issues.csv", index=False)
    summary = (issues.groupby(["File", "Category", "Issue_Type", "Action", "Severity"], dropna=False).Rows.sum()
               .rename("Rows_Affected").reset_index()
               .sort_values(["File", "Rows_Affected"], ascending=[True, False]))
    summary.to_csv(C.DQ_DIR / "dq_summary.csv", index=False)

    obs_rows = h[h.Row_Status.ne("missing_row")]
    checks = {
        "one_row_per_date_sku_region": bool(not h.duplicated(["Date", "SKU_ID", "Region"]).any()),
        "dates_standard_YYYY_MM": bool(h.Date.str.fullmatch(r"\d{4}-\d{2}").all()),
        "date_range": [h.Date.min(), h.Date.max()],
        "regions_canonical": sorted(h.Region.unique().tolist()) == sorted(C.REGIONS),
        "channels_canonical": sorted(h.Sales_Channel.dropna().unique().tolist()) == sorted(C.CHANNELS),
        "customers_canonical": bool(set(h.Customer_Name.dropna().unique()) <= set(C.CUSTOMERS)),
        "skus_in_master": bool(h.SKU_ID.isin(master.SKU_ID).all()),
        "no_negative_units": bool((h.Units_Sold.fillna(0) >= 0).all()),
        "units_integer": bool((h.Units_Sold.dropna() % 1 == 0).all()),
        "revenue_reconciles": bool(((h.Revenue_USD - h.Units_Sold * h.Unit_Price_USD).abs().fillna(0) < 0.011).all()),
        "one_list_price_per_sku_year": bool(h.groupby(["SKU_ID", "Year"]).List_Price_USD.nunique().max() == 1),
        "no_sales_after_eol": bool(not (h.Date.gt(h.SKU_ID.map(msm.Effective_EOL).fillna("9999"))
                                        & h.Units_Sold.fillna(0).gt(0)).any()),
        "no_sales_before_effective_launch": bool(not (h.Date.lt(h.SKU_ID.map(msm.Effective_Launch).fillna("0000"))
                                                      & h.Units_Sold.fillna(0).gt(0)).any()),
        "stockout_shipped_matches_history": bool(so.Matches_History[so.Units_Sold.notna()].all()),
        "missing_unit_cells": int(h.Units_Sold.isna().sum()),
        "missing_rows_added": int(h.Row_Status.eq("missing_row").sum()),
        "series": int(h.groupby(["SKU_ID", "Region"]).ngroups),
    }
    after_train = profile(obs_rows.drop(columns=["Units_Raw", "Price_Raw", "Revenue_Raw"]), LABELS)
    ru, rp, rr_ = to_num(raw.Units_Sold), to_num(raw.Unit_Price_USD), to_num(raw.Revenue_USD)
    quality = {
        "revenue_reconciliation_rate_before": float(np.mean(np.isclose(rr_, ru * rp, rtol=0.01))),
        "revenue_reconciliation_rate_after": float(np.mean(np.isclose(
            obs_rows.Revenue_USD.fillna(-1), (obs_rows.Units_Sold * obs_rows.Unit_Price_USD).round(2).fillna(-1),
            rtol=1e-4))),
        "negative_units_before": int((ru < 0).sum()),
        "negative_units_after": int((h.Units_Sold < 0).sum()),
        "blank_units_before": int(raw.Units_Sold.str.strip().isin(["", "-"]).sum()),
        "blank_units_after": int(obs_rows.Units_Sold.isna().sum()),
        "duplicate_record_ids_before": int(raw.Record_ID.duplicated().sum()),
        "duplicate_record_ids_after": int(obs_rows.Record_ID.dropna().duplicated().sum()),
        "region_labels_before": int(raw.Region.nunique()), "region_labels_after": int(h.Region.nunique()),
        "channel_labels_before": int(raw.Sales_Channel.nunique()),
        "channel_labels_after": int(h.Sales_Channel.nunique()),
        "customer_labels_before": int(raw.Customer_Name.nunique()),
        "customer_labels_after": int(h.Customer_Name.nunique()),
        "sku_labels_before": int(raw.SKU_ID.nunique()), "sku_labels_after": int(h.SKU_ID.nunique()),
        "date_labels_before": int(raw.Date.nunique()), "date_labels_after": int(h.Date.nunique()),
        "rows_before": int(len(raw)), "observed_rows_after": int(len(obs_rows)), "panel_rows_after": int(len(h)),
        "record_id_gaps": int(_rid_num(raw.Record_ID).max() - _rid_num(raw.Record_ID).nunique()),
    }
    report = {
        "generated_by": "celeris.cleaning",
        "files": {
            "train.csv": {"before": b_train, "after": after_train},
            "sku_master.csv": {"before": b_sm, "after": profile(master)},
            "macro_indicators.csv": {"before": b_m, "after": profile(macro)},
            "inventory_stockouts.csv": {"before": b_so, "after": profile(so)},
            "events_calendar.csv": {"before": b_ev, "after": profile(ev)},
        },
        "quality_before_after": quality,
        "issues_by_file": summary.groupby("File").Rows_Affected.sum().astype(int).to_dict(),
        "issues_by_category": summary.groupby("Category").Rows_Affected.sum().astype(int).to_dict(),
        "issues": summary.to_dict(orient="records"),
        "checks": checks,
        "runtime_s": round(time.time() - t0, 1),
    }
    (C.DQ_DIR / "dq_report.json").write_text(json.dumps(report, indent=2, default=str))
    if verbose:
        pd.set_option("display.width", 250)
        pd.set_option("display.max_colwidth", 90)
        print(summary[["File", "Issue_Type", "Rows_Affected"]].to_string(index=False))
        print(json.dumps(checks, indent=1, default=str))
        print(json.dumps(quality, indent=1))
        print(f"cleaning done in {time.time() - t0:.0f}s")
    return {"history": h, "master": master, "macro": macro, "stockouts": so, "events": ev, "event_months": em,
            "issues": issues, "report": report}


if __name__ == "__main__":
    run()
