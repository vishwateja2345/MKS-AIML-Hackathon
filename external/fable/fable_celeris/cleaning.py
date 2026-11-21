"""Stage 1 - profiling, cleaning and reconciliation of every raw file.

Every correction is counted in an ``IssueLog`` (file, category, issue, rows, action, example) which becomes the
machine-readable data-quality report. Nothing is dropped silently.
"""
from __future__ import annotations
import difflib
import re
import numpy as np
import pandas as pd
from . import config as C

MON = {m: i + 1 for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}


class IssueLog:
    """Collects data-quality findings. ``rows`` = raw rows affected."""

    def __init__(self):
        self.items: list[dict] = []
        self.totals: dict[str, int] = {}

    def set_total(self, file: str, n: int):
        self.totals[file] = int(n)

    def add(self, file, category, issue, rows, action, example="", kind="Data error"):
        rows = int(rows)
        if rows <= 0:
            return
        tot = self.totals.get(file, 0)
        self.items.append(dict(file=file, category=category, issue=issue, rows=rows,
                               pct=round(100.0 * rows / tot, 3) if tot else None, action=action,
                               example=str(example)[:160], kind=kind))

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.items)


# ----------------------------------------------------------------------------- parsers
def parse_month(s: str) -> str | None:
    """Any of the 7 date spellings found in the ERP extract -> 'YYYY-MM'."""
    s = str(s).strip()
    m = re.fullmatch(r"(\d{4})[-/](\d{1,2})(?:[-/](\d{1,2}))?", s)
    if m:
        return f"{m.group(1)}-{int(m.group(2)):02d}"
    m = re.fullmatch(r"(\d{1,2})[-/](\d{4})", s)
    if m:
        return f"{m.group(2)}-{int(m.group(1)):02d}"
    m = re.fullmatch(r"([A-Za-z]{3})[A-Za-z]*[ \-](\d{4})", s)
    if m and m.group(1).lower() in MON:
        return f"{m.group(2)}-{MON[m.group(1).lower()]:02d}"
    return None


def norm_sku(s: str) -> str | None:
    s = str(s).strip().upper().replace("_", "-").replace(" ", "")
    m = re.fullmatch(r"([A-Z]{3})-?(\d{1,3})", s)
    return f"{m.group(1)}-{int(m.group(2)):03d}" if m else None


def _key(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def norm_region(s: str) -> str | None:
    return C.REGION_MAP.get(_key(s))


def norm_channel(s: str) -> str | None:
    return C.CHANNEL_MAP.get(_key(s))


_CUST_KEYS = {re.sub(r"[^a-z]", "", c.lower()): c for c in C.CUSTOMERS}
_CUST_CACHE: dict[str, str | None] = {}


def norm_customer(s: str) -> str | None:
    """Case / spacing / 'Inc.' suffix / single-character typos -> canonical customer name."""
    if s in _CUST_CACHE:
        return _CUST_CACHE[s]
    k = re.sub(r"\binc\.?$", "", str(s).strip().lower()).strip()
    k = re.sub(r"[^a-z]", "", k)
    if k in _CUST_KEYS:
        r = _CUST_KEYS[k]
    else:
        m = difflib.get_close_matches(k, list(_CUST_KEYS), n=1, cutoff=0.8)
        r = _CUST_KEYS[m[0]] if m else None
    _CUST_CACHE[s] = r
    return r


def to_number(s: pd.Series) -> pd.Series:
    x = s.astype(str).str.strip().str.replace(",", "", regex=False)
    return pd.to_numeric(x.where(~x.isin(["", "-", "nan", "None"])), errors="coerce")


# ----------------------------------------------------------------------------- reference files
def clean_master(raw: pd.DataFrame, log: IssueLog) -> pd.DataFrame:
    f = "sku_master.csv"
    log.set_total(f, len(raw))
    m = raw.copy()
    for c in m.columns:
        m[c] = m[c].astype(str).str.strip()
    m["SKU_ID"] = m["SKU_ID"].map(norm_sku)
    dup = m["SKU_ID"].duplicated().sum()
    log.add(f, "Duplicates", "Duplicate SKU_ID in master", dup, "Kept first")
    m = m.drop_duplicates("SKU_ID").reset_index(drop=True)
    m["fam_code"] = m["SKU_ID"].str[:3]
    # each family belongs to exactly one business unit -> majority vote per family
    bu = m.groupby("Product_Family")["Business_Unit"].agg(lambda s: s.value_counts().index[0])
    bad = m["Business_Unit"] != m["Product_Family"].map(bu)
    log.add(f, "Reference conflict", "Business_Unit contradicts the family's unit (one family = one BU)", bad.sum(),
            "Set to the family's business unit", ", ".join(m.loc[bad, "SKU_ID"].head(5)), kind="Master data")
    m.loc[bad, "Business_Unit"] = m.loc[bad, "Product_Family"].map(bu)
    m["Launch_Date"] = m["Launch_Date"].map(parse_month)
    m["EOL_Date"] = m["EOL_Date"].map(lambda s: parse_month(s) if s not in ("", "nan") else None)
    m["Replaces_SKU"] = m["Replaces_SKU"].map(lambda s: norm_sku(s) if s not in ("", "nan") else None)
    size_bad = ~m.apply(lambda r: str(r["SKU_Description"]).startswith(str(r["Size_Class"])), axis=1)
    log.add(f, "Reference conflict", "Size_Class not reflected in SKU_Description", size_bad.sum(), "Flagged only",
            ", ".join(m.loc[size_bad, "SKU_ID"].head(5)), kind="Master data")
    st_bad = ((m["Lifecycle_Status"] == "Discontinued") & m["EOL_Date"].isna()) | \
             ((m["Lifecycle_Status"] == "Active") & m["EOL_Date"].notna())
    log.add(f, "Reference conflict", "Lifecycle_Status inconsistent with EOL_Date", st_bad.sum(), "Flagged only",
            ", ".join(m.loc[st_bad, "SKU_ID"].head(5)), kind="Master data")
    return m


def clean_macro(raw: pd.DataFrame, log: IssueLog) -> pd.DataFrame:
    f = "macro_indicators.csv"
    log.set_total(f, len(raw))
    m = raw.copy()
    m["Date"] = m["Date"].map(parse_month)
    for c in C.MACRO_COLS:
        m[c] = to_number(m[c])
    dup = m["Date"].duplicated(keep=False)
    log.add(f, "Duplicates", "Month listed twice with different values", dup.sum(),
            "Kept the later (revised) row - it is the one consistent with neighbouring months",
            ", ".join(sorted(set(m.loc[dup, "Date"]))))
    m = m.drop_duplicates("Date", keep="last").sort_values("Date").reset_index(drop=True)
    full = pd.DataFrame({"Date": C.MONTHS})
    miss_rows = len(full) - full["Date"].isin(m["Date"]).sum()
    log.add(f, "Missing rows", "Months missing from the indicator file", miss_rows, "Row added and interpolated")
    m = full.merge(m, on="Date", how="left")
    m["Year"] = m["Date"].str[:4].astype(int)
    m["Month"] = m["Date"].str[5:].astype(int)
    # unit error: year-over-year growth stored as a fraction instead of percent (whole calendar years)
    col = "Auto_Production_YoY_Pct"
    frac_years = [y for y, g in m.groupby("Year") if g[col].notna().any() and g[col].abs().max() < 0.2
                  and m[col].abs().median() > 1]
    mask = m["Year"].isin(frac_years)
    log.add(f, "Unit error", f"{col} stored as a fraction, not percent", mask.sum(), "Multiplied by 100",
            f"years {frac_years}")
    m.loc[mask, col] = m.loc[mask, col] * 100
    # decimal slips: value 10x away from both neighbours
    for c in C.MACRO_COLS:
        if c == col:
            continue
        v = m[c]
        nb = pd.concat([v.shift(1), v.shift(-1)], axis=1).mean(axis=1)
        slip = v.notna() & nb.notna() & ((v / nb < 0.2) | (v / nb > 5))
        for i in m.index[slip]:
            fixed = v[i] * 10 if v[i] / nb[i] < 0.2 else v[i] / 10
            log.add(f, "Value error", f"{c}: decimal-point slip", 1, f"{v[i]} -> {round(fixed, 2)}", m.loc[i, "Date"])
            m.loc[i, c] = round(fixed, 2)
    for c in C.MACRO_COLS:
        na = m[c].isna()
        log.add(f, "Missing values", f"{c}: blank", na.sum(), "Linear interpolation between neighbouring months",
                ", ".join(m.loc[na, "Date"].head(4)))
        m[c] = m[c].interpolate(limit_direction="both")
    # suspected re-basing: single-month move far outside the indicator's normal monthly change (flag only)
    for c in ["Raw_Material_Cost_Index"]:
        d = np.log(m[c]).diff()
        z = (d - d.median()).abs() / (1.4826 * (d - d.median()).abs().median())
        brk = m.index[(z > 6) & (d.abs() > 0.12)]
        for i in brk:
            log.add(f, "Suspected break", f"{c}: {round(100 * (np.exp(d[i]) - 1), 1)}% jump in one month "
                    "(possible re-basing)", 1, "Flagged, left unchanged; indicator not used as a model driver",
                    m.loc[i, "Date"], kind="Real event")
    return m[["Date", "Year", "Month"] + C.MACRO_COLS]


def clean_events(raw: pd.DataFrame, log: IssueLog) -> pd.DataFrame:
    f = "events_calendar.csv"
    log.set_total(f, len(raw))
    e = raw.copy()
    for c in e.columns:
        e[c] = e[c].astype(str).str.strip().replace({"nan": ""})
    mixed = e["Start_Date"].str.len().ne(7).sum()
    log.add(f, "Date formats", "Mixed month / day precision in Start_Date and End_Date", mixed,
            "Parsed to exact day ranges; month share of each event computed")
    open_end = (e["End_Date"] == "").sum()
    log.add(f, "Missing values", "Open-ended event (blank End_Date)", open_end, "Treated as permanent",
            ", ".join(e.loc[e["End_Date"] == "", "Event_ID"]), kind="Real event")

    def day(s, end=False):
        if not s:
            return pd.NaT
        if len(s) == 7:
            p = pd.Period(s, freq="M")
            return p.end_time.normalize() if end else p.start_time
        return pd.Timestamp(s)

    e["start"] = e["Start_Date"].map(lambda s: day(s))
    e["end"] = e["End_Date"].map(lambda s: day(s, True))
    e["start_month"] = e["start"].dt.strftime("%Y-%m")
    e["end_month"] = e["end"].dt.strftime("%Y-%m").where(e["end"].notna(), "")
    e["day_precision"] = e["Start_Date"].str.len() > 7
    return e


def holiday_share(events: pd.DataFrame, region: str, keyword: str) -> np.ndarray:
    """Share of each month's holiday days (e.g. Lunar New Year, Ramadan) - a moving-holiday regressor.
    Returns an array over all 113 months with the fraction of the holiday's days that fall in that month."""
    out = np.zeros(C.T_ALL)
    ev = events[(events["Scope_Value"] == region) & events["Description"].str.contains(keyword, case=False)]
    for r in ev.itertuples():
        days = pd.date_range(r.start, r.end, freq="D")
        for ym, n in pd.Series(days.strftime("%Y-%m")).value_counts().items():
            t = C.ym_to_t(ym)
            if 0 <= t < C.T_ALL:
                out[t] += n / len(days)
    return out


def clean_stockouts(raw: pd.DataFrame, log: IssueLog) -> pd.DataFrame:
    f = "inventory_stockouts.csv"
    log.set_total(f, len(raw))
    s = raw.copy()
    s["Date"] = s["Date"].map(parse_month)
    s["SKU_ID"] = s["SKU_ID"].map(norm_sku)
    s["Region"] = s["Region"].map(norm_region)
    num = ["Requested_Units", "Carried_In_Units", "Shipped_Units", "Backordered_Units", "Lost_Units",
           "Fill_Rate_Pct", "Stockout_Days"]
    for c in num:
        s[c] = to_number(s[c])
    dup = s.duplicated(["Date", "SKU_ID", "Region"]).sum()
    log.add(f, "Duplicates", "Duplicate Date-SKU-Region", dup, "Kept first")
    s = s.drop_duplicates(["Date", "SKU_ID", "Region"]).reset_index(drop=True)
    ident = (s["Requested_Units"] + s["Carried_In_Units"] - s["Shipped_Units"] - s["Backordered_Units"]
             - s["Lost_Units"]).abs() > 0
    log.add(f, "Reconciliation", "Lost != Requested + Carried_In - Shipped - Backordered", ident.sum(), "Lost recomputed")
    s["Lost_Units"] = s["Requested_Units"] + s["Carried_In_Units"] - s["Shipped_Units"] - s["Backordered_Units"]
    den = s["Requested_Units"] + s["Carried_In_Units"]
    calc = np.where(den > 0, 100 * s["Shipped_Units"] / den.replace(0, np.nan), np.nan)
    off = (np.abs(calc - s["Fill_Rate_Pct"]) > 0.11) & (den > 0)
    log.add(f, "Reconciliation", "Fill_Rate_Pct differs from Shipped / (Requested + Carried_In) (rounded units)",
            off.sum(), "Recomputed from the unit columns", f"max gap {np.nanmax(np.abs(calc - s['Fill_Rate_Pct'])):.1f} pts")
    zero = (den == 0)
    log.add(f, "Reconciliation", "Stockout month with zero requested units (no order was due)", zero.sum(),
            "Kept; no demand correction needed", kind="Real event")
    s["Fill_Rate_Reported"] = s["Fill_Rate_Pct"]
    s["Fill_Rate_Pct"] = np.round(calc, 1)
    return s


# ----------------------------------------------------------------------------- transactions
def clean_train(raw: pd.DataFrame, master: pd.DataFrame, events: pd.DataFrame, log: IssueLog):
    """Returns (clean rows - one per Date-SKU-Region, row-level audit frame of value corrections)."""
    f = "train.csv"
    log.set_total(f, len(raw))
    d = raw.copy()
    n0 = len(d)
    for c in d.columns:
        d[c] = d[c].astype(str).replace({"nan": ""})
    pad = sum(int((d[c] != d[c].str.strip()).sum()) for c in d.columns)
    padded_rows = np.zeros(n0, bool)
    for c in d.columns:
        padded_rows |= (d[c] != d[c].str.strip()).values
    log.add(f, "Labels", "Leading / trailing whitespace in key columns", padded_rows.sum(), "Trimmed", f"{pad} cells")
    for c in d.columns:
        d[c] = d[c].str.strip()
    d["row"] = np.arange(n0)

    # ---- dates
    d["ym"] = d["Date"].map(parse_month)
    nonstd = ~d["Date"].str.fullmatch(r"\d{4}-\d{2}")
    log.add(f, "Date formats", "Date not in YYYY-MM (6 other spellings: 2019/01, Jan 2019, Jan-2019, 01/2019, "
            "01-2019, 2019-01-01)", nonstd.sum(), "Parsed to YYYY-MM", d.loc[nonstd, "Date"].iloc[0] if nonstd.any() else "")
    log.add(f, "Date formats", "Unparseable Date", d["ym"].isna().sum(), "Recovered from Load_Timestamp")
    d["lt"] = pd.to_datetime(d["Load_Timestamp"], errors="coerce")
    load_ym = (d["lt"].dt.to_period("M") - 1).astype(str)      # rows are loaded the month after delivery
    bad_date = d["ym"].isna() | (d["ym"] > C.HIST_END) | (d["ym"] < C.HIST_START)
    log.add(f, "Value error", "Impossible delivery month (outside 2019-01..2026-10, e.g. year 2062 for 2026)",
            bad_date.sum(), "Rebuilt from Load_Timestamp (load month - 1), which agrees with the Year column",
            d.loc[bad_date, "Date"].iloc[0] if bad_date.any() else "")
    d.loc[bad_date, "ym"] = load_ym[bad_date]
    y_bad = d["Year"] != d["ym"].str[:4]
    m_bad = pd.to_numeric(d["Month"], errors="coerce") != d["ym"].str[5:].astype(int)
    log.add(f, "Reconciliation", "Year / Month columns disagree with Date (Month holds the load month)",
            (y_bad | m_bad).sum(), "Recomputed from Date (business rule 1)")
    d["Year"] = d["ym"].str[:4].astype(int)
    d["Month"] = d["ym"].str[5:].astype(int)

    # ---- identifiers and labels
    sku = d["SKU_ID"].map(norm_sku)
    log.add(f, "Labels", "SKU_ID format variants (lower case, missing dash, underscore, unpadded number)",
            (sku != d["SKU_ID"]).sum(), "Normalised to FAM-NNN", d.loc[sku != d["SKU_ID"], "SKU_ID"].iloc[0])
    d["SKU_ID"] = sku
    unknown = ~d["SKU_ID"].isin(master["SKU_ID"])
    log.add(f, "Reference conflict", "SKU_ID not in sku_master", unknown.sum(), "Row dropped")
    d = d[~unknown].copy()
    reg = d["Region"].map(norm_region)
    blank_reg = d["Region"] == ""
    log.add(f, "Labels", "Region label variants (APAC, EU, LATAM, MEA, case, hyphens) - "
            f"{d.loc[~blank_reg, 'Region'].nunique()} spellings for 6 regions", ((reg != d["Region"]) & ~blank_reg).sum(),
            "Mapped to the 6 canonical regions", "'LatAm' -> Latin America")
    d["Region"] = reg
    ch = d["Sales_Channel"].map(norm_channel)
    log.add(f, "Labels", f"Sales_Channel variants - {d['Sales_Channel'].nunique()} spellings for 4 channels",
            (ch != d["Sales_Channel"]).sum(), "Mapped to the 4 canonical channels", "'T1 Distributor' -> Tier-1 Distributor")
    d["Sales_Channel"] = ch
    cu = d["Customer_Name"].map(norm_customer)
    log.add(f, "Labels", f"Customer_Name variants - {d['Customer_Name'].nunique()} spellings for 12 customers "
            "(typos, case, double spaces, 'Inc.')", (cu != d["Customer_Name"]).sum(),
            "Fuzzy-matched to the canonical customer", "'Orion Drveline' -> Orion Driveline")
    d["Customer_Name"] = cu

    # ---- numbers
    raw_units = d["Units_Sold"].copy()
    comma = raw_units.str.contains(",")
    dash = raw_units == "-"
    blank_u = raw_units == ""
    log.add(f, "Number formats", "Units_Sold with thousands separator", comma.sum(), "Parsed as number", "'2,440'")
    log.add(f, "Number formats", "Units_Sold written as '-'", dash.sum(), "Read as 0 (price and revenue are 0)")
    d["units"] = to_number(raw_units)
    d.loc[dash, "units"] = 0.0
    d["price"] = to_number(d["Unit_Price_USD"])
    d["rev"] = to_number(d["Revenue_USD"])
    d["units_raw"], d["price_raw"], d["rev_raw"] = d["units"], d["price"], d["rev"]

    # ---- de-duplicate (business rule 2: latest Load_Timestamp wins)
    d = d.sort_values(["Record_ID", "lt", "row"], kind="stable")
    grp = d.groupby("Record_ID")
    is_dup = grp["row"].transform("size") > 1
    revised = (grp["units"].transform("nunique") > 1) | (grp["rev"].transform("nunique") > 1)
    keep = ~d.duplicated("Record_ID", keep="last")
    log.add(f, "Duplicates", "Repeated Record_ID (row loaded twice)", (is_dup & ~keep).sum(),
            "Kept the row with the latest Load_Timestamp", f"{int((revised & keep & is_dup).sum())} of them revise the quantity")
    d["was_revised"] = (revised & is_dup).values
    d = d[keep].copy()

    # ---- blank descriptive columns from master
    mm = master.set_index("SKU_ID")
    for col in ["Product_Family", "SKU_Description", "Business_Unit"]:
        ref = d["SKU_ID"].map(mm[col])
        blank = d[col] == ""
        log.add(f, "Missing values", f"{col} blank", blank.sum(), "Filled from sku_master")
        conflict = (~blank) & (d[col] != ref)
        log.add(f, "Reference conflict", f"{col} differs from sku_master", conflict.sum(),
                "Aligned to the cleaned master", kind="Master data")
        d[col] = ref

    # ---- blank Region: recover from the ERP line numbering (each SKU-region series is one contiguous
    #      block of Record_IDs, one per month) and from the customer / channel of the series
    d["rid"] = d["Record_ID"].str.extract(r"(\d+)$")[0].astype(int)
    d = d.sort_values("rid").reset_index(drop=True)
    d["t"] = d["ym"].map(C.ym_to_t)
    null_reg = d["Region"].isna()
    if null_reg.any():
        prev, nxt = d["Region"].ffill(), d["Region"].bfill()
        sku_prev, sku_next = d["SKU_ID"].shift(1), d["SKU_ID"].shift(-1)
        ok = null_reg & (prev == nxt) & (sku_prev == d["SKU_ID"]) & (sku_next == d["SKU_ID"])
        d.loc[ok, "Region"] = prev[ok]
        left = d["Region"].isna()
        if left.any():
            known = d[~left]
            sig = known.groupby(["SKU_ID", "Region"]).agg(cust=("Customer_Name", lambda s: set(s)),
                                                          ch=("Sales_Channel", "first"),
                                                          months=("t", lambda s: set(s))).reset_index()
            for i in d.index[left]:
                r = d.loc[i]
                cand = sig[(sig["SKU_ID"] == r["SKU_ID"]) & (sig["ch"] == r["Sales_Channel"])
                           & sig["cust"].map(lambda s: r["Customer_Name"] in s)
                           & ~sig["months"].map(lambda s: r["t"] in s)]
                if len(cand) == 1:
                    d.loc[i, "Region"] = cand["Region"].iloc[0]
                elif prev[i] == nxt[i]:
                    d.loc[i, "Region"] = prev[i]
        still = d["Region"].isna()
        log.add(f, "Missing values", "Region blank", null_reg.sum(),
                "Recovered from the Record_ID sequence of the SKU-region series and its customer / channel",
                f"{int(still.sum())} could not be recovered and were dropped")
        d = d[~still].copy()

    # ---- list price per SKU and year (rule 4: one USD price per SKU, changes on 1 January, +6% surcharge 2022-H2)
    sur_a, sur_b = C.SURCHARGE["start"], C.SURCHARGE["end"]
    in_sur = d["ym"].between(sur_a, sur_b)
    okp = (d["units"] > 0) & (d["price"] > 0)
    mode = lambda s: s.round(2).mode().iloc[0]
    lp = d[okp & ~in_sur].groupby(["SKU_ID", "Year"])["price"].agg(mode)
    # SKUs launched inside the surcharge window only have surcharged prices that year: list = invoice / 1.06
    lp_sur = (d[okp & in_sur].groupby(["SKU_ID", "Year"])["price"].agg(mode) / C.SURCHARGE["factor"]).round(2)
    lp = lp.combine_first(lp_sur).rename("list_price")
    d = d.join(lp, on=["SKU_ID", "Year"])
    # SKU-years with no clean observation: carry the neighbouring year using the announced increase
    if d["list_price"].isna().any():
        lpw = lp.unstack()
        lpw = lpw.reindex(columns=range(2019, 2027))
        lpw = lpw.interpolate(axis=1, limit_direction="both")
        fill = d["list_price"].isna()
        d.loc[fill, "list_price"] = [lpw.loc[s, y] if s in lpw.index else np.nan
                                     for s, y in zip(d.loc[fill, "SKU_ID"], d.loc[fill, "Year"])]
    d["exp_price"] = np.where(in_sur, (d["list_price"] * C.SURCHARGE["factor"]).round(2), d["list_price"])
    pe = d["price"] / d["exp_price"]
    med = d[d["units"] > 0].groupby(["SKU_ID", "Region"])["units"].median().rename("series_med")
    d = d.join(med, on=["SKU_ID", "Region"])
    d["fix"] = ""

    def mark(mask, code):
        d.loc[mask, "fix"] = np.where(d.loc[mask, "fix"] == "", code, d.loc[mask, "fix"] + "|" + code)

    # price in cents (x100)
    m_c = (pe > 50) & (pe < 150)
    log.add(f, "Unit error", "Unit price 100x the list price (cents instead of USD); revenue confirms the USD price",
            m_c.sum(), "Price / 100", f"{d.loc[m_c, 'Record_ID'].iloc[0]}" if m_c.any() else "")
    mark(m_c, "PRICE_X100")
    d.loc[m_c, "price"] = d.loc[m_c, "exp_price"]
    # pack-of-10 unit of measure: price x10, units /10, revenue consistent
    m_p = (pe > 9) & (pe < 11) & (d["units"] > 0)
    if m_p.any():
        g = d[m_p].groupby("Region").size()
        ex = f"{g.idxmax()} {d.loc[m_p, 'ym'].min()}..{d.loc[m_p, 'ym'].max()}"
    else:
        ex = ""
    log.add(f, "Unit error", "Quantity in packs of 10 (price 10x list, units 1/10, revenue reconciles)", m_p.sum(),
            "Units x 10, price / 10 (stockout file gives the exact units where available)", ex)
    mark(m_p, "PACK_OF_10")
    d.loc[m_p, "units"] = d.loc[m_p, "units"] * 10
    d.loc[m_p, "price"] = d.loc[m_p, "exp_price"]
    # local currency: EUR prices booked in the USD column
    pe = d["price"] / d["exp_price"]
    m_e = (pe > 0.87) & (pe < 0.91) & (d["units"].fillna(0) != 0)
    if m_e.any():
        ex = f"{d.loc[m_e, 'Region'].mode().iloc[0]} {d.loc[m_e, 'ym'].min()}..{d.loc[m_e, 'ym'].max()}, ratio {pe[m_e].median():.3f}"
    log.add(f, "Currency error", "Price and revenue booked in EUR (0.89 x the USD list price)", m_e.sum(),
            "Converted to USD at the list price", ex if m_e.any() else "")
    mark(m_e, "CURRENCY_EUR")
    d.loc[m_e, "price"] = d.loc[m_e, "exp_price"]
    d.loc[m_e, "rev"] = np.nan                                   # recomputed below from units x USD price
    # zero / missing price on a real sale
    m_z = (d["units"].fillna(0) != 0) & ~(d["price"] > 0)
    log.add(f, "Missing values", "Unit price 0 on a row with units sold", m_z.sum(), "List price restored")
    mark(m_z, "PRICE_MISSING")
    d.loc[m_z, "price"] = d.loc[m_z, "exp_price"]
    d.loc[m_z, "rev"] = np.nan
    # any other deviation from list price
    pe = d["price"] / d["exp_price"]
    m_o = (d["price"] > 0) & ((pe - 1).abs() > 0.005)
    log.add(f, "Reconciliation", "Unit price differs from the SKU list price for the month", m_o.sum(),
            "Set to list price", f"ratios {np.round(pe[m_o].head(3).values, 3).tolist()}" if m_o.any() else "")
    mark(m_o, "PRICE_OFF_LIST")
    d.loc[m_o, "price"] = d.loc[m_o, "exp_price"]

    # ---- units
    neg = d["units"] < 0
    log.add(f, "Value error", "Negative Units_Sold (sign error: same size as a normal order, not a return)",
            neg.sum(), "Absolute value", f"{d.loc[neg, 'Record_ID'].iloc[0]}" if neg.any() else "")
    mark(neg, "NEGATIVE_UNITS")
    d.loc[neg, "units"] = d.loc[neg, "units"].abs()
    d.loc[neg & (d["rev"] < 0), "rev"] = d.loc[neg & (d["rev"] < 0), "rev"].abs()
    implied = d["rev"] / d["price"]                              # units implied by revenue at the validated price
    near_int = (implied - implied.round()).abs() < 0.02
    rr = d["rev"] / (d["units"] * d["price"])
    mism = d["units"].notna() & (d["units"] > 0) & d["rev"].notna() & ((rr - 1).abs() > 0.002)
    # which side is wrong? the one further (in log terms) from the series' normal order size
    closer_implied = (np.log((implied.clip(lower=0.5)) / d["series_med"]).abs()
                      < np.log(d["units"].clip(lower=0.5) / d["series_med"]).abs())
    for k in (10, 100):
        m_k = mism & near_int & ((rr * k - 1).abs() < 0.01) & closer_implied
        log.add(f, "Unit error", f"Units_Sold {k}x too large (units x price = {k} x revenue; revenue matches a normal order)",
                m_k.sum(), "Units = revenue / price", f"{d.loc[m_k, 'Record_ID'].iloc[0]}" if m_k.any() else "")
        mark(m_k, f"UNITS_X{k}")
        d.loc[m_k, "units"] = implied[m_k].round()
    rr = d["rev"] / (d["units"] * d["price"])
    mism = d["units"].notna() & (d["units"] > 0) & d["rev"].notna() & ((rr - 1).abs() > 0.002)
    m_r10 = mism & (((rr / 10 - 1).abs() < 0.01) | ((rr / 100 - 1).abs() < 0.01))
    log.add(f, "Reconciliation", "Revenue 10x units x price (units match a normal order)", m_r10.sum(),
            "Revenue recomputed", f"{d.loc[m_r10, 'Record_ID'].iloc[0]}" if m_r10.any() else "")
    mark(m_r10, "REVENUE_X10")
    m_ro = mism & ~m_r10
    log.add(f, "Reconciliation", "Revenue does not equal units x price (other mismatches)", m_ro.sum(),
            "Revenue recomputed from units x list price", f"ratio range {rr[m_ro].min():.2f}..{rr[m_ro].max():.2f}" if m_ro.any() else "")
    mark(m_ro, "REVENUE_MISMATCH")
    # blank units
    b = d["units"].isna()
    b_rev = b & (d["price"] > 0) & d["rev"].notna() & near_int
    log.add(f, "Missing values", "Units_Sold blank, revenue and price present", b_rev.sum(), "Units = revenue / price")
    mark(b_rev, "UNITS_FROM_REVENUE")
    d.loc[b_rev, "units"] = implied[b_rev].round()
    b0 = b & ~b_rev & ~(d["price_raw"] > 0) & (d["rev_raw"].fillna(0) == 0)
    log.add(f, "Missing values", "Units_Sold blank on a no-order row (price 0, revenue 0 or blank)", b0.sum(), "Read as 0")
    mark(b0, "BLANK_ZERO_ROW")
    d.loc[b0, "units"] = 0.0
    b_lost = d["units"].isna()
    if b_lost.any():
        g = d[b_lost].groupby(["Region", "ym"]).size().sort_values(ascending=False)
        ex = "; ".join(f"{r} {m}: {n}" for (r, m), n in g.head(3).items())
    log.add(f, "Missing values", "Units_Sold and revenue both blank (quantity not recoverable - e.g. ERP migration "
            "in Latin America 2023-03..05)", b_lost.sum(),
            "Kept as missing (not zero); imputed by the demand model and flagged", ex if b_lost.any() else "")
    mark(b_lost, "UNITS_MISSING")
    blank_rev = d["rev_raw"].isna() & d["units"].notna()
    log.add(f, "Missing values", "Revenue blank", blank_rev.sum(), "Recomputed as units x price")
    zero_price = (d["units"] == 0) & ~(d["price"] > 0)
    d.loc[zero_price, "price"] = d.loc[zero_price, "exp_price"]
    d.loc[d["units"].isna(), "price"] = d.loc[d["units"].isna(), "exp_price"]
    d["rev"] = (d["units"] * d["price"]).round(2)

    # ---- one row per Date-SKU-Region
    key = ["ym", "SKU_ID", "Region"]
    kd = d.duplicated(key, keep=False)
    log.add(f, "Duplicates", "More than one Record_ID for the same Date-SKU-Region", kd.sum(), "Kept the latest load")
    d = d.sort_values(key + ["lt"]).drop_duplicates(key, keep="last")

    # ---- lifecycle rules vs transactions
    ms = master.set_index("SKU_ID")
    d["launch"] = d["SKU_ID"].map(ms["Launch_Date"])
    d["eol"] = d["SKU_ID"].map(ms["EOL_Date"])
    pre = (d["ym"] < d["launch"]) & (d["units"] > 0)
    post = d["eol"].notna() & (d["ym"] > d["eol"].fillna("9999-12")) & (d["units"] > 0)
    log.add(f, "Reference conflict", "Sales before the master Launch_Date (transactions show a normal launch ramp)",
            pre.sum(), "Transactions trusted; Launch_Date corrected in the cleaned master",
            ", ".join(sorted(set(d.loc[pre, "SKU_ID"]))[:5]), kind="Master data")
    log.add(f, "Reference conflict", "Sales after the master EOL_Date", post.sum(), "Flagged",
            ", ".join(sorted(set(d.loc[post, "SKU_ID"]))[:5]), kind="Master data")
    d["pre_launch_sale"] = pre.values

    # ---- missing rows inside a series' life (a missing row is not a zero - rule 3)
    span = d.groupby(["SKU_ID", "Region"])["t"].agg(["min", "max", "size"])
    gaps = int((span["max"] - span["min"] + 1 - span["size"]).sum())
    log.add(f, "Missing rows", "Months with no row inside the life of a SKU-region series", gaps,
            "Kept as missing (not zero) in the demand panel; imputed by the demand model and flagged",
            f"{int((span['max'] - span['min'] + 1 - span['size'] > 0).sum())} series affected")

    out = d.drop(columns=["Date", "Units_Sold", "Unit_Price_USD", "Revenue_USD"]).rename(
        columns={"ym": "Date", "units": "Units_Sold", "price": "Unit_Price_USD", "rev": "Revenue_USD"})
    cols = ["Record_ID", "Date", "Year", "Month", "Product_Family", "Business_Unit", "SKU_ID", "SKU_Description",
            "Customer_Name", "Sales_Channel", "Region", "Units_Sold", "Unit_Price_USD", "Revenue_USD",
            "Load_Timestamp", "fix", "was_revised", "units_raw", "price_raw", "rev_raw", "list_price", "t"]
    out = out[cols].sort_values(["SKU_ID", "Region", "Date"]).reset_index(drop=True)
    log.add(f, "Summary", "Rows whose quantity, price or revenue was corrected", (out["fix"] != "").sum(),
            "See anomaly register for the row-level list", kind="Summary")
    return out


def fix_master_launch(master: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Transactions beat reference data: if a SKU sold before its master launch date, move the launch date."""
    m = master.copy()
    first = train[train["Units_Sold"] > 0].groupby("SKU_ID")["Date"].min()
    m["Launch_Date_Master"] = m["Launch_Date"]
    f = m["SKU_ID"].map(first)
    fix = f.notna() & (f < m["Launch_Date"])
    m.loc[fix, "Launch_Date"] = f[fix]
    m["launch_corrected"] = fix
    return m


def list_prices(train: pd.DataFrame, master: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """List price per SKU for calendar years 2019..2028 (future years from the announced increases)."""
    lp = train.groupby(["SKU_ID", "Year"])["list_price"].first().unstack().reindex(columns=range(2019, 2029))
    lp = lp.reindex(master["SKU_ID"])
    inc = {}
    for r in events[events["Event_Type"] == "Price Change"].itertuples():
        m = re.search(r"about ([\d.]+)%", r.Description)
        if m and "Annual" in r.Description:
            inc[int(r.start_month[:4])] = float(m.group(1)) / 100
    fam_med = lp.groupby(lp.index.str[:3]).transform("median")
    for y in range(2020, 2029):
        prev = lp[y - 1] * (1 + inc.get(y, 0.04))
        launched = master.set_index("SKU_ID")["Launch_Date"].str[:4].astype(int) <= y
        lp[y] = lp[y].where(lp[y].notna(), prev.where(launched))
    # SKUs with no price history at all (planned launches): family median price of the launch year
    for y in range(2019, 2029):
        launched = master.set_index("SKU_ID")["Launch_Date"].str[:4].astype(int) <= y
        need = lp[y].isna() & launched
        lp.loc[need, y] = fam_med.loc[need, min(y, 2026)] * np.prod([1 + inc.get(k, 0.04) for k in range(2027, y + 1)])
    return lp.round(2)
