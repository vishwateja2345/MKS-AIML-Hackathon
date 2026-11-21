"""Stage 3 - demand drivers (Workstream 3).

Answers, from the cleaned and unconstrained history:
  * which macro indicator leads which product family, and at what lag (Advanced),
  * whether that lag structure is stable over time (Expert),
  * how sensitive each family is to its leading indicators (feeds the dashboard's what-if view),
  * seasonality and holiday zero rates by region and family,
  * the shift to electric vehicles (Expert),
  * the measured effect of every event in the calendar.

Method (avoids composition artefacts):
  * Fixed-composition panels: only series active in every month of the window, outside Middle East &
    Africa (opened 2022-01, its ramp-up is not macro driven), using the training target (unconstrained demand
    with one-off spikes capped).
  * COVID months (2020-02..2020-09) are excluded from every fit; for Electrical Assemblies the chip-shortage
    window (2021-03..2022-12) is excluded too, because shipments were supply constrained.
  * Target: log family demand. Month-of-year dummies and a linear trend are partialled out of both the target
    and the indicator (Frisch-Waugh), so Corr is the partial correlation of demand with the indicator measured
    L months earlier, net of seasonality and trend.

Outputs (outputs/drivers/)
  macro_leadlag.csv       Product_Family, Indicator, Lag, Period, Corr, N
  macro_best_lag.csv      best lag per family x indicator, early vs late period, rolling-window lags, stability
  macro_sensitivity.csv   Product_Family, Indicator, Lag, Elasticity, Std_Error, R2, Partial_R2, N
  seasonality.csv         Region, Product_Family, Month, Seasonal_Index, Zero_Rate, N_Series
  ev_shift.csv            Date, Powertrain_Application, Units, Share, Units_Same_SKU_Index, EV_Adoption_Index
  event_effects.csv       Event_ID, ..., Ratio_To_Level, Zero_Share, Ratio_Next_Month, Effect
  drivers_summary.json    headline findings for the dashboard and README

Run:  python -m celeris.drivers
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import config as C
from .data import load_demand, load_events, load_event_months, load_macro, load_master
from .utils import month_range

INDICATORS = ["ISM_Manufacturing_PMI", "Auto_Production_YoY_Pct", "Vehicle_Inventory_Days", "Raw_Material_Cost_Index",
              "New_Vehicle_Orders_Index", "Industrial_Util_Rate_Pct", "Fuel_Price_Index", "EV_Adoption_Index"]
LAGS = range(0, 13)
PERIODS = {"all": ("2019-01", C.HIST_END), "2019-2022": ("2019-01", "2022-12"), "2023-2026": ("2023-01", C.HIST_END)}
COVID = ("2020-02", "2020-09")
CHIP_EXCL = ("2021-03", "2022-12")
PREBUY = ("2022-11", "2023-02")


# --------------------------------------------------------------------------------------
# panel helpers
# --------------------------------------------------------------------------------------
def _wide(d: pd.DataFrame, col: str) -> pd.DataFrame:
    return d.pivot_table(index=["SKU_ID", "Region"], columns="Date", values=col, aggfunc="first")


def _family_index(W: pd.DataFrame, months: list[str], min_series: int = 10) -> pd.DataFrame:
    """Fixed-composition family totals over `months`: series observed (after interpolation) in every month."""
    sub = W[months]
    full = sub.notna().mean(axis=1) >= 0.97
    sub = sub[full].T.interpolate(limit_direction="both").T
    sub = sub[sub.notna().all(axis=1)]
    fam = sub.index.get_level_values(0).str[:3].map(C.FAMILY_CODES)
    out = {f: sub[fam == f].sum() for f in sorted(set(fam)) if (fam == f).sum() >= min_series}
    out["All families"] = sub.sum()
    return pd.DataFrame(out)


def _partial_corr(y: np.ndarray, x: np.ndarray, mon: np.ndarray, t: np.ndarray) -> float:
    Z = np.column_stack([(mon[:, None] == np.arange(1, 13)[None, :]).astype(float), t])
    Pm = np.eye(len(y)) - Z @ np.linalg.pinv(Z)
    ry, rx = Pm @ y, Pm @ x
    den = np.sqrt((ry @ ry) * (rx @ rx))
    return float(ry @ rx / den) if den > 0 else np.nan


def _mask(months: np.ndarray, family: str) -> np.ndarray:
    m = ~((months >= COVID[0]) & (months <= COVID[1]))
    if family == "Electrical Assemblies":
        m &= ~((months >= CHIP_EXCL[0]) & (months <= CHIP_EXCL[1]))
    return m


def lead_lag(idx: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    rows = []
    allm = list(macro.index)
    for period, (lo, hi) in PERIODS.items():
        months = np.array([m for m in idx.index if lo <= m <= hi])
        mon = np.array([int(m[5:]) for m in months])
        t = np.arange(len(months), dtype=float)
        for fam in idx.columns:
            y_all = np.log(np.maximum(idx.loc[months, fam].values, 1.0))
            base = _mask(months, fam)
            for ind in INDICATORS:
                xs = macro[ind]
                for L in LAGS:
                    src = [allm.index(m) - L for m in months]
                    ok = base & (np.array(src) >= 0)
                    if ok.sum() < 24:
                        continue
                    srcm = np.array([allm[i] if i >= 0 else "0000-00" for i in src])
                    ok &= ~((srcm >= COVID[0]) & (srcm <= COVID[1]))   # indicator itself in COVID months
                    x = xs.values[np.clip(src, 0, None)]
                    c = _partial_corr(y_all[ok], x[ok], mon[ok], t[ok])
                    rows.append((fam, ind, L, period, c, int(ok.sum())))
    return pd.DataFrame(rows, columns=["Product_Family", "Indicator", "Lag", "Period", "Corr", "N"])


def rolling_lags(idx: pd.DataFrame, macro: pd.DataFrame, window: int = 36, step: int = 6) -> pd.DataFrame:
    """Best lag (0-6) of each family x indicator in rolling 36-month windows."""
    allm = list(macro.index)
    months_all = list(idx.index)
    rows = []
    for start in range(0, len(months_all) - window + 1, step):
        months = np.array(months_all[start:start + window])
        mon = np.array([int(m[5:]) for m in months])
        t = np.arange(len(months), dtype=float)
        for fam in idx.columns:
            y = np.log(np.maximum(idx.loc[months, fam].values, 1.0))
            base = _mask(months, fam)
            if base.sum() < 24:
                continue
            for ind in INDICATORS:
                best = (np.nan, -1)
                for L in range(0, 7):
                    src = np.array([allm.index(m) - L for m in months])
                    ok = base & (src >= 0)
                    c = _partial_corr(y[ok], macro[ind].values[np.clip(src, 0, None)][ok], mon[ok], t[ok])
                    if np.isfinite(c) and (np.isnan(best[0]) or abs(c) > abs(best[0])):
                        best = (c, L)
                rows.append((fam, ind, months[0], months[-1], best[1], best[0]))
    return pd.DataFrame(rows, columns=["Product_Family", "Indicator", "Window_Start", "Window_End", "Best_Lag", "Corr"])


def best_lags(ll: pd.DataFrame, roll: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (fam, ind), g in ll.groupby(["Product_Family", "Indicator"]):
        def pick(period):
            s = g[g.Period.eq(period)]
            if s.empty or s.Corr.abs().isna().all():
                return np.nan, np.nan
            r = s.loc[s.Corr.abs().idxmax()]
            return int(r.Lag), float(r.Corr)
        L, c = pick("all")
        Le, ce = pick("2019-2022")
        Ll, cl = pick("2023-2026")
        rr = roll[(roll.Product_Family == fam) & (roll.Indicator == ind)]
        lags = rr.Best_Lag.tolist()
        out.append(dict(Product_Family=fam, Indicator=ind, Best_Lag=L, Best_Corr=c, Best_Lag_Early=Le, Corr_Early=ce,
                        Best_Lag_Late=Ll, Corr_Late=cl,
                        Lag_Stable=bool(np.isfinite(Le) and np.isfinite(Ll) and abs(Le - Ll) <= 1),
                        Sign_Stable=bool(np.sign(ce) == np.sign(cl)) if np.isfinite(ce) and np.isfinite(cl) else False,
                        Rolling_Lags=":".join(str(int(x)) for x in lags),
                        Lag_Range=int(max(lags) - min(lags)) if lags else np.nan,
                        Rolling_Sign_Share=float(np.mean(np.sign(rr.Corr) == np.sign(c))) if len(rr) else np.nan))
    return pd.DataFrame(out)


def sensitivities(idx: pd.DataFrame, macro: pd.DataFrame, best: pd.DataFrame) -> pd.DataFrame:
    """Elasticity of family demand to each leading indicator at the family's best lag (OLS, HC-free SE)."""
    allm = list(macro.index)
    months = np.array(list(idx.index))
    mon = np.array([int(m[5:]) for m in months])
    t = np.arange(len(months), dtype=float)
    D = np.column_stack([(mon == m).astype(float) for m in range(2, 13)])
    rows = []
    for fam in idx.columns:
        y = np.log(np.maximum(idx[fam].values, 1.0))
        base = _mask(months, fam)
        for ind in ["ISM_Manufacturing_PMI", "New_Vehicle_Orders_Index", "Auto_Production_YoY_Pct",
                    "Industrial_Util_Rate_Pct", "Vehicle_Inventory_Days", "Fuel_Price_Index", "EV_Adoption_Index"]:
            b = best[(best.Product_Family == fam) & (best.Indicator == ind)]
            # restrict to leads of 0-6 months for the what-if (longer leads are unstable, see Lag_Range)
            cand = range(0, 7)
            res = []
            for L in cand:
                src = np.array([allm.index(m) - L for m in months])
                ok = base & (src >= 0)
                x = macro[ind].values[np.clip(src, 0, None)]
                X = np.column_stack([np.ones(ok.sum()), D[ok], t[ok], x[ok]])
                beta, *_ = np.linalg.lstsq(X, y[ok], rcond=None)
                e = y[ok] - X @ beta
                X0 = X[:, :-1]
                b0, *_ = np.linalg.lstsq(X0, y[ok], rcond=None)
                e0 = y[ok] - X0 @ b0
                n, k = X.shape
                s2 = (e @ e) / max(n - k, 1)
                cov = s2 * np.linalg.pinv(X.T @ X)
                res.append(dict(Product_Family=fam, Indicator=ind, Lag=L, Elasticity=float(beta[-1]),
                                Std_Error=float(np.sqrt(cov[-1, -1])),
                                R2=float(1 - (e @ e) / ((y[ok] - y[ok].mean()) @ (y[ok] - y[ok].mean()))),
                                Partial_R2=float(1 - (e @ e) / (e0 @ e0)), N=int(n)))
            r = max(res, key=lambda d: d["Partial_R2"])
            r["Is_Leading_Indicator"] = False
            rows.append(r)
    out = pd.DataFrame(rows)
    out["t_stat"] = out.Elasticity / out.Std_Error
    lead = out.loc[out.groupby("Product_Family").Partial_R2.idxmax()]
    out.loc[lead.index, "Is_Leading_Indicator"] = True
    return out


def seasonality(d: pd.DataFrame, prof: pd.DataFrame | None) -> pd.DataFrame:
    x = d.copy()
    if prof is not None:
        x = x.merge(prof[["SKU_ID", "Region", "Ordering_Cycle"]], on=["SKU_ID", "Region"], how="left")
    else:
        x["Ordering_Cycle"] = "monthly"
    x = x[~x.Date.between("2020-01", "2020-12") & ~x.Date.between(*PREBUY) & x.Demand_Model.notna()]
    mon = x[x.Ordering_Cycle.eq("monthly")]
    rows = []
    for keys, fam_label in ((["Region", "Product_Family"], None), (["Region"], "All")):
        g = mon.groupby(keys + ["Month"]).agg(u=("Demand_Model", "mean"), z=("Demand_Model", lambda s: (s == 0).mean()),
                                              n=("SKU_ID", "nunique")).reset_index()
        g["Seasonal_Index"] = g.u / g.groupby(keys).u.transform("mean")
        if fam_label:
            g["Product_Family"] = fam_label
        rows.append(g.rename(columns={"z": "Zero_Rate", "n": "N_Series"}))
    s = pd.concat(rows, ignore_index=True)
    return s[["Region", "Product_Family", "Month", "Seasonal_Index", "Zero_Rate", "N_Series"]]


def ev_shift(d: pd.DataFrame, sm: pd.DataFrame, macro: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    x = d.merge(sm[["SKU_ID", "Powertrain_Application", "Effective_Launch", "Effective_EOL"]], on="SKU_ID", how="left")
    t = x.groupby(["Date", "Powertrain_Application"]).Demand_Unconstrained.sum().unstack().fillna(0)
    share = t.div(t.sum(axis=1), axis=0)
    # same-SKU index: SKUs active over the whole history (no launches / EOLs inside it)
    full = sm[(sm.Effective_Launch.fillna("0000") <= C.HIST_START) & (sm.Effective_EOL.fillna("9999") >= C.HIST_END)].SKU_ID
    y = x[x.SKU_ID.isin(full) & x.Region.ne("Middle East & Africa")]
    ts = y.groupby(["Date", "Powertrain_Application"]).Demand_Unconstrained.sum().unstack()
    base = ts.loc["2019-01":"2019-12"].mean()
    idx = 100 * ts / base
    rows = []
    for dte in t.index:
        for a in t.columns:
            rows.append(dict(Date=dte, Powertrain_Application=a, Units=float(t.at[dte, a]), Share=float(share.at[dte, a]),
                             Units_Same_SKU_Index=float(idx.at[dte, a]) if a in idx.columns and dte in idx.index
                             and np.isfinite(idx.at[dte, a]) else np.nan,
                             EV_Adoption_Index=float(macro.at[dte, "EV_Adoption_Index"])))
    ev = pd.DataFrame(rows)
    yr = t.groupby(t.index.str[:4]).sum()
    yrs = ts.groupby(ts.index.str[:4]).sum()
    n_years = 7 + 10 / 12
    summ = {
        "share_by_year": {a: {y_: round(float(v), 4) for y_, v in (yr[a] / yr.sum(axis=1)).items()} for a in yr.columns},
        "units_by_year": {a: {y_: float(v) for y_, v in yr[a].items()} for a in yr.columns},
        "same_sku_growth_2019_to_2025": {a: round(float(yrs.at["2025", a] / yrs.at["2019", a] - 1), 3)
                                         for a in yrs.columns if yrs.at["2019", a] > 0},
        "corr_ev_share_vs_ev_adoption_index": float(np.corrcoef(share["EV"], macro.loc[share.index, "EV_Adoption_Index"])[0, 1]),
        "ice_same_sku_cagr_2019_2025": round(float((yrs.at["2025", "ICE"] / yrs.at["2019", "ICE"]) ** (1 / 6) - 1), 4),
        "years_covered": n_years,
    }
    pairs = []
    smi = sm.set_index("SKU_ID")
    for r in sm[sm.Replaces_SKU.notna()].itertuples():
        pairs.append(dict(Successor=r.SKU_ID, Predecessor=r.Replaces_SKU,
                          Predecessor_Application=smi.Powertrain_Application.get(r.Replaces_SKU),
                          Successor_Application=r.Powertrain_Application, Launch=r.Effective_Launch,
                          Status=r.Lifecycle_Status))
    summ["replacement_pairs"] = pairs
    summ["ice_replaced_by_ev_or_universal"] = int(sum(p_["Predecessor_Application"] == "ICE" and
                                                      p_["Successor_Application"] in ("EV", "Universal") for p_ in pairs))
    return ev, summ


def event_effects(d: pd.DataFrame, ev: pd.DataFrame, em: pd.DataFrame) -> pd.DataFrame:
    """Demand in scope during each event versus the same series' local level.

    Local level = mean of the 6 months before the event and the 6 months starting two months after it ends
    (the month right after is the catch-up month and is reported separately as Ratio_Next_Month). Measured on
    unconstrained demand and, separately, on shipped units (shows supply effects such as the chip shortage)."""
    out_rows = []
    for col, tag in (("Demand_Unconstrained", ""), ("Units_Sold", "_Shipped")):
        W = _wide(d, col)
        cols = list(W.columns)
        pos = {m: i for i, m in enumerate(cols)}
        A = W.values
        keys = W.index
        att = d.groupby(["SKU_ID", "Region"]).agg(fam=("Product_Family", "first"), ch=("Sales_Channel", "last"),
                                                  cust=("Customer_Name", "last")).reindex(keys)
        reg = keys.get_level_values(1)
        for e in ev.itertuples():
            months = sorted(m for m in em[em.Event_ID.eq(e.Event_ID)].Date if m in pos)
            st = e.Scope_Type
            if st == "Region":
                sel = reg == e.Scope_Value
            elif st == "Product_Family":
                sel = att.fam.values == e.Scope_Value
            elif st == "Channel":
                sel = att.ch.values == e.Scope_Value
            elif st == "Customer":
                sel = (att.cust.values == e.Scope_Customer) & (reg == e.Scope_Region)
            else:
                sel = np.ones(len(keys), dtype=bool)
            future = bool(e.Start_Month >= C.FC_START)
            res = {"Event_ID": e.Event_ID}
            if future or not months:
                res.update({f"Rows{tag}": 0, f"Ratio_To_Level{tag}": np.nan, f"Zero_Share{tag}": np.nan,
                            f"Ratio_Next_Month{tag}": np.nan})
                out_rows.append(res)
                continue
            ic = [pos[m] for m in months]
            lo, hi = min(ic), max(ic)
            ref_cols = [j for j in list(range(lo - 6, lo)) + list(range(hi + 2, hi + 8)) if 0 <= j < A.shape[1]]
            ref = A[np.ix_(sel, ref_cols)]
            n_ref = np.isfinite(ref).sum(1)
            lvl = np.where(n_ref >= 3, np.nanmean(np.where(np.isfinite(ref), ref, np.nan), axis=1), np.nan)
            act = A[np.ix_(sel, ic)]
            exp_ = np.repeat(lvl[:, None], len(ic), axis=1)
            ok = np.isfinite(act) & np.isfinite(exp_)
            ratio = float(np.nansum(act[ok]) / np.nansum(exp_[ok])) if ok.any() and np.nansum(exp_[ok]) > 0 else np.nan
            zero = float(np.mean(act[ok] == 0)) if ok.any() else np.nan
            if hi + 1 < A.shape[1]:
                an = A[sel, hi + 1]
                okn = np.isfinite(an) & np.isfinite(lvl)
                rn = float(np.nansum(an[okn]) / np.nansum(lvl[okn])) if okn.any() and np.nansum(lvl[okn]) > 0 else np.nan
            else:
                rn = np.nan
            res.update({f"Rows{tag}": int(ok.sum()), f"Ratio_To_Level{tag}": ratio, f"Zero_Share{tag}": zero,
                        f"Ratio_Next_Month{tag}": rn})
            out_rows.append(res)
    m = pd.DataFrame(out_rows).groupby("Event_ID").first().reset_index()
    base = pd.DataFrame({"Event_ID": ev.Event_ID, "Event_Type": ev.Event_Type, "Scope_Type": ev.Scope_Type,
                         "Scope_Value": ev.Scope_Value, "Start": ev.Start_Month,
                         "End": ev.End_Month.where(ev.End_Month.notna(), "open"), "Description": ev.Description,
                         "In_Forecast_Window": ev.Start_Month >= C.FC_START})
    out = base.merge(m, on="Event_ID", how="left")

    def effect(r):
        if r.In_Forecast_Window:
            return "n/a (future)"
        if r.Event_Type == "Market Entry":
            return "level shift (new region)"
        if "permanent" in str(r.Description).lower():
            return "level shift"
        x, xs, nx = r.Ratio_To_Level, r.Ratio_To_Level_Shipped, r.Ratio_Next_Month
        if not np.isfinite(x):
            return "n/a (no history in scope)"
        if np.isfinite(xs) and xs < 0.9 and x >= 0.9:
            return "supply constraint (shipments down, demand not)"
        if x < 0.85:
            return "dip" + (" + catch-up next month" if np.isfinite(nx) and nx > 1.1 else "")
        if x > 1.15:
            return "rise"
        return "no clear effect"
    out["Effect"] = out.apply(effect, axis=1)
    out = out.rename(columns={"Rows": "Rows"})
    return out


def price_increase_effects(d: pd.DataFrame) -> pd.DataFrame:
    """Total demand in Nov-Dec before and Jan-Feb after each 1 January increase, vs seasonal normal."""
    tot = d.groupby("Date").Demand_Unconstrained.sum()
    ma = tot.rolling(12, center=True).mean()
    ratio = tot / ma
    mon = pd.Series([x[5:] for x in tot.index], index=tot.index)
    seas = ratio[(tot.index < "2022-06") | (tot.index > "2023-06")].groupby(mon).median()
    adj = ratio / mon.map(seas)
    rows = []
    for y, pct in C.PRICE_INCREASE_PCT.items():
        if y < 2020 or y > 2026:
            continue
        pre = adj.loc[f"{y - 1}-11":f"{y - 1}-12"].mean()
        post = adj.loc[f"{y}-01":f"{y}-02"].mean()
        rows.append(dict(Year=y, Increase_Pct=pct, NovDec_Before_Index=round(float(pre), 3),
                         JanFeb_After_Index=round(float(post), 3), Prebuy_Signal=bool(pre > 1.05 and post < 0.95)))
    return pd.DataFrame(rows)


def run(verbose: bool = True) -> dict:
    t0 = time.time()
    C.ensure_dirs()
    d = load_demand()
    sm = load_master()
    macro = load_macro().set_index("Date")
    ev = load_events()
    em = load_event_months()
    prof_path = C.ANOMALY_DIR / "series_profile.csv"
    prof = pd.read_csv(prof_path) if prof_path.exists() else None

    hist = d[d.Region.ne("Middle East & Africa")]
    W = _wide(hist, "Demand_Model")
    months = month_range(C.HIST_START, C.HIST_END)
    idx = _family_index(W, months)

    ll = lead_lag(idx, macro)
    roll = rolling_lags(idx, macro)
    best = best_lags(ll, roll)
    sens = sensitivities(idx, macro, best)
    seas = seasonality(d, prof)
    evs, ev_summary = ev_shift(d, sm, macro)
    eff = event_effects(d, ev, em)
    pinc = price_increase_effects(d)

    out = C.DRIVERS_DIR
    ll.to_csv(out / "macro_leadlag.csv", index=False)
    best.to_csv(out / "macro_best_lag.csv", index=False)
    roll.to_csv(out / "macro_rolling_lags.csv", index=False)
    sens.to_csv(out / "macro_sensitivity.csv", index=False)
    seas.to_csv(out / "seasonality.csv", index=False)
    evs.to_csv(out / "ev_shift.csv", index=False)
    eff.to_csv(out / "event_effects.csv", index=False)
    pinc.to_csv(out / "price_increase_effects.csv", index=False)
    idx.to_csv(out / "family_index.csv")

    lead = sens[sens.Is_Leading_Indicator].set_index("Product_Family")
    bl = best.set_index(["Product_Family", "Indicator"])
    headline = []
    for fam, r in lead.iterrows():
        b = bl.loc[(fam, r.Indicator)]
        headline.append(dict(Product_Family=fam, Leading_Indicator=r.Indicator, Lag_Months=int(r.Lag),
                             Elasticity_per_point=round(float(r.Elasticity), 4), Partial_R2=round(float(r.Partial_R2), 3),
                             Corr_All=round(float(b.Best_Corr), 3), Best_Lag_All=int(b.Best_Lag),
                             Lag_Early=b.Best_Lag_Early, Lag_Late=b.Best_Lag_Late, Lag_Stable=bool(b.Lag_Stable),
                             Sign_Stable=bool(b.Sign_Stable), Rolling_Lags=b.Rolling_Lags))
    summary = {
        "method": "partial correlation of log fixed-composition family demand with the lagged indicator, month "
                  "dummies and linear trend partialled out; COVID months excluded; chip shortage excluded for ELA",
        "leading_indicator_by_family": headline,
        "ev_shift": ev_summary,
        "price_increase_prebuy": pinc.to_dict(orient="records"),
        "event_effects_highlights": eff[~eff.Effect.str.startswith(("no clear", "n/a"))][
            ["Event_ID", "Event_Type", "Scope_Value", "Start", "Ratio_To_Level", "Ratio_To_Level_Shipped",
             "Ratio_Next_Month", "Effect"]].round(3).to_dict(orient="records"),
        "runtime_s": round(time.time() - t0, 1),
    }
    (out / "drivers_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    if verbose:
        pd.set_option("display.width", 250)
        print(pd.DataFrame(headline).to_string(index=False))
        print(pinc.to_string(index=False))
        print(json.dumps(ev_summary["same_sku_growth_2019_to_2025"]), "corr(EV share, EV index) =",
              round(ev_summary["corr_ev_share_vs_ev_adoption_index"], 3))
        print(f"drivers done in {time.time() - t0:.0f}s")
    return summary


if __name__ == "__main__":
    run()
