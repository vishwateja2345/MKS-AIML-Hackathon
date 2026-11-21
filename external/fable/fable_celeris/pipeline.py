"""One-command pipeline: raw CSVs -> cleaned data, anomaly register, drivers, backtest, forecast, dashboard data."""
from __future__ import annotations
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from . import __version__, config as C
from . import cleaning as CL, panel as PN, structure as ST, models as M, backtest as BT, anomalies as AN, drivers as DR

SIZE_EDGES = [0, 10, 20, 40, 80, 160, np.inf]
H_GROUPS = [(1, 6), (7, 12), (13, 19)]
MODEL_KIND = {"Seasonal naive": "baseline", "Moving average (12m)": "baseline", "Croston": "intermittent",
              "SBA (Croston bias-corrected)": "intermittent", "TSB": "intermittent", "Global GBM": "ml",
              "Structural model": "structural", "Ensemble (final)": "ensemble"}


def _read(name: str, raw_dir: Path) -> pd.DataFrame:
    return pd.read_csv(raw_dir / name, dtype=str, keep_default_na=False)


def _join(v, nd=0) -> str:
    """Compact array encoding for the dashboard: values joined by '|', blank = no value."""
    out = []
    for x in v:
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            out.append("")
        else:
            out.append(str(int(round(x))) if nd == 0 else f"{x:.{nd}f}")
    return "|".join(out)


# ----------------------------------------------------------------------------- stages
def stage_clean(raw_dir: Path, log=print):
    il = CL.IssueLog()
    raw = {n: _read(n, raw_dir) for n in ["train.csv", "test.csv", "sku_master.csv", "macro_indicators.csv",
                                          "events_calendar.csv", "inventory_stockouts.csv"]}
    master = CL.clean_master(raw["sku_master.csv"], il)
    macro = CL.clean_macro(raw["macro_indicators.csv"], il)
    events = CL.clean_events(raw["events_calendar.csv"], il)
    stock = CL.clean_stockouts(raw["inventory_stockouts.csv"], il)
    train = CL.clean_train(raw["train.csv"], master, events, il)
    master = CL.fix_master_launch(master, train)
    test = raw["test.csv"].copy()
    il.set_total("test.csv", len(test))
    bad = (~test["SKU_ID"].isin(master["SKU_ID"])).sum() + (~test["Region"].isin(C.REGIONS)).sum() \
        + test.duplicated(["Date", "SKU_ID", "Region"]).sum()
    il.add("test.csv", "Keys", "Unknown SKU / region or duplicate key", bad, "None needed")
    prices = CL.list_prices(train, master, events)
    profile = []
    for n, df in raw.items():
        clean_n = {"train.csv": len(train), "sku_master.csv": len(master), "macro_indicators.csv": len(macro),
                   "events_calendar.csv": len(events), "inventory_stockouts.csv": len(stock), "test.csv": len(test)}[n]
        fr = il.frame()
        profile.append(dict(file=n, rows_raw=len(df), rows_clean=clean_n, cols=df.shape[1],
                            issues=int((fr["file"] == n).sum()) if len(fr) else 0,
                            rows_affected=int(fr.loc[(fr["file"] == n) & (fr["kind"] != "Summary"), "rows"].sum()) if len(fr) else 0,
                            blank_cells=int((df == "").sum().sum())))
    before_after = _before_after(raw, train, macro, master, stock)
    log(f"  cleaned: train {len(raw['train.csv']):,} -> {len(train):,} rows, {len(il.items)} issue types logged")
    return dict(raw=raw, train=train, test=test, master=master, macro=macro, events=events, stock=stock,
                issues=il, prices=prices, profile=profile, before_after=before_after)


def _before_after(raw, train, macro, master, stock):
    r = raw["train.csv"]
    u = CL.to_number(r["Units_Sold"])
    p = CL.to_number(r["Unit_Price_USD"])
    v = CL.to_number(r["Revenue_USD"])
    mism = ((u * p - v).abs() > 0.02) & u.notna() & v.notna()
    rows = [
        ("train.csv", "Rows", len(r), len(train)),
        ("train.csv", "Duplicate Record_IDs", int(r["Record_ID"].duplicated().sum()), int(train["Record_ID"].duplicated().sum())),
        ("train.csv", "Date-SKU-Region keys with more than one row", None, int(train.duplicated(["Date", "SKU_ID", "Region"]).sum())),
        ("train.csv", "Distinct Date spellings (formats)", 7, 1),
        ("train.csv", "Distinct Region labels", int(r["Region"].nunique()), int(train["Region"].nunique())),
        ("train.csv", "Distinct Sales_Channel labels", int(r["Sales_Channel"].nunique()), int(train["Sales_Channel"].nunique())),
        ("train.csv", "Distinct Customer_Name labels", int(r["Customer_Name"].nunique()), int(train["Customer_Name"].nunique())),
        ("train.csv", "Distinct SKU_ID spellings", int(r["SKU_ID"].nunique()), int(train["SKU_ID"].nunique())),
        ("train.csv", "Rows with blank Region", int((r["Region"] == "").sum()), int(train["Region"].isna().sum())),
        ("train.csv", "Rows with blank / non-numeric Units_Sold", int(u.isna().sum()), int(train["Units_Sold"].isna().sum())),
        ("train.csv", "Rows with negative Units_Sold", int((u < 0).sum()), int((train["Units_Sold"] < 0).sum())),
        ("train.csv", "Rows where units x price != revenue", int(mism.sum()),
         int(((train["Units_Sold"] * train["Unit_Price_USD"]).round(2) - train["Revenue_USD"]).abs().gt(0.02).sum())),
        ("train.csv", "Rows with delivery month outside 2019-01..2026-10", int((r["Date"].map(CL.parse_month) > C.HIST_END).sum()),
         int((train["Date"] > C.HIST_END).sum())),
        ("train.csv", "Total units (sum of Units_Sold)", float(u.sum()), float(train["Units_Sold"].sum())),
        ("train.csv", "Total revenue USD", float(v.sum()), float(train["Revenue_USD"].sum())),
        ("macro_indicators.csv", "Rows", len(raw["macro_indicators.csv"]), len(macro)),
        ("macro_indicators.csv", "Blank indicator values", int((raw["macro_indicators.csv"] == "").sum().sum()),
         int(macro[C.MACRO_COLS].isna().sum().sum())),
        ("sku_master.csv", "SKUs whose business unit contradicts their family", 1, 0),
        ("inventory_stockouts.csv", "Rows where fill rate does not match the unit columns",
         int((stock["Fill_Rate_Reported"] - stock["Fill_Rate_Pct"]).abs().gt(0.11).sum()), 0),
    ]
    return [dict(file=a, metric=b, before=c, after=d) for a, b, c, d in rows]


def stage_backtest(pn, with_gbm=True, log=print):
    folds = [BT.run_fold(pn, o, with_gbm=with_gbm, log=log) for o in C.BACKTEST_ORIGINS]
    w = 1.0
    if with_gbm:
        w, _ = BT.best_blend(folds)
        for fo in folds:
            fo["F"]["Ensemble (final)"] = w * fo["F"]["Structural model"] + (1 - w) * fo["F"]["Global GBM"]
    final = "Ensemble (final)" if with_gbm else "Structural model"
    res = BT.summarise(folds, pn)
    # empirical forecast-error quantiles of the final model -> P10 / P50 / P90 multipliers
    rat, fsz, hh, new_r = [], [], [], []
    for fo in folds:
        F, A = fo["F"][final], fo["A"]
        ok = ~np.isnan(A) & ~np.isnan(F) & (F > 0)
        ex = fo["exists"][:, None] & ok
        hgrid = np.tile(np.arange(1, A.shape[1] + 1), (A.shape[0], 1))
        rat.append(A[ex] / F[ex]); fsz.append(F[ex]); hh.append(hgrid[ex])
        nw = ~fo["exists"][:, None] & ok
        new_r.append(A[nw] / F[nw])
    rat, fsz, hh = np.concatenate(rat), np.concatenate(fsz), np.concatenate(hh)
    q = np.zeros((len(SIZE_EDGES) - 1, len(H_GROUPS), 3))
    for i in range(len(SIZE_EDGES) - 1):
        for j, (a, b) in enumerate(H_GROUPS):
            m = (fsz >= SIZE_EDGES[i]) & (fsz < SIZE_EDGES[i + 1]) & (hh >= a) & (hh <= b)
            q[i, j] = np.quantile(rat[m], [0.1, 0.5, 0.9]) if m.sum() >= 200 else np.quantile(rat, [0.1, 0.5, 0.9])
    new_r = np.concatenate(new_r)
    q_new = np.quantile(new_r, [0.1, 0.5, 0.9]) if len(new_r) >= 100 else np.array([0.3, 0.9, 1.9])
    # correlation of forecast errors across series (for P10/P90 of any aggregate)
    rhos = []
    fam = pn.keys["fam"].to_numpy(dtype=object)
    for fo in folds:
        F, A = fo["F"][final], fo["A"]
        sd = _cell_sd(F, q, np.arange(1, A.shape[1] + 1))
        ok = ~np.isnan(A) & ~np.isnan(F) & fo["exists"][:, None]
        for f in sorted(set(fam)):
            m = ok & (fam == f)[:, None]
            for h in range(A.shape[1]):
                mm = m[:, h]
                if mm.sum() < 50:
                    continue
                e = (A[mm, h] - F[mm, h]).sum()
                s1, s2 = sd[mm, h].sum(), (sd[mm, h] ** 2).sum()
                rhos.append((e ** 2 - s2) / max(s1 ** 2 - s2, 1e-9))
    rho = float(np.clip(np.mean(rhos), 0.0, 0.5)) if rhos else 0.1
    log(f"  backtest: final = {final} (structural weight {w:.1f}); error correlation rho = {rho:.3f}")
    return dict(folds=folds, res=res, w=w, final=final, q=q, q_new=q_new, rho=rho)


def _cell_sd(F, q, hs):
    lo, md, hi = _bands(F, q, hs)
    return (hi - lo) / 2.563


def _bands(F, q, hs, q_new=None, is_new=None):
    """P10 / P50 / P90 for a forecast matrix (S x H) from the empirical ratio quantiles."""
    lo, md, hi = np.zeros_like(F), np.zeros_like(F), np.zeros_like(F)
    si = np.clip(np.searchsorted(SIZE_EDGES, np.nan_to_num(F), side="right") - 1, 0, len(SIZE_EDGES) - 2)
    hj = np.array([next(j for j, (a, b) in enumerate(H_GROUPS) if a <= h <= b) for h in hs])
    qq = q[si, hj[None, :]]                                 # S x H x 3
    lo, md, hi = F * qq[..., 0], F * qq[..., 1], F * qq[..., 2]
    if is_new is not None and q_new is not None:
        for arr, k in ((lo, 0), (md, 1), (hi, 2)):
            arr[is_new] = F[is_new] * q_new[k]
    return lo, md, hi


def stage_forecast(pn, bt, with_gbm=True, log=print):
    T0 = C.T_HIST
    fit = ST.fit_structure(pn, T0)
    Fs = ST.forecast(pn, fit, C.H_FC)
    F = Fs.copy()
    n_blend = 0
    if with_gbm and bt["w"] < 1.0:
        g, model, ntr = M.gbm_fit_predict(pn, T0, C.H_FC)
        k = pn.keys
        # the ML model is blended only where it was validated: established series without life-cycle or event changes
        plain = (k["first"].values <= T0 - 18) & (k["eol_t"].values >= T0 + C.H_FC) & ~fit.dead \
            & (fit.event_mult[:, T0:] == 1).all(1)
        use = plain[:, None] & ~np.isnan(g) & ~np.isnan(Fs)
        F = np.where(use, bt["w"] * Fs + (1 - bt["w"]) * g, Fs)
        n_blend = int(plain.sum())
        log(f"  final forecast: ensemble on {n_blend:,} established series ({ntr:,} training rows), structural on the rest")
    hs = np.arange(1, C.H_FC + 1)
    is_new = np.repeat((pn.keys["first"].values >= T0)[:, None], C.H_FC, axis=1)
    lo, md, hi = _bands(np.nan_to_num(F), bt["q"], hs, bt["q_new"], is_new)
    nan = np.isnan(F)
    for a in (lo, md, hi):
        a[nan] = np.nan
    return dict(fit=fit, F=F, Fs=Fs, lo=lo, md=md, hi=hi, n_blend=n_blend)


def make_submission(pn, test: pd.DataFrame, F: np.ndarray) -> pd.DataFrame:
    sid = {(a, b): i for i, (a, b) in enumerate(zip(pn.keys["SKU_ID"], pn.keys["Region"]))}
    ix = np.array([sid[k] for k in zip(test["SKU_ID"], test["Region"])])
    h = test["Date"].map(C.ym_to_t).values - C.T_HIST
    v = F[ix, h]
    if np.isnan(v).any():
        raise ValueError(f"{int(np.isnan(v).sum())} test rows have no forecast")
    return pd.DataFrame({"Date": test["Date"].values, "SKU_ID": test["SKU_ID"].values, "Region": test["Region"].values,
                         "Units_Sold_Forecast": np.maximum(np.rint(v), 0).astype(int)})


def exceptions_list(pn, fc, reg_events) -> pd.DataFrame:
    k = pn.keys
    fit, F = fc["fit"], fc["F"]
    T0 = C.T_HIST
    rows = []
    ly = pn.D[:, T0 - 12:T0]
    for i in range(pn.S):
        if not k["in_test"].iloc[i]:
            continue
        name = f"{k['SKU_ID'].iloc[i]} | {k['Region'].iloc[i]}"
        f12 = np.nansum(F[i, :12])
        if fit.dead[i]:
            rows.append(("High", "Lost account", i, f"No order for {ST.trailing_zero_run(pn.D[i:i + 1], T0)[0]} months "
                         f"({pn.cust[i, T0 - 1]}); forecast set to 0 - confirm with the account team"))
            continue
        if k["first"].iloc[i] >= T0:
            rows.append(("Medium", "New launch", i, f"Launches {C.t_to_ym(k['first'].iloc[i])}, no history; level from "
                         f"predecessor {k['replaces'].iloc[i]} and family-region analogs, 18-month ramp"))
            continue
        if k["eol_t"].iloc[i] < C.T_ALL:
            rows.append(("Medium", "End of life in window", i, f"EOL {C.t_to_ym(k['eol_t'].iloc[i])}: phase-out applied, "
                         "0 afterwards - avoid excess stock"))
        if (fit.event_mult[i, T0:] != 1).any():
            m = np.flatnonzero(fit.event_mult[i, T0:] != 1)
            rows.append(("High", "Planned customer shutdown", i, f"{pn.cust[i, T0]}: demand cut to "
                         f"{100 * fit.event_mult[i, T0 + m[0]]:.0f}% in {C.t_to_ym(T0 + m[0])}..{C.t_to_ym(T0 + m[-1])}"))
        if T0 - k["start"].iloc[i] < 12:
            rows.append(("Low", "Short history", i, f"Only {T0 - k['first'].iloc[i]} months of sales; still on the launch ramp"))
        if fit.regime_why[i] in ("level shift", "customer switch", "order-cycle change") and fit.regime[i] >= T0 - 12:
            rows.append(("Medium", f"Recent {fit.regime_why[i]}", i, f"Since {C.t_to_ym(fit.regime[i])}; level based on "
                         f"{T0 - fit.regime[i]} months only"))
        l12 = np.nansum(ly[i])
        n_obs = (~np.isnan(ly[i])).sum()
        if n_obs >= 10 and l12 > 60:
            ch = f12 / (l12 * 12 / n_obs) - 1
            if abs(ch) > 0.30:
                rows.append(("Medium", "Large change vs last 12 months", i,
                             f"Next 12 months {ch:+.0%} vs the last 12 ({f12:,.0f} vs {l12 * 12 / n_obs:,.0f} units)"))
        tot, lo, hi = np.nansum(F[i]), np.nansum(fc["lo"][i]), np.nansum(fc["hi"][i])
        if tot > 0 and (hi - lo) / tot > 1.25 and tot > 100:
            rows.append(("Low", "Wide uncertainty", i, f"P10-P90 range is {100 * (hi - lo) / tot:.0f}% of the forecast"))
    ex = pd.DataFrame(rows, columns=["severity", "type", "sid", "message"])
    ex["SKU_ID"] = k["SKU_ID"].values[ex["sid"].values]
    ex["Region"] = k["Region"].values[ex["sid"].values]
    order = {"High": 0, "Medium": 1, "Low": 2}
    return ex.sort_values("severity", key=lambda s: s.map(order)).reset_index(drop=True)


# ----------------------------------------------------------------------------- outputs
def write_outputs(out: Path, cl, pn, bt, fc, reg, reg_events, exp, ll, bl, sd, elast, classes, feats, t_start, log=print):
    for d in ["clean", "reports", "forecast", "features", "dashboard"]:
        (out / d).mkdir(parents=True, exist_ok=True)
    k = pn.keys
    T0 = C.T_HIST
    fit = fc["fit"]
    train = cl["train"]
    # ---- cleaned files
    cols = ["Record_ID", "Date", "Year", "Month", "Product_Family", "Business_Unit", "SKU_ID", "SKU_Description",
            "Customer_Name", "Sales_Channel", "Region", "Units_Sold", "Unit_Price_USD", "Revenue_USD", "Load_Timestamp"]
    tc = train[cols + ["fix"]].rename(columns={"fix": "Corrections"})
    tc.to_csv(out / "clean" / "train_clean.csv", index=False)
    cl["macro"].to_csv(out / "clean" / "macro_indicators_clean.csv", index=False)
    cl["master"].drop(columns=["fam_code"], errors="ignore").to_csv(out / "clean" / "sku_master_clean.csv", index=False)
    cl["events"].drop(columns=["start", "end"]).to_csv(out / "clean" / "events_calendar_clean.csv", index=False)
    cl["stock"].to_csv(out / "clean" / "inventory_stockouts_clean.csv", index=False)
    # demand panel: one row per Date-SKU-Region inside each series' life, incl. missing months
    fitted = np.rint(fit.level[:, None] * fit.shape[:, :T0])
    rows = []
    status_name = {0: "observed", 1: "missing row", 2: "quantity missing", 3: "recovered from stockout file"}
    price = cl["prices"]
    sur_a, sur_b = C.ym_to_t(C.SURCHARGE["start"]), C.ym_to_t(C.SURCHARGE["end"])
    pm = np.full((pn.S, C.T_ALL), np.nan)
    pr = price.reindex(k["SKU_ID"].values).values
    for t in range(C.T_ALL):
        pm[:, t] = pr[:, t // 12] * (C.SURCHARGE["factor"] if sur_a <= t <= sur_b else 1.0)
    ss, tt_ = np.nonzero((np.arange(T0)[None, :] >= k["first"].values[:, None])
                         & (np.arange(T0)[None, :] <= k["last"].values[:, None]))
    dp = pd.DataFrame({"Date": [C.MONTHS[t] for t in tt_], "SKU_ID": k["SKU_ID"].values[ss], "Region": k["Region"].values[ss],
                       "Product_Family": k["family"].values[ss], "Sales_Channel": k["channel"].values[ss],
                       "Customer_Name": pn.cust[ss, tt_], "Units_Shipped": pn.U[ss, tt_],
                       "Demand_Unconstrained": pn.D[ss, tt_], "Unit_Price_USD": np.round(pm[ss, tt_], 2),
                       "Row_Status": [status_name[v] for v in pn.status[ss, tt_]],
                       "Model_Expected_Units": fitted[ss, tt_]})
    dp["Demand_For_Modelling"] = dp["Demand_Unconstrained"].fillna(dp["Model_Expected_Units"])
    dp.to_csv(out / "clean" / "demand_panel.csv", index=False)
    # ---- data-quality report (machine readable)
    issues = cl["issues"].frame()
    dq = dict(generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), pipeline_version=__version__,
              files=cl["profile"], issues=issues.to_dict("records"), before_after=cl["before_after"],
              totals=dict(issue_types=int(len(issues)), rows_flagged=int(issues.loc[issues["kind"] != "Summary", "rows"].sum())))
    (out / "reports" / "data_quality_report.json").write_text(json.dumps(dq, indent=1, default=str))
    issues.to_csv(out / "reports" / "data_quality_issues.csv", index=False)
    # ---- anomaly register
    reg.drop(columns=["sid", "t"]).to_csv(out / "reports" / "anomaly_register.csv", index=False)
    reg_events.to_csv(out / "reports" / "anomaly_events.csv", index=False)
    # ---- drivers
    ll.to_csv(out / "reports" / "driver_leadlag.csv", index=False)
    bl.to_csv(out / "reports" / "driver_best_lags.csv", index=False)
    sd.to_csv(out / "reports" / "drivers_selected.csv", index=False)
    classes.to_csv(out / "reports" / "series_profile.csv", index=False)
    feats.to_csv(out / "features" / "model_features_forecast_origin.csv", index=False)
    # ---- backtest
    pooled = bt["res"]["pooled"].copy()
    pooled["kind"] = pooled["model"].map(MODEL_KIND)
    pooled.to_csv(out / "reports" / "backtest_metrics.csv", index=False)
    bt["res"]["by_fold"].to_csv(out / "reports" / "backtest_metrics_by_fold.csv", index=False)
    # ---- forecast
    F, lo, md, hi = fc["F"], fc["lo"], fc["md"], fc["hi"]
    sub = make_submission(pn, cl["test"], F)
    sub.to_csv(out / "forecast" / "submission.csv", index=False)
    te = cl["test"]
    sidm = {(a, b): i for i, (a, b) in enumerate(zip(k["SKU_ID"], k["Region"]))}
    ix = np.array([sidm[key] for key in zip(te["SKU_ID"], te["Region"])])
    h = te["Date"].map(C.ym_to_t).values - T0
    det = te[["Date", "SKU_ID", "Region", "Product_Family", "Sales_Channel", "Customer_Name"]].copy()
    det["Forecast"] = sub["Units_Sold_Forecast"].values
    det["P10"] = np.maximum(np.rint(lo[ix, h]), 0).astype(int)
    det["P50"] = np.maximum(np.rint(md[ix, h]), 0).astype(int)
    det["P90"] = np.maximum(np.rint(hi[ix, h]), 0).astype(int)
    det["Unit_Price_USD"] = np.round(pm[ix, h + T0], 2)
    det["Forecast_Revenue_USD"] = (det["Forecast"] * det["Unit_Price_USD"]).round(2)
    det["Structural_Model"] = np.maximum(np.rint(fc["Fs"][ix, h]), 0).astype(int)
    det.to_csv(out / "forecast" / "forecast_detail.csv", index=False)
    # hierarchy: every level is the sum of the SKU-region forecasts below it -> coherent by construction
    hier = []
    for lvl, keys in [("Total", []), ("Product_Family", ["Product_Family"]), ("Region", ["Region"]),
                      ("Sales_Channel", ["Sales_Channel"]), ("Family x Region", ["Product_Family", "Region"]),
                      ("SKU", ["SKU_ID"])]:
        g = det.groupby(["Date"] + keys, as_index=False)[["Forecast", "Forecast_Revenue_USD"]].sum()
        g.insert(0, "Level", lvl)
        g["Node"] = g[keys].astype(str).agg(" | ".join, axis=1) if keys else "All"
        hier.append(g[["Level", "Node", "Date", "Forecast", "Forecast_Revenue_USD"]])
    hier = pd.concat(hier, ignore_index=True)
    hier.to_csv(out / "forecast" / "forecast_hierarchy.csv", index=False)
    tot = hier[hier["Level"] == "Total"]["Forecast"].sum()
    coherent = all(abs(hier[hier["Level"] == lv]["Forecast"].sum() - tot) < 1e-6 for lv in hier["Level"].unique())
    ex = exceptions_list(pn, fc, reg_events)
    ex.drop(columns=["sid"]).to_csv(out / "reports" / "planner_exceptions.csv", index=False)

    # ---- dashboard data (compact, one file per table; arrays are '|'-joined over the month index)
    dd = out / "dashboard"
    bt_abs = np.zeros((pn.S, C.H_FC)); bt_err = np.zeros((pn.S, C.H_FC)); bt_act = np.zeros((pn.S, C.H_FC))
    has_bt = np.zeros(pn.S, bool)
    for fo in bt["folds"]:
        Ff, A = fo["F"][bt["final"]], fo["A"]
        ok = ~np.isnan(A) & ~np.isnan(Ff) & fo["exists"][:, None]
        bt_abs += np.where(ok, np.abs(Ff - A), 0); bt_err += np.where(ok, Ff - A, 0); bt_act += np.where(ok, A, 0)
        has_bt |= ok.any(1)
    so_txt = {}
    reasons = sorted(pn.stockouts["reason"].unique())
    for r in pn.stockouts.itertuples():
        if r.requested <= 0 and r.shipped <= 0:
            continue
        so_txt.setdefault(r.sid, []).append(f"{r.t}:{int(r.requested)}:{int(r.shipped)}:{int(max(r.requested - r.shipped, 0))}:{reasons.index(r.reason)}:{r.listed}")
    mon = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    srows = []
    for i in range(pn.S):
        row = pn.cust[i]
        nz = np.flatnonzero(row != "")
        seg, prev = [], None
        for t in nz:
            if row[t] != prev:
                seg.append(f"{t}:{row[t]}")
                prev = row[t]
        state = ("New launch" if k["first"].iloc[i] >= T0 else "Lost account" if fit.dead[i] else
                 "Discontinued" if not k["in_test"].iloc[i] else
                 "EOL in window" if k["eol_t"].iloc[i] < C.T_ALL else "Active")
        srows.append(dict(
            series_id=i, sku=k["SKU_ID"].iloc[i], family=k["family"].iloc[i], region=k["Region"].iloc[i],
            channel=k["channel"].iloc[i], customer=(row[nz[-1]] if len(nz) else ""), customer_segments=";".join(seg),
            powertrain=k["pt"].iloc[i], first_month=int(k["first"].iloc[i]),
            last_month=int(C.T_ALL - 1 if k["in_test"].iloc[i] else k["last"].iloc[i]),
            order_cycle=ST.PATTERN_NAME[fit.pat[i]], shutdown_months=",".join(mon[m] for m in np.flatnonzero(fit.shut[i])),
            state=state, level=round(float(fit.level[i]), 2), demand_class=classes["demand_class"].iloc[i],
            units=_join(pn.U[i]), demand=_join(pn.D[i]), expected=_join(np.where(pn.status[i] > 0, fitted[i], np.nan)),
            forecast=_join(F[i]), p10=_join(lo[i]), p50=_join(md[i]), p90=_join(hi[i]),
            bt_abs=_join(bt_abs[i]) if has_bt[i] else "", bt_err=_join(bt_err[i]) if has_bt[i] else "",
            bt_act=_join(bt_act[i]) if has_bt[i] else "", stockouts=";".join(so_txt.get(i, []))))
    pd.DataFrame(srows).to_csv(dd / "series.csv", index=False)
    m = cl["master"]
    sk = pd.DataFrame({"sku": m["SKU_ID"], "description": m["SKU_Description"], "family": m["Product_Family"],
                       "business_unit": m["Business_Unit"], "size_class": m["Size_Class"],
                       "powertrain": m["Powertrain_Application"], "launch": m["Launch_Date"], "eol": m["EOL_Date"],
                       "replaces": m["Replaces_SKU"], "status": m["Lifecycle_Status"]})
    pw = price.reindex(m["SKU_ID"].values)
    for y in range(2019, 2029):
        sk[f"price_{y}"] = pw[y].values
    sk.to_csv(dd / "skus.csv", index=False)
    an = reg[["sid", "t", "type", "label", "class", "observed", "expected", "note"]].rename(
        columns={"sid": "series_id", "t": "month_index", "class": "anomaly_class"})
    an.to_csv(dd / "anomalies.csv", index=False)
    at = pd.DataFrame([dict(type=c, label=v[0], anomaly_class=v[1], action=v[2]) for c, v in AN.TYPES.items()])
    at.to_csv(dd / "anomaly_types.csv", index=False)
    reg_events.rename(columns={"cls": "anomaly_class"}).to_csv(dd / "anomaly_events.csv", index=False)
    issues.drop(columns=["kind"]).assign(kind=issues["kind"]).to_csv(dd / "dq_issues.csv", index=False)
    pd.DataFrame(cl["profile"]).to_csv(dd / "dq_files.csv", index=False)
    pd.DataFrame(cl["before_after"]).to_csv(dd / "dq_before_after.csv", index=False)
    pb = pooled.copy()
    pb["key"] = pb["key"].astype(str)
    pb["is_final"] = pb["model"] == bt["final"]
    pb.to_csv(dd / "backtest.csv", index=False)
    pd.DataFrame([dict(origin=o, first_month=C.t_to_ym(C.ym_to_t(o) + 1), last_month=C.t_to_ym(min(C.ym_to_t(o) + C.H_FC, T0 - 1)))
                  for o in C.BACKTEST_ORIGINS]).to_csv(dd / "backtest_folds.csv", index=False)
    ll.drop(columns=["fam"]).round(4).to_csv(dd / "driver_leadlag.csv", index=False)
    sd.to_csv(dd / "drivers_selected.csv", index=False)
    fam_names = dict(zip(k["fam"], k["family"]))
    el = pd.DataFrame(np.round(elast, 3), columns=C.MACRO_COLS)
    el.insert(0, "family", [fam_names[f] for f in fit.fams])
    el.to_csv(dd / "elasticity.csv", index=False)
    mc = cl["macro"].copy()
    mc["month_index"] = np.arange(len(mc))
    mc["is_forecast_window"] = mc["month_index"] >= T0
    mc.to_csv(dd / "macro.csv", index=False)
    gi = pd.DataFrame({"month_index": np.arange(C.T_ALL), "month": C.MONTHS})
    for fi, f in enumerate(fit.fams):
        gi[fam_names[f]] = np.round(fit.G[fi], 4)
    gi.to_csv(dd / "family_index.csv", index=False)
    evd = cl["events"][["Event_ID", "start_month", "end_month", "Scope_Type", "Scope_Value", "Event_Type", "Description"]].copy()
    eff = reg_events[reg_events["level"] == "event"].set_index("id")
    evd["effect"] = evd["Event_ID"].map(eff["effect"])
    evd["action"] = evd["Event_ID"].map(eff["action"])
    evd["in_forecast_window"] = evd["start_month"] >= C.FC_START
    evd.to_csv(dd / "events.csv", index=False)
    exd = ex.rename(columns={"sid": "series_id"})
    exd.to_csv(dd / "exceptions.csv", index=False)
    ov = pooled[(pooled["dim"] == "overall")].set_index("model")
    runtime = time.time() - t_start
    meta = dict(generated_at=dq["generated_at"], pipeline_version=__version__, history_start=C.HIST_START,
                history_end=C.HIST_END, forecast_start=C.FC_START, forecast_end=C.FC_END, n_history_months=T0,
                n_forecast_months=C.H_FC, n_series=pn.S, n_series_forecast=int(k["in_test"].sum()),
                final_model=bt["final"], structural_weight=bt["w"], error_correlation_rho=round(bt["rho"], 4),
                backtest_wape=round(float(ov.loc[bt["final"], "wape"]), 4), backtest_bias=round(float(ov.loc[bt["final"], "bias"]), 4),
                backtest_wape_seasonal_naive=round(float(ov.loc["Seasonal naive", "wape"]), 4),
                forecast_units_19m=int(sub["Units_Sold_Forecast"].sum()),
                forecast_revenue_19m=round(float(det["Forecast_Revenue_USD"].sum()), 0),
                history_units=float(np.nansum(pn.U)), history_unconstrained_units=float(np.nansum(pn.D)),
                lost_sales_units=float(np.nansum(pn.D) - np.nansum(pn.U)), hierarchy_coherent=bool(coherent),
                anomalies=int(len(reg)), dq_issue_types=int(len(issues)), runtime_seconds=round(runtime, 1),
                surcharge_start=C.SURCHARGE["start"], surcharge_end=C.SURCHARGE["end"], surcharge_factor=C.SURCHARGE["factor"],
                stockout_reasons="|".join(reasons), kappa=round(fit.kappa, 3),
                ev_elasticity_ice=round(fit.gamma.get("ICE", 0), 5), ev_elasticity_ev=round(fit.gamma.get("EV", 0), 5),
                launch_ramp=_join(fit.ramp, 2), phase_out=_join(fit.phase_out, 2),
                lny_effect=round(float(fit.theta[C.REGIONS.index("Asia Pacific")]), 3),
                ramadan_effect=round(float(fit.theta[C.REGIONS.index("Middle East & Africa")]), 3),
                planned_shutdown_multiplier=round(float(fit.diag["event_effects"].get("EV-062", np.nan)), 3))
    pd.DataFrame({"key": list(meta), "value": [str(v) for v in meta.values()]}).to_csv(dd / "meta.csv", index=False)
    (out / "reports" / "run_summary.json").write_text(json.dumps(meta, indent=1))
    return meta, sub, det, ex


def run(raw_dir: Path = C.RAW, out_dir: Path = C.OUT, with_gbm: bool = True, log=print) -> dict:
    t0 = time.time()
    log("[1/6] cleaning raw files")
    cl = stage_clean(Path(raw_dir), log)
    log("[2/6] demand panel and unconstrained demand")
    pn = PN.build_panel(cl["train"], cl["test"], cl["master"], cl["stock"], cl["macro"], cl["events"])
    log(f"  {pn.S:,} SKU-region series; shipped {np.nansum(pn.U):,.0f} units, unconstrained demand {np.nansum(pn.D):,.0f}")
    log("[3/6] rolling-origin backtest (19-month horizon)")
    bt = stage_backtest(pn, with_gbm, log)
    log("[4/6] final fit and forecast 2026-11 .. 2028-05")
    fc = stage_forecast(pn, bt, with_gbm, log)
    log("[5/6] anomaly register, drivers, features")
    reg, reg_events, exp = AN.build_register(pn, fc["fit"], cl["train"], cl["master"])
    fam_names = dict(zip(pn.keys["fam"], pn.keys["family"]))
    ll = DR.leadlag_table(fc["fit"], cl["macro"], fam_names)
    bl = DR.best_lags(ll)
    sd = DR.selected_drivers(fc["fit"], fam_names, bl)
    elast = DR.elasticity_matrix(fc["fit"])
    classes = M.intermittency_class(pn.D, pn.keys["first"].values, C.T_HIST)
    fit = fc["fit"]
    classes.insert(0, "SKU_ID", pn.keys["SKU_ID"].values)
    classes.insert(1, "Region", pn.keys["Region"].values)
    classes["order_cycle"] = [ST.PATTERN_NAME[p] for p in fit.pat]
    classes["shutdown_months"] = [",".join(str(m + 1) for m in np.flatnonzero(r)) for r in fit.shut]
    classes["lost_account"] = fit.dead
    classes["level_monthly_units"] = np.round(fit.level, 2)
    classes["level_window_start"] = [C.t_to_ym(t) for t in fit.regime]
    classes["level_window_reason"] = fit.regime_why
    feats = M.gbm_features(pn, C.T_HIST, C.H_FC)
    feats.insert(0, "SKU_ID", pn.keys["SKU_ID"].values[feats["sid"].values])
    feats.insert(1, "Region", pn.keys["Region"].values[feats["sid"].values])
    feats.insert(2, "Date", feats["t"].map(C.t_to_ym))
    feats = feats.drop(columns=["sid", "t"])
    log("[6/6] writing outputs")
    meta, sub, det, ex = write_outputs(Path(out_dir), cl, pn, bt, fc, reg, reg_events, exp, ll, bl, sd, elast,
                                       classes, feats, t0, log)
    log(f"done in {time.time() - t0:.0f}s - backtest WAPE {meta['backtest_wape']:.1%} (seasonal naive "
        f"{meta['backtest_wape_seasonal_naive']:.1%}), bias {meta['backtest_bias']:+.1%}; "
        f"19-month forecast {meta['forecast_units_19m']:,} units")
    return dict(meta=meta, cl=cl, pn=pn, bt=bt, fc=fc, reg=reg, reg_events=reg_events, submission=sub, detail=det,
                exceptions=ex)
