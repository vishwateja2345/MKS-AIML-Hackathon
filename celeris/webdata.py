"""Exports the pipeline outputs as a compact data pack for the web control tower.

    python -m celeris.webdata        writes outputs/web/data.json and outputs/web/arrays.bin

data.json holds dictionaries, columnar tables and headline facts. arrays.bin holds little-endian float32 arrays
(series x month) whose layout is described in data.json["arrays"]. Every number comes from a file under outputs/, so
the control tower never shows a figure that the pipeline did not write.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

WEB_DIR = C.OUT_DIR / "web"
FORMAT_VERSION = 1
MEMBERS = ["ours", "fable_structural", "astra_dynamic_factors", "astra_cadence"]
BT_ARRAYS = {"b_act": "Actual", "b_final": "Final", "b_naive": "naive_seasonal", "b_ours": "ours",
             "b_fable": "fable_structural", "b_dfm": "astra_dynamic_factors", "b_cad": "astra_cadence"}


def _read(path: Path, **kw) -> pd.DataFrame:
    return pd.read_parquet(path, **kw) if path.suffix == ".parquet" else pd.read_csv(path, **kw)


def _clean(v):
    """JSON-safe scalar: NaN -> None, numpy numbers -> python numbers."""
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else round(float(v), 6)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def _col(values) -> list:
    return [_clean(v) for v in values]


def _codes(values, order: list[str] | None = None) -> tuple[list[int], list[str]]:
    s = pd.Series(values).astype("string").fillna("")
    cats = list(order) if order is not None else sorted(set(s))
    idx = {c: i for i, c in enumerate(cats)}
    return [idx.get(v, -1) for v in s], cats


def _month_codes(values, months: list[str]) -> list[int]:
    idx = {m: i for i, m in enumerate(months)}
    return [idx.get(str(v)[:7], -1) if isinstance(v, str) or pd.notna(v) else -1 for v in values]


def build() -> tuple[dict, np.ndarray]:
    t0 = time.time()
    hist = _read(C.CLEAN_DIR / ("demand_history.parquet" if (C.CLEAN_DIR / "demand_history.parquet").exists()
                                else "history_clean.parquet"),
                 columns=["Date", "Product_Family", "SKU_ID", "Region", "Sales_Channel", "Customer_Name", "Units_Sold",
                          "Unit_Price_USD", "Revenue_USD", "Demand_Unconstrained", "Lost_Units", "Stockout_Flag"])
    fc = _read(C.FORECAST_DIR / "forecast_detail.parquet")
    bt = _read(C.BACKTEST_DIR / "backtest_predictions.parquet")
    master = _read(C.CLEAN_DIR / "sku_master_clean.csv")
    prof = _read(C.ANOMALY_DIR / "series_profile.csv")

    # ---- calendar -------------------------------------------------------------------------------------------
    months = [str(p) for p in pd.period_range(C.HIST_START, C.FC_END, freq="M")]
    n_hist = months.index(C.HIST_END) + 1
    n_fc = len(months) - n_hist
    assert n_fc == C.HORIZON, (n_fc, C.HORIZON)
    mi = {m: i for i, m in enumerate(months)}

    # ---- series ---------------------------------------------------------------------------------------------
    keys = pd.concat([hist[["SKU_ID", "Region"]], fc[["SKU_ID", "Region"]], bt[["SKU_ID", "Region"]],
                      prof[["SKU_ID", "Region"]]]).drop_duplicates().sort_values(["SKU_ID", "Region"]).reset_index(drop=True)
    n = len(keys)
    midx = pd.MultiIndex.from_frame(keys)

    def sidx(df):
        return midx.get_indexer(pd.MultiIndex.from_arrays([df.SKU_ID, df.Region]))

    sku_ids = sorted(set(master.SKU_ID) | set(keys.SKU_ID))
    sku_pos = {s: i for i, s in enumerate(sku_ids)}
    fam_of_sku = dict(zip(master.SKU_ID, master.Product_Family))
    for df in (hist, fc, bt):
        fam_of_sku.update({k: v for k, v in zip(df.SKU_ID, df.Product_Family) if k not in fam_of_sku})
    families = sorted(set(fam_of_sku.values()))
    regions = list(C.REGIONS)
    channels = list(C.CHANNELS)
    last_h = hist.sort_values("Date").drop_duplicates(["SKU_ID", "Region"], keep="last").set_index(["SKU_ID", "Region"])
    first_f = fc.sort_values("Date").drop_duplicates(["SKU_ID", "Region"], keep="first").set_index(["SKU_ID", "Region"])
    cust_s = pd.Series(midx.map(lambda k: (first_f.Customer_Name.get(k) if k in first_f.index else None)
                                or (last_h.Customer_Name.get(k) if k in last_h.index else None)), dtype="string")
    chan_s = pd.Series(midx.map(lambda k: (first_f.Sales_Channel.get(k) if k in first_f.index else None)
                                or (last_h.Sales_Channel.get(k) if k in last_h.index else None)), dtype="string")
    customers = sorted(set(cust_s.dropna()) | set(hist.Customer_Name.dropna()))
    pw_of = dict(zip(master.SKU_ID, master.Powertrain_Application))
    powertrains = ["EV", "ICE", "Universal"]
    classes = ["Smooth", "Erratic", "Intermittent", "Lumpy"]
    cls_map = {}
    for df in (bt, fc):
        cls_map.update({(a, b): c for a, b, c in zip(df.SKU_ID, df.Region, df.Intermittency_Class)})
    p = prof.set_index(["SKU_ID", "Region"])
    cls_s = [p.Intermittency_Class.get(k) if k in p.index else cls_map.get(k) for k in midx]
    cycles = sorted(set(prof.Ordering_Cycle.dropna()) | set(prof.Cycle_Last_12m.dropna()))
    has_f = np.zeros(n, np.int8)
    has_f[sidx(fc)] = 1
    has_h = np.zeros(n, np.int8)
    has_h[sidx(hist)] = 1

    def prof_col(name, default=np.nan):
        return [p[name].get(k, default) if k in p.index else default for k in midx]

    series = {
        "n": n,
        "sku": [sku_pos[s] for s in keys.SKU_ID],
        "region": _codes(keys.Region, regions)[0],
        "family": _codes([fam_of_sku.get(s) for s in keys.SKU_ID], families)[0],
        "channel": _codes(chan_s, channels)[0],
        "customer": _codes(cust_s, customers)[0],
        "powertrain": _codes([pw_of.get(s) for s in keys.SKU_ID], powertrains)[0],
        "cls": _codes(cls_s, classes)[0],
        "hasH": has_h.tolist(), "hasF": has_f.tolist(),
        "mean12": _col(prof_col("Mean_Last_12m")), "meanPrev12": _col(prof_col("Mean_Prev_12m")),
        "zero12": _col(prof_col("Zero_Share_Last_12m")), "zero": _col(prof_col("Zero_Share")),
        "cycle": _codes(prof_col("Ordering_Cycle", None), cycles)[0], "cycle12": _codes(prof_col("Cycle_Last_12m", None), cycles)[0],
        "nCycle": _col(prof_col("N_Cycle_Changes", 0)),
        "lostAcct": [int(bool(v)) if pd.notna(v) else 0 for v in prof_col("Lost_Account", False)],
        "switches": _col(prof_col("Customer_Switches", 0)),
        "lastSwitch": _month_codes(prof_col("Last_Switch_Date", None), months),
        "prevCust": _codes(prof_col("Previous_Customer", None), customers)[0],
        "adi": _col(prof_col("ADI")), "cv2": _col(prof_col("CV2")),
        "first": _month_codes(prof_col("First_Month", None), months), "last": _month_codes(prof_col("Last_Month", None), months),
    }

    # ---- arrays ---------------------------------------------------------------------------------------------
    arrays: dict[str, np.ndarray] = {}
    s_h, m_h = sidx(hist), pd.Index(months).get_indexer(hist.Date)
    for name, col in (("h_ship", "Units_Sold"), ("h_dem", "Demand_Unconstrained"), ("h_lost", "Lost_Units"),
                      ("h_revship", "Revenue_USD")):
        a = np.full((n, n_hist), np.nan, np.float32)
        a[s_h, m_h] = hist[col].to_numpy(np.float32)
        arrays[name] = a
    a = np.full((n, n_hist), np.nan, np.float32)
    a[s_h, m_h] = (hist.Demand_Unconstrained * hist.Unit_Price_USD).to_numpy(np.float32)
    arrays["h_revdem"] = a
    a = np.full((n, n_hist), np.nan, np.float32)
    flag = hist.Stockout_Flag.fillna("").map({"": 0, "recorded": 1, "inferred": 2, "catch_up": 3}).fillna(0)
    a[s_h, m_h] = flag.to_numpy(np.float32)
    arrays["h_flag"] = a
    s_f, m_f = sidx(fc), pd.Index(months).get_indexer(fc.Date) - n_hist
    assert (m_f >= 0).all() and (m_f < n_fc).all()
    for name, col in (("f_p10", "P10"), ("f_p50", "P50"), ("f_p90", "P90"), ("f_rev10", "Revenue_P10_USD"),
                      ("f_rev50", "Revenue_P50_USD"), ("f_rev90", "Revenue_P90_USD")):
        a = np.zeros((n, n_fc), np.float32)
        a[s_f, m_f] = fc[col].to_numpy(np.float32)
        arrays[name] = a
    s_b = sidx(bt)
    o_b = pd.Index(C.BACKTEST_ORIGINS).get_indexer(bt.Origin)
    assert (o_b >= 0).all()
    h_b = bt.h.to_numpy() - 1
    for name, col in BT_ARRAYS.items():
        a = np.full((n, len(C.BACKTEST_ORIGINS), C.HORIZON), np.nan, np.float32)
        a[s_b, o_b, h_b] = bt[col].to_numpy(np.float32)
        arrays[name] = a
    # month of every backtest cell: origin month + h
    bt_month = np.array([[mi[str(pd.Period(o, "M") + h + 1)] for h in range(C.HORIZON)] for o in C.BACKTEST_ORIGINS], np.int16)

    descr, off = {}, 0
    for name, a in arrays.items():
        descr[name] = {"off": off, "shape": list(a.shape)}
        off += a.size
    blob = np.concatenate([a.astype("<f4").ravel() for a in arrays.values()])

    # ---- calibrated aggregate bands -------------------------------------------------------------------------
    agg = _read(C.FORECAST_DIR / "forecast_aggregates.csv").sort_values(["Level", "Key", "Date"])
    bands: dict = {}
    for (lvl, key), g in agg.groupby(["Level", "Key"]):
        p50 = g.P50.replace(0, np.nan)
        bands.setdefault(lvl, {})[key] = [_col((g.P10 / p50).fillna(1)), _col((g.P90 / p50).fillna(1))]

    # ---- tables ---------------------------------------------------------------------------------------------
    reg = _read(C.ANOMALY_DIR / "anomaly_register.csv")
    ok = (reg.SKU_ID.notna() & reg.Region.notna()).to_numpy()
    s_reg = np.full(len(reg), -1, np.int64)
    s_reg[ok] = sidx(reg[ok])
    cat_c, cats = _codes(reg.Category)
    typ_c, types = _codes(reg.Type)
    act_c, acts = _codes(reg.Action)
    anomalies = {
        "n": len(reg), "cats": cats, "types": types, "actions": acts,
        "id": reg.Anomaly_ID.tolist(), "m": _month_codes(reg.Date, months),
        "sku": [sku_pos.get(s, -1) if isinstance(s, str) else -1 for s in reg.SKU_ID],
        "region": _codes(reg.Region, regions)[0], "family": _codes(reg.Product_Family, families)[0],
        "customer": _codes(reg.Customer_Name, customers)[0], "channel": _codes(reg.Sales_Channel, channels)[0],
        "cat": cat_c, "type": typ_c, "obs": _col(reg.Units_Observed), "exp": _col(reg.Units_Expected),
        "reason": reg.Reason.fillna("").tolist(), "action": act_c, "event": reg.Event_ID.fillna("").tolist(),
        "err": reg.Is_Error.astype(int).tolist(), "s": s_reg.tolist(),
    }
    dq = _read(C.DQ_DIR / "dq_issues.csv")
    f_c, dq_files = _codes(dq.File)
    t_c, dq_types = _codes(dq.Issue_Type)
    c_c, dq_cats = _codes(dq.Category)
    s_c, dq_sev = _codes(dq.Severity)
    a_c, dq_acts = _codes(dq.Action)
    fld_c, dq_fields = _codes(dq.Field)
    dat_c, dq_dates = _codes(dq.Date)
    sk_c, dq_skus = _codes(dq.SKU_ID)
    rg_c, dq_regs = _codes(dq.Region)
    dq_tab = {"n": len(dq), "files": dq_files, "types": dq_types, "cats": dq_cats, "sev": dq_sev, "actions": dq_acts,
              "fields": dq_fields, "dates": dq_dates, "skus": dq_skus, "regions": dq_regs,
              "file": f_c, "type": t_c, "cat": c_c, "severity": s_c, "action": a_c, "field": fld_c, "date": dat_c,
              "sku": sk_c, "region": rg_c, "record": dq.Record_ID.fillna("").tolist(),
              "before": dq.Value_Before.fillna("").astype(str).tolist(), "after": dq.Value_After.fillna("").astype(str).tolist(),
              "rows": _col(dq.Rows)}
    dq_sum = _read(C.DQ_DIR / "dq_summary.csv")
    dq_report = json.loads((C.DQ_DIR / "dq_report.json").read_text(encoding="utf-8"))
    so = _read(C.CLEAN_DIR / "stockouts_clean.csv")
    r_c, so_reasons = _codes(so.Reason)
    stockouts = {"n": len(so), "reasons": so_reasons, "m": _month_codes(so.Date, months),
                 "s": [int(i) for i in midx.get_indexer(pd.MultiIndex.from_arrays([so.SKU_ID, so.Region]))],
                 "requested": _col(so.Requested_Units), "carried": _col(so.Carried_In_Units), "shipped": _col(so.Shipped_Units),
                 "backordered": _col(so.Backordered_Units), "lost": _col(so.Lost_Units), "fill": _col(so.Fill_Rate_Pct),
                 "days": _col(so.Stockout_Days), "reason": r_c}
    ex = _read(C.FORECAST_DIR / "exceptions.csv")
    et_c, ex_types = _codes(ex.Exception_Type)
    exceptions = {"n": len(ex), "types": ex_types, "sku": [sku_pos[s] for s in ex.SKU_ID],
                  "s": [int(i) for i in sidx(ex)], "type": et_c, "detail": ex.Detail.fillna("").tolist(),
                  "units": _col(ex.Units_At_Stake), "priority": _col(ex.Priority)}
    lp = _read(C.FORECAST_DIR / "lifecycle_plan.csv")
    lifecycle = {"n": len(lp), "sku": [sku_pos[s] for s in lp.SKU_ID], "role": lp.Role.tolist(), "pair": lp.Pair.tolist(),
                 "launch": lp.Launch.fillna("").tolist(), "eol": lp.EOL.fillna("").tolist(), "m": _month_codes(lp.Date, months),
                 "p50": _col(lp.P50)}
    st_c, statuses = _codes(master.Lifecycle_Status)
    mst = master.drop_duplicates("SKU_ID").set_index("SKU_ID").reindex(sku_ids)

    def text(col):
        return mst[col].fillna("").astype(str).tolist()

    skus = {"n": len(sku_ids), "id": sku_ids, "desc": text("SKU_Description"), "size": text("Size_Class"),
            "family": _codes([fam_of_sku.get(s) for s in sku_ids], families)[0],
            "powertrain": _codes([pw_of.get(s) for s in sku_ids], powertrains)[0],
            "status": _codes(mst.Lifecycle_Status, statuses)[0], "statuses": statuses,
            "effLaunch": text("Effective_Launch"), "effEol": text("Effective_EOL"),
            "replaces": [sku_pos.get(s, -1) if isinstance(s, str) else -1 for s in mst.Replaces_SKU]}
    met = _read(C.BACKTEST_DIR / "backtest_metrics.csv")
    lv_c, mlevels = _codes(met.Level)
    me_c, mmethods = _codes(met.Method)
    metrics = {"n": len(met), "levels": mlevels, "methods": mmethods, "level": lv_c, "method": me_c,
               "key": met.Key.astype(str).tolist(), "wape": _col(met.WAPE), "bias": _col(met.Bias), "actual": _col(met.Actual),
               "N": _col(met.N)}
    macro = _read(C.CLEAN_DIR / "macro_clean.csv")
    ind = [c for c in macro.columns if c not in ("Date", "Year", "Month", "Is_Forecast_Window")]
    macro_d = {"names": ind, "values": [_col(macro.set_index("Date").reindex(months)[c]) for c in ind]}
    ll = _read(C.DRIVERS_DIR / "macro_leadlag.csv")
    best = _read(C.DRIVERS_DIR / "macro_best_lag.csv")
    sens = _read(C.DRIVERS_DIR / "macro_sensitivity.csv")
    roll = _read(C.DRIVERS_DIR / "macro_rolling_lags.csv")
    ev = _read(C.DRIVERS_DIR / "ev_shift.csv")
    imp = _read(C.DRIVERS_DIR / "feature_importance.csv").head(30)
    eff = _read(C.DRIVERS_DIR / "event_effects.csv")
    ev_c = _read(C.CLEAN_DIR / "events_clean.csv").set_index("Event_ID")
    drivers = {
        "indicators": ind, "periods": sorted(ll.Period.unique()),
        "leadlag": {"family": _codes(ll.Product_Family, ["All families"] + families)[0], "ind": _codes(ll.Indicator, ind)[0],
                    "lag": ll.Lag.tolist(), "period": _codes(ll.Period, sorted(ll.Period.unique()))[0], "corr": _col(ll.Corr)},
        "best": {"family": _codes(best.Product_Family, ["All families"] + families)[0], "ind": _codes(best.Indicator, ind)[0],
                 "lag": best.Best_Lag.tolist(), "corr": _col(best.Best_Corr), "early": _col(best.Best_Lag_Early),
                 "late": _col(best.Best_Lag_Late), "lagStable": best.Lag_Stable.astype(int).tolist(),
                 "signStable": best.Sign_Stable.astype(int).tolist(), "rolling": best.Rolling_Lags.fillna("").tolist()},
        "sens": {"family": _codes(sens.Product_Family, ["All families"] + families)[0], "ind": _codes(sens.Indicator, ind)[0],
                 "lag": sens.Lag.tolist(), "elasticity": _col(sens.Elasticity), "se": _col(sens.Std_Error), "r2": _col(sens.R2),
                 "partialR2": _col(sens.Partial_R2), "n": sens.N.tolist(), "leading": sens.Is_Leading_Indicator.astype(int).tolist()},
        "rolling": {"family": _codes(roll.Product_Family, ["All families"] + families)[0], "ind": _codes(roll.Indicator, ind)[0],
                    "end": _month_codes(roll.Window_End, months), "lag": roll.Best_Lag.tolist(), "corr": _col(roll.Corr)},
        "evShift": {"m": _month_codes(ev.Date, months), "pw": _codes(ev.Powertrain_Application, powertrains)[0],
                    "units": _col(ev.Units), "share": _col(ev.Share), "adoption": _col(ev.EV_Adoption_Index)},
        "importance": {"feature": imp.Feature.tolist(), "value": _col(imp.Importance)},
    }
    events = []
    for r in eff.itertuples():
        c = ev_c.loc[r.Event_ID] if r.Event_ID in ev_c.index else None
        events.append({"id": r.Event_ID, "type": r.Event_Type, "scopeType": r.Scope_Type, "scope": r.Scope_Value,
                       "start": mi.get(str(r.Start)[:7], -1), "end": mi.get(str(r.End)[:7], -1) if isinstance(r.End, str) else -1,
                       "desc": r.Description, "inForecast": int(bool(r.In_Forecast_Window)), "ratio": _clean(r.Ratio_To_Level),
                       "ratioShipped": _clean(r.Ratio_To_Level_Shipped), "next": _clean(r.Ratio_Next_Month), "effect": r.Effect,
                       "rows": _clean(r.Rows), "day": int(bool(c.Day_Level)) if c is not None else 0})
    summary = json.loads((C.FORECAST_DIR / "forecast_summary.json").read_text(encoding="utf-8"))
    dq_facts = {"quality": dq_report["quality_before_after"], "checks": dq_report["checks"], "files": dq_report.get("files"),
                "byFile": dq_report.get("issues_by_file"), "byCategory": dq_report.get("issues_by_category"),
                "summary": {"file": dq_sum.File.tolist(), "category": dq_sum.Category.tolist(), "issue": dq_sum.Issue_Type.tolist(),
                            "action": dq_sum.Action.tolist(), "severity": dq_sum.Severity.tolist(),
                            "rows": dq_sum.Rows_Affected.tolist()}}
    data = {
        "meta": {"version": FORMAT_VERSION, "generated": time.strftime("%Y-%m-%d %H:%M:%S"), "months": months, "nHist": n_hist,
                 "nFc": n_fc, "origins": list(C.BACKTEST_ORIGINS), "horizon": C.HORIZON, "btMonth": bt_month.tolist(),
                 "members": MEMBERS, "lastHist": months[n_hist - 1]},
        "dims": {"family": families, "region": regions, "channel": channels, "customer": customers, "powertrain": powertrains,
                 "cls": classes, "cycle": cycles, "sku": sku_ids},
        "series": series, "skus": skus, "arrays": descr, "bands": bands, "metrics": metrics, "macro": macro_d,
        "drivers": drivers, "events": events, "anomalies": anomalies, "dq": dq_tab, "stockouts": stockouts,
        "exceptions": exceptions, "lifecycle": lifecycle, "facts": {"forecast": summary, "dq": dq_facts},
        "priceIncrease": {str(k): v for k, v in C.PRICE_INCREASE_PCT.items()},
    }
    info = {"series": n, "months": len(months), "seconds": round(time.time() - t0, 1), "arrays_mb": round(blob.nbytes / 1e6, 1)}
    return data, blob, info


def export(verbose: bool = True) -> dict:
    data, blob, info = build()
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    (WEB_DIR / "data.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    (WEB_DIR / "arrays.bin").write_bytes(blob.tobytes())
    if C.SUBMISSION_PATH.exists():
        shutil.copyfile(C.SUBMISSION_PATH, WEB_DIR / "submission.csv")
    info["json_mb"] = round((WEB_DIR / "data.json").stat().st_size / 1e6, 1)
    if verbose:
        print(f"  web data pack: {info['series']} series, {info['months']} months, arrays {info['arrays_mb']} MB, "
              f"json {info['json_mb']} MB, {info['seconds']}s", flush=True)
    return info


if __name__ == "__main__":
    export()
