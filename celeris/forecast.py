"""Stage 4 - production forecast (Workstream 4).

  1. Rolling-origin backtest of the baselines and the final recipe (19-month horizon, 5 origins).
  2. Final model refitted at origin 2026-10, forecasting 2026-11 .. 2028-05 for every series
     (recipe in celeris/models/recipe.py: a stack of our 6-learner LightGBM ensemble x a correction for the family macro
     path, EV / ICE adoption and long-window levels, the Fable structural model and the Astra dynamic-factor and cadence
     models; correction coefficients and stack weights are fitted on earlier origins only).
  3. Lifecycle and business rules:
       - planned launches with no history (PMP-020, PTC-029, THM-012): predecessor regional level (Replaces_SKU)
         x launch ramp learned from the six past replacements,
       - predecessors: the model already learns the run-down to EOL from months-to-EOL; zero after EOL (rule 5),
       - lost accounts (no order for >= 10 months up to 2026-10): 0,
       - known future event: Orion Driveline North America retooling Jul-Aug 2027 (EV-062), scaled by the
         effect of the closest past analogue (Nexon Europe strike, EV-038) on the model's own backtest forecasts.
  4. P10 / P50 / P90 per row from backtest residual quantiles by intermittency class, horizon bucket and forecast
     size; aggregate bands calibrated per hierarchy level.
  5. Integer P50 (models/lastmile.py): model rows below a fitted threshold (3 units) become 0, the rest is
     rounded half up. Bottom-up reconciliation: every aggregate is the sum of its integer SKU-region forecasts.
  6. Planner outputs: procurement plan (P90), exceptions, lifecycle plan.

Run:  python -m celeris.forecast            (uses cached backtest predictions when present)
      python -m celeris.forecast --fresh    (recompute every backtest, calibration fit and the final fit)
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from . import config as C
from .backtest import attach_attributes, eval_frame, load_preds, run_backtest, score, wape, bias
from .data import load_test, load_master, load_history, load_demand
from .models import baselines as B
from .models import lastmile, recipe, stack
from .panel import Panel, get_panel

H = C.HORIZON
HB_BINS = [0, 3, 6, 12, 19]
HB_LABELS = ["1-3", "4-6", "7-12", "13-19"]
BASELINE_SET = ["naive_seasonal", "ma12", "seasonal_ma", "tsb", "croston_sba", "ets_damped"]


# --------------------------------------------------------------------------------------
# backtest
# --------------------------------------------------------------------------------------
def backtest(p: Panel, fresh: bool = False) -> pd.DataFrame:
    names = []
    for n in BASELINE_SET:
        path = C.BACKTEST_DIR / f"preds_{n}.parquet"
        if fresh or not path.exists():
            run_backtest(B.BASELINES[n], n, panel=p)
        names.append(n)
    for n, fn in recipe.BACKTEST_COMPONENTS.items():
        path = C.BACKTEST_DIR / f"preds_{n}.parquet"
        if fresh or not path.exists():
            run_backtest(fn, n, panel=p)
        names.append(n)
    recipe.calibrate(p, fresh=fresh)          # member forecasts at the extra calibration origins (cached)
    recipe.ensure_external(fresh=fresh)       # Fable / Astra forecasts at every calibration origin (cached)
    res = load_preds(names, p)
    res["final"], comps = recipe.combine_backtest(p, res, parts=True)
    for c in comps.columns:                   # ours, fable_structural, ...: reported next to the stack
        res[c] = comps[c]
    return res


# --------------------------------------------------------------------------------------
# intervals
# --------------------------------------------------------------------------------------
SIZE_EDGES = [5.0, 15.0, 30.0, 60.0]          # forecast-size buckets (units/month): relative noise shrinks with size
SIZE_LABELS = ["<5", "5-15", "15-30", "30-60", "60+"]
Q_KEYS = ["Intermittency_Class", "hb", "sz"]


def _size_bucket(x) -> pd.Series:
    return pd.Series(pd.cut(np.asarray(x, float), [-np.inf] + SIZE_EDGES + [np.inf], labels=SIZE_LABELS).astype(str))


def residual_quantiles(res: pd.DataFrame, col: str = "final", qs=(0.1, 0.9)) -> pd.DataFrame:
    """Quantiles of (actual+1)/(forecast+1) by intermittency class x horizon bucket x forecast size."""
    r = res.assign(hb=pd.cut(res.h, HB_BINS, labels=HB_LABELS).astype(str),
                   sz=_size_bucket(res[col]).values, ratio=(res.actual + 1) / (res[col] + 1))
    q = r.groupby(Q_KEYS).ratio.quantile(list(qs)).unstack()
    q.columns = [f"q{int(x * 100)}" for x in qs]
    return q


def interval_coverage(res: pd.DataFrame, col: str = "final") -> dict:
    """Out-of-sample check: quantiles from earlier folds applied to the last fold."""
    last_o = sorted(res.Origin.unique())[-1]
    early, last = res[res.Origin != last_o], res[res.Origin == last_o].copy()
    q = residual_quantiles(early, col)
    last["hb"] = pd.cut(last.h, HB_BINS, labels=HB_LABELS).astype(str)
    last["sz"] = _size_bucket(last[col]).values
    last = last.join(q, on=Q_KEYS)
    lo = (last[col] + 1) * last.q10 - 1
    hi = (last[col] + 1) * last.q90 - 1
    inside = (last.actual >= lo) & (last.actual <= hi)
    return {"fold": last_o, "coverage_p10_p90": float(inside.mean()),
            "share_below_p10": float((last.actual < lo).mean()), "share_above_p90": float((last.actual > hi).mean()),
            "coverage_by_size": last.assign(c=inside).groupby("sz").c.mean().round(3).to_dict()}


def aggregate_bands(res: pd.DataFrame, col: str = "final") -> dict:
    """Ratio quantiles of actual/forecast for aggregates (they are much tighter than row-level bands)."""
    out = {}
    levels = {"Total": [], "Product_Family": ["Product_Family"], "Region": ["Region"],
              "Sales_Channel": ["Sales_Channel"], "Family_Region": ["Product_Family", "Region"],
              "Customer_Name": ["Customer_Name"]}
    r = res.assign(hb=pd.cut(res.h, HB_BINS, labels=HB_LABELS).astype(str))
    for lvl, keys in levels.items():
        a = r.groupby(["Origin", "Date", "hb"] + keys)[["actual", col]].sum().reset_index()
        a = a[a[col] > 0]
        rr = (a.actual / a[col])
        q = a.assign(r=rr).groupby("hb").r.quantile([0.1, 0.5, 0.9]).unstack()
        q.columns = ["r10", "r50", "r90"]
        out[lvl] = q
    return out


# --------------------------------------------------------------------------------------
# lifecycle helpers
# --------------------------------------------------------------------------------------
def replacement_curves(p: Panel) -> tuple[pd.Series, pd.Series, list[dict]]:
    """Successor ramp and predecessor run-down from past Replaces_SKU transitions, relative to the
    predecessor's total monthly level over the 12 months before the successor launched."""
    sm = load_master()
    Ytot = pd.DataFrame(np.nan_to_num(p.Yu), columns=p.months).groupby(p.att.SKU_ID.values).sum()
    ramps, runs, pairs = [], [], []
    for r in sm[sm.Replaces_SKU.notna()].itertuples():
        L = r.Effective_Launch
        if L not in p.mpos or p.mpos[L] > p.T_end or r.Replaces_SKU not in Ytot.index:
            continue
        li = p.mpos[L]
        pred = Ytot.loc[r.Replaces_SKU].values
        succ = Ytot.loc[r.SKU_ID].values if r.SKU_ID in Ytot.index else np.zeros(p.M)
        lvl = pred[max(0, li - 12):li].mean()
        if lvl <= 0:
            continue
        for k in range(0, min(30, p.T_end - li + 1)):
            ramps.append((r.SKU_ID, k, succ[li + k] / lvl))
        eol = sm.set_index("SKU_ID").Effective_EOL.get(r.Replaces_SKU)
        if isinstance(eol, str) and eol in p.mpos:
            for k in range(0, p.mpos[eol] - li + 1):
                runs.append((r.Replaces_SKU, k, pred[li + k] / lvl))
        pairs.append(dict(Successor=r.SKU_ID, Predecessor=r.Replaces_SKU, Launch=L, Predecessor_EOL=eol,
                          Predecessor_Level=lvl,
                          Successor_Level_Months_6_17=float(succ[li + 6:li + 18].mean()) if li + 18 <= p.T_end + 1
                          else float("nan")))
    ramp = pd.DataFrame(ramps, columns=["SKU", "k", "r"]).groupby("k").r.median()
    ramp = ramp.rolling(3, center=True, min_periods=1).mean()
    rund = pd.DataFrame(runs, columns=["SKU", "k", "r"]).groupby("k").r.median()
    return ramp, rund, pairs


def apply_lifecycle(p: Panel, fc: pd.DataFrame) -> pd.DataFrame:
    """fc has columns s, t, Date, SKU_ID, Region, P50 (+ notes); returns the adjusted frame."""
    sm = load_master().set_index("SKU_ID")
    ramp, rund, pairs = replacement_curves(p)
    T = p.T_end
    fc = fc.copy()
    fc["Note"] = fc.get("Note", "")
    # region weights for a new SKU: share of the predecessor's demand by region over the last 12 months,
    # restricted to the successor's test regions (fallback: family-region average size)
    hist12 = pd.DataFrame({"SKU_ID": p.att.SKU_ID, "Region": p.att.Region,
                           "lvl": np.nanmean(np.where(p.active[:, T - 11:T + 1], p.Yu[:, T - 11:T + 1], np.nan), axis=1)})
    famreg = hist12.assign(fam=p.family).groupby(["fam", "Region"]).lvl.mean()
    for sku in sm.index[sm.Lifecycle_Status.eq("Planned Launch")]:
        pred = sm.at[sku, "Replaces_SKU"]
        L = p.mpos[sm.at[sku, "Effective_Launch"]]
        pred_lvl = float(np.nansum(np.nanmean(np.where(p.active[p.att.SKU_ID.eq(pred).values, T - 11:T + 1],
                                                       p.Yu[p.att.SKU_ID.eq(pred).values, T - 11:T + 1], np.nan),
                                              axis=1)))
        sel = fc.SKU_ID.eq(sku)
        regs = sorted(fc.loc[sel, "Region"].unique())
        fam = sm.at[sku, "Product_Family"]
        pl = hist12[hist12.SKU_ID.eq(pred)].set_index("Region").lvl
        w = np.array([pl.get(r, np.nan) if np.isfinite(pl.get(r, np.nan)) else famreg.get((fam, r), 1.0)
                      for r in regs], dtype=float)
        w = np.where(np.isfinite(w) & (w > 0), w, np.nanmean(w[np.isfinite(w)]) if np.isfinite(w).any() else 1.0)
        # the successor sells in fewer regions than the predecessor: it inherits each region's own level
        for r_, wt in zip(regs, w):
            rs = sel & fc.Region.eq(r_)
            k = fc.loc[rs, "t"].values - L
            rv = np.array([ramp.get(int(min(x, ramp.index.max())), ramp.iloc[-1]) for x in np.maximum(k, 0)])
            fc.loc[rs, "P50"] = np.where(k >= 0, rv * wt, 0.0)
            fc.loc[rs, "Method"] = "Launch analogue (Replaces_SKU)"
            fc.loc[rs, "Note"] = (f"New SKU replacing {pred}: {pred} {r_} level ({wt:.1f}/month) x launch ramp "
                                  f"learned from {len(pairs)} past replacements")
        # The global model already sees months-to-EOL and learned the run-down from the six past replacements
        # (backtest: after a successor launched, actual/forecast for the predecessor was 0.78-1.15, i.e. no
        # systematic over-forecast). An extra run-down multiplier would double count, so none is applied here.
        ps = fc.SKU_ID.eq(pred) & (fc.t >= L) & fc.P50.gt(0)
        fc.loc[ps, "Note"] = (f"Run-down to EOL learned by the model; successor {sku} launches "
                              f"{sm.at[sku, 'Effective_Launch']}")
    # rule 5: nothing after EOL
    eol = fc.SKU_ID.map(sm.Effective_EOL)
    after = eol.notna() & (fc.Date > eol.astype(str))
    fc.loc[after, "P50"] = 0.0
    fc.loc[after, "Method"] = "Rule"
    fc.loc[after, "Note"] = "After EOL_Date (rule 5)"
    # lost accounts
    lost = p.att.Lost_Account.values[fc.s.values]
    fc.loc[lost, "P50"] = 0.0
    fc.loc[lost, "Method"] = "Rule"
    fc.loc[lost, "Note"] = "Lost account: no orders for at least 10 months up to 2026-10"
    return fc, ramp, rund, pairs


def future_events(p: Panel, fc: pd.DataFrame, res: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """Known customer event in the forecast window: Orion Driveline NA retooling Jul-Aug 2027 (EV-062).

    The closest analogue is the Nexon Europe strike (EV-038, Oct-Nov 2023). The factor applied to the model forecast
    is the WAPE-optimal multiplier of the model's own backtest forecasts of the strike months (lastmile.shutdown_factor,
    0.17), which is the same operation as the one applied here. The aggregate demand ratio (about 0.25) is reported
    for reference and used only when the backtest has no strike rows."""
    d = load_demand()
    nex = d[d.Customer_Name.eq("Nexon Motor Group") & d.Region.eq("Europe")].groupby("Date").Demand_Unconstrained.sum()
    base = nex.loc["2023-06":"2023-09"].mean()
    aggregate = float(nex.loc["2023-10":"2023-11"].mean() / base)
    fitted = lastmile.shutdown_factor(res, d, col="ours" if "ours" in res else "final") if res is not None else None
    factor = fitted if fitted is not None else aggregate
    sel = fc.Customer_Name.eq("Orion Driveline") & fc.Region.eq("North America") & fc.Date.between("2027-07", "2027-08")
    # the stack's external members already carry their own, different shutdown assumptions: the event is applied to our
    # own forecast (plain model rows) or to the rule-adjusted forecast (launch analogues, rule rows)
    ours = np.where(fc.Method.eq(recipe.METHOD_LABEL), fc.P50_ours, fc.P50)
    lost = ours[sel.values].sum() * (1 - factor)
    fc.loc[sel, "P50"] = ours[sel.values] * factor
    fc.loc[sel, "Note"] = (f"EV-062 Orion Driveline NA retooling Jul-Aug 2027: x{factor:.2f} "
                           f"(effect of the Nexon Europe strike, EV-038, on the model's own forecasts)")
    fc.loc[sel, "Method"] = fc.loc[sel, "Method"] + " x event"
    # no catch-up is added afterwards: Nexon's first month back (Dec 2023) was 0.92x its pre-strike level
    rec = float(nex.loc["2023-12"] / base)
    info = {"event": "EV-062", "factor": factor, "factor_source": "backtest" if fitted is not None else "aggregate",
            "aggregate_demand_ratio": aggregate, "rows": int(sel.sum()), "units_removed": float(lost),
            "analogue": "EV-038 Nexon Motor Group Europe strike", "analogue_first_month_after": rec}
    return fc, info


def integer_rule(p: Panel, res: pd.DataFrame, col: str = "final") -> dict:
    """Zero threshold z of the integer submission (lastmile.py), fitted on every backtest row, with its nested
    backtest score: each fold is integerised with z chosen on earlier folds only (the first fold: plain rounding)."""
    a, f = res.actual.values, res[col].values
    z = lastmile.fit_zero_threshold(a, f)
    x = np.floor(f + 0.5)
    chosen = {}
    for o in sorted(res.Origin.unique()):
        te, tr = (res.Origin == o).values, (res.Origin < o).values
        if tr.any():
            chosen[o] = lastmile.fit_zero_threshold(a[tr], f[tr])
            x[te] = lastmile.integerise(f[te], chosen[o])
    return {"zero_threshold": z, "nested_thresholds": chosen, "backtest_wape_continuous": wape(a, f),
            "backtest_wape_rounded": wape(a, np.floor(f + 0.5)), "backtest_wape_integer_nested": wape(a, x)}


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def run(fresh: bool = False, verbose: bool = True) -> dict:
    t0 = time.time()
    C.ensure_dirs()
    p = get_panel()
    te = load_test()

    # ---------------- backtest
    res = backtest(p, fresh=fresh)
    methods = BASELINE_SET + list(recipe.BACKTEST_COMPONENTS) + [n for n in stack.NAMES if n in res] + ["final"]
    met = score(res, methods)
    met.to_csv(C.BACKTEST_DIR / "backtest_metrics.csv", index=False)
    keep = ["Origin", "Date", "h", "SKU_ID", "Region", "Product_Family", "Sales_Channel", "Customer_Name",
            "Intermittency_Class", "actual"] + methods
    res[keep].rename(columns={"actual": "Actual", "final": "Final"}).to_parquet(
        C.BACKTEST_DIR / "backtest_predictions.parquet", index=False)
    cov = interval_coverage(res)
    qtab = residual_quantiles(res)
    aggq = aggregate_bands(res)
    int_rule = integer_rule(p, res)
    ov = met[met.Level.eq("Overall")].set_index("Method")[["WAPE", "Bias"]]
    if verbose:
        print(ov.round(4).to_string())
        print("interval check:", cov)

    # ---------------- final forecast at origin 2026-10
    T = p.T_end
    F, F_ours = recipe.predict_final(p, T, H, fresh=fresh, parts=True)
    try:
        imp = pd.DataFrame(recipe.feature_importance(p, T))
        if len(imp):
            imp = (imp.groupby("Feature").Gain_Share.mean().sort_values(ascending=False).rename("Importance")
                   .reset_index())
            imp.to_csv(C.DRIVERS_DIR / "feature_importance.csv", index=False)
    except Exception as e:                      # diagnostic only
        print("feature importance skipped:", e)
    fc = te[["Date", "SKU_ID", "Region", "Product_Family", "Customer_Name", "Sales_Channel"]].copy()
    fc["s"] = [p.kpos[k] for k in zip(fc.SKU_ID, fc.Region)]
    fc["t"] = fc.Date.map(p.mpos).values
    fc["h"] = fc.t - T
    fc["P50"] = F[fc.s.values, fc.h.values - 1]
    fc["P50_ours"] = F_ours[fc.s.values, fc.h.values - 1]      # the planned event is applied to our own forecast
    fc["Method"] = recipe.METHOD_LABEL
    fc["Note"] = ""
    fc, ramp, rund, pairs = apply_lifecycle(p, fc)
    fc, ev_info = future_events(p, fc, res)

    # ---------------- intervals
    fc["Intermittency_Class"] = p.att.Intermittency_Class.values[fc.s.values]
    fc["hb"] = pd.cut(fc.h, HB_BINS, labels=HB_LABELS).astype(str)
    fc["sz"] = _size_bucket(fc.P50).values
    fc = fc.join(qtab, on=Q_KEYS)
    fc["q10"] = fc.q10.fillna(qtab.q10.min())
    fc["q90"] = fc.q90.fillna(qtab.q90.max())
    new_sku = fc.Method.str.startswith("Launch analogue")
    widen = np.where(new_sku, 1.6, 1.0)          # no history: wider band
    fc["P10"] = np.maximum(0, (fc.P50 + 1) * fc.q10 ** widen - 1)
    fc["P90"] = (fc.P50 + 1) * fc.q90 ** widen - 1
    zero_rule = fc.Method.eq("Rule")
    fc.loc[zero_rule, ["P10", "P50", "P90"]] = 0.0
    # integer P50: plain model rows below z units become 0 (lastmile.py), everything else is rounded half up
    plain = fc.Method.eq(recipe.METHOD_LABEL).values
    fc["P50"] = lastmile.submission_p50(fc.P50.values, plain, zero_rule.values, int_rule["zero_threshold"])
    for c in ["P10", "P90"]:
        fc[c] = np.round(fc[c]).clip(lower=0).astype(int)
    fc["P10"] = np.minimum(fc.P10, fc.P50)
    fc["P90"] = np.maximum(fc.P90, fc.P50)

    # ---------------- prices and revenue: 2026 list price, +4.5% Jan 2027, +4.0% Jan 2028
    h = load_history()
    price26 = h[h.Year.eq(2026)].groupby("SKU_ID").List_Price_USD.median()
    sm = load_master().set_index("SKU_ID")
    inc = {2026: 1.0, 2027: 1 + C.FORECAST_PRICE_INCREASE[2027],
           2028: (1 + C.FORECAST_PRICE_INCREASE[2027]) * (1 + C.FORECAST_PRICE_INCREASE[2028])}
    base_price = fc.SKU_ID.map(price26)
    miss = base_price.isna()
    base_price[miss] = fc.SKU_ID[miss].map(sm.Replaces_SKU).map(price26)
    fc["Year"] = fc.Date.str[:4].astype(int)
    fc["Month"] = fc.Date.str[5:].astype(int)
    fc["Unit_Price_USD"] = (base_price * fc.Year.map(inc)).round(2)
    for q in ["P10", "P50", "P90"]:
        fc[f"Revenue_{q}_USD"] = (fc[q] * fc.Unit_Price_USD).round(2)

    out = te.merge(fc[["Date", "SKU_ID", "Region", "P10", "P50", "P90", "Method", "Note", "Intermittency_Class",
                       "Unit_Price_USD", "Revenue_P10_USD", "Revenue_P50_USD", "Revenue_P90_USD"]],
                   on=["Date", "SKU_ID", "Region"], how="left")
    assert len(out) == len(te) and out.P50.notna().all(), "every test row needs a forecast"
    out.to_parquet(C.FORECAST_DIR / "forecast_detail.parquet", index=False)
    out.to_csv(C.FORECAST_DIR / "forecast_detail.csv", index=False)
    sub = out[["Date", "SKU_ID", "Region"]].assign(Units_Sold_Forecast=out.P50.astype(int))
    sub.to_csv(C.SUBMISSION_PATH, index=False)

    # ---------------- reconciled aggregates with calibrated bands
    out["hb"] = pd.cut(out.Date.map(p.mpos) - T, HB_BINS, labels=HB_LABELS).astype(str)
    aggs = []
    for lvl, keys in {"Total": [], "Product_Family": ["Product_Family"], "Region": ["Region"],
                      "Sales_Channel": ["Sales_Channel"], "Family_Region": ["Product_Family", "Region"],
                      "Customer_Name": ["Customer_Name"]}.items():
        a = out.groupby(["Date", "hb"] + keys).agg(P50=("P50", "sum"), Revenue_P50_USD=("Revenue_P50_USD", "sum"),
                                                   Sum_P10=("P10", "sum"), Sum_P90=("P90", "sum")).reset_index()
        a = a.join(aggq[lvl], on="hb")
        a["P10"] = np.minimum(np.round(a.P50 * a.r10), a.P50)
        a["P90"] = np.maximum(np.round(a.P50 * a.r90), a.P50)
        a["Level"] = lvl
        a["Key"] = a[keys].astype(str).agg(" | ".join, axis=1) if keys else "Total"
        aggs.append(a[["Level", "Key", "Date", "P10", "P50", "P90", "Revenue_P50_USD", "Sum_P10", "Sum_P90"]])
    aggs = pd.concat(aggs, ignore_index=True)
    aggs.to_csv(C.FORECAST_DIR / "forecast_aggregates.csv", index=False)
    tot = aggs[aggs.Level.eq("Total")].P50.sum()
    for lvl in ["Product_Family", "Region", "Sales_Channel", "Family_Region", "Customer_Name"]:
        assert abs(aggs[aggs.Level.eq(lvl)].P50.sum() - tot) < 1e-6, lvl
    assert abs(tot - sub.Units_Sold_Forecast.sum()) < 1e-6

    # ---------------- planner outputs
    planner = build_planner_outputs(p, out, pairs, ramp, rund)

    hist_last19 = float(np.nansum(p.Yu[:, T - 18:T + 1]))
    summary = {
        "rows": int(len(sub)), "test_rows": int(len(te)),
        "forecast_total_units_p50": int(sub.Units_Sold_Forecast.sum()),
        "forecast_total_units_p10_rowsum": int(out.P10.sum()), "forecast_total_units_p90_rowsum": int(out.P90.sum()),
        "forecast_total_revenue_p50_usd": float(out.Revenue_P50_USD.sum()),
        "history_last_19m_unconstrained_units": hist_last19,
        "forecast_vs_last_19m": float(sub.Units_Sold_Forecast.sum() / hist_last19 - 1),
        "backtest_overall": ov.reset_index().to_dict(orient="records"),
        "interval_check_last_fold": cov,
        "integer_rule": int_rule,
        "recipe": recipe.describe(),
        "launch_ramp": {int(k): round(float(v), 3) for k, v in ramp.items()},
        "rundown_curve": {int(k): round(float(v), 3) for k, v in rund.items()},
        "replacement_pairs": pairs,
        "future_event": ev_info,
        "runtime_s": round(time.time() - t0),
    }
    summary.update(planner)
    (C.FORECAST_DIR / "forecast_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    if verbose:
        print(f"submission rows {len(sub)} (test {len(te)}), P50 total {sub.Units_Sold_Forecast.sum():,} "
              f"vs last 19 months {hist_last19:,.0f} ({summary['forecast_vs_last_19m']:+.1%}); {time.time() - t0:.0f}s")
    return {"forecast": out, "backtest": res, "metrics": met, "summary": summary}


def build_planner_outputs(p: Panel, out: pd.DataFrame, pairs, ramp, rund) -> dict:
    T = p.T_end
    # procurement plan from P90 (quarters of the forecast window)
    q = out.assign(Quarter=pd.PeriodIndex(out.Date, freq="M").asfreq("Q").astype(str))
    proc = (q.groupby(["Product_Family", "SKU_ID", "Region", "Quarter"])
            .agg(P50=("P50", "sum"), P90=("P90", "sum"), Unit_Price_USD=("Unit_Price_USD", "mean"),
                 P90_Value_USD=("Revenue_P90_USD", "sum"), P50_Value_USD=("Revenue_P50_USD", "sum")).reset_index())
    proc["Safety_Buffer"] = proc.P90 - proc.P50
    proc["Buffer_Value_USD"] = (proc.Safety_Buffer * proc.Unit_Price_USD).round(2)
    proc.to_csv(C.FORECAST_DIR / "procurement_plan.csv", index=False)

    # exceptions for planners
    att = p.att
    last12 = np.nansum(np.where(p.active[:, T - 11:T + 1], p.Yu[:, T - 11:T + 1], np.nan), axis=1)
    # lost accounts: annual volume before the silence started (what the business no longer gets)
    prof = pd.read_csv(C.ANOMALY_DIR / "series_profile.csv").set_index(["SKU_ID", "Region"])
    f12 = out[out.Date <= "2027-10"].groupby(["SKU_ID", "Region"]).P50.sum()
    width = out.groupby(["SKU_ID", "Region"]).apply(lambda g: (g.P90.sum() - g.P10.sum()) / max(g.P50.sum(), 1),
                                                    include_groups=False)
    ex = []
    for s in range(p.S):
        key = (att.SKU_ID[s], att.Region[s])
        if key not in f12.index:
            continue
        nxt, prv = float(f12[key]), float(last12[s])
        base = dict(SKU_ID=key[0], Region=key[1], Product_Family=att.Product_Family[s],
                    Customer_Name=att.Customer_Name[s], Sales_Channel=att.Sales_Channel[s])
        if att.Lost_Account[s]:
            tz = int(prof.Trailing_Zeros.get(key, 0))
            y = p.Yu[s, :T + 1]
            y = y[~np.isnan(y)]
            before = y[:-tz] if tz else y
            lost_vol = float(np.nansum(before[-12:])) if len(before) else 0.0
            ex.append({**base, "Exception_Type": "Lost account",
                       "Detail": f"No orders for the last {tz} months; forecast 0. Previous 12 months of orders: "
                                 f"{lost_vol:,.0f} units. Confirm with sales.",
                       "Units_At_Stake": lost_vol, "Priority": 1})
        elif prv > 0 and abs(nxt / prv - 1) > 0.35 and abs(nxt - prv) > 150:
            ex.append({**base, "Exception_Type": "Large change vs last year",
                       "Detail": f"Next 12 months {nxt:,.0f} vs last 12 months {prv:,.0f} ({nxt / prv - 1:+.0%})",
                       "Units_At_Stake": abs(nxt - prv), "Priority": 2})
        if key in width.index and width[key] > 1.6 and nxt > 200:
            ex.append({**base, "Exception_Type": "Wide forecast range",
                       "Detail": f"P10-P90 range is {width[key]:.1f}x the P50 total", "Units_At_Stake": nxt,
                       "Priority": 3})
        if att.Last_Switch_Date[s] and att.Last_Switch_Date[s] >= "2025-01":
            ex.append({**base, "Exception_Type": "Recent customer switch",
                       "Detail": f"Account changed {att.Last_Switch_Date[s]}; level based on post-switch months",
                       "Units_At_Stake": nxt, "Priority": 3})
        if str(att.Lifecycle_Status[s]) in ("EOL Announced", "Planned Launch"):
            ex.append({**base, "Exception_Type": str(att.Lifecycle_Status[s]),
                       "Detail": f"Launch {att.Effective_Launch[s]}, EOL {att.Effective_EOL[s]}",
                       "Units_At_Stake": nxt, "Priority": 2})
    exc = pd.DataFrame(ex)
    note_rows = out[out.Note.str.startswith("EV-062")].groupby(["SKU_ID", "Region"]).P50.sum()
    for (sku, reg), v in note_rows.items():
        s = p.kpos[(sku, reg)]
        exc = pd.concat([exc, pd.DataFrame([dict(SKU_ID=sku, Region=reg, Product_Family=att.Product_Family[s],
                                                 Customer_Name=att.Customer_Name[s], Sales_Channel=att.Sales_Channel[s],
                                                 Exception_Type="Known event in forecast window",
                                                 Detail="EV-062 Orion Driveline NA retooling Jul-Aug 2027",
                                                 Units_At_Stake=float(v), Priority=2)])], ignore_index=True)
    exc = exc.sort_values(["Priority", "Units_At_Stake"], ascending=[True, False]).reset_index(drop=True)
    exc.to_csv(C.FORECAST_DIR / "exceptions.csv", index=False)

    # lifecycle plan: predecessor/successor monthly P50 around each forecast-window transition
    sm = load_master()
    lp = []
    for r in sm[sm.Lifecycle_Status.eq("Planned Launch")].itertuples():
        for role, sku in (("successor", r.SKU_ID), ("predecessor", r.Replaces_SKU)):
            g = out[out.SKU_ID.eq(sku)].groupby("Date").P50.sum()
            for d_, v in g.items():
                lp.append(dict(SKU_ID=sku, Role=role, Pair=f"{r.Replaces_SKU} -> {r.SKU_ID}",
                               Launch=r.Effective_Launch, EOL=sm.set_index("SKU_ID").Effective_EOL.get(r.Replaces_SKU),
                               Date=d_, P50=int(v)))
    pd.DataFrame(lp).to_csv(C.FORECAST_DIR / "lifecycle_plan.csv", index=False)
    return {"exceptions": int(len(exc)), "procurement_rows": int(len(proc))}


if __name__ == "__main__":
    run(fresh="--fresh" in sys.argv)
