"""Stage 2 - anomaly register: every unusual point is typed as a data error (fixed), a real event (modelled or
excluded, never 'cleaned away') or a master-data conflict, with the reason and the action taken."""
from __future__ import annotations
import numpy as np
import pandas as pd
from . import config as C
from . import structure as ST
from .panel import Panel, event_scope

TYPES = {
    # code: (label, class, action)
    "PRICE_X100": ("Unit price in cents (x100)", "Data error", "Price / 100; revenue unchanged"),
    "PACK_OF_10": ("Quantity in packs of 10", "Data error", "Units x 10, price / 10"),
    "CURRENCY_EUR": ("Price / revenue in EUR", "Data error", "Converted to USD list price"),
    "PRICE_MISSING": ("Unit price missing on a sale", "Data error", "List price restored"),
    "PRICE_OFF_LIST": ("Price differs from list price", "Data error", "Set to list price"),
    "NEGATIVE_UNITS": ("Negative quantity (sign error)", "Data error", "Absolute value"),
    "UNITS_X10": ("Units 10x too large", "Data error", "Units = revenue / price"),
    "UNITS_X100": ("Units 100x too large", "Data error", "Units = revenue / price"),
    "REVENUE_X10": ("Revenue 10x too large", "Data error", "Revenue = units x price"),
    "REVENUE_MISMATCH": ("Revenue does not reconcile", "Data error", "Revenue = units x price"),
    "UNITS_FROM_REVENUE": ("Units blank (recovered)", "Data error", "Units = revenue / price"),
    "BLANK_ZERO_ROW": ("Units blank on a no-order row", "Data error", "Read as 0"),
    "UNITS_MISSING": ("Quantity not recoverable", "Data error", "Kept as missing; model estimate shown, flagged"),
    "REVISED_LOAD": ("Quantity revised by a later load", "Data error", "Latest Load_Timestamp kept"),
    "MISSING_ROW": ("Row missing (not a zero)", "Data error", "Kept as missing; model estimate shown, flagged"),
    "ROW_RECOVERED": ("Row missing, recovered from stockout file", "Data error", "Shipped / requested units restored"),
    "STOCKOUT": ("Stockout: shipped below demand", "Real event", "Unconstrained demand = requested units"),
    "STOCKOUT_EST": ("Stockout not in file (estimated)", "Real event", "Demand = shipped / month fill rate"),
    "BACKORDER": ("Back-orders shipped this month", "Real event", "Carried-in units moved back to the stockout month"),
    "BULK": ("One-off bulk order", "Real event", "Kept in history; excluded from level, cycle and seasonality"),
    "LOW": ("Unusually low order", "Real event", "Kept; flagged as possible unlisted stockout"),
    "SUSPECT_STOCKOUT": ("Suspected unlisted stockout", "Real event", "Kept; low month followed by catch-up month"),
    "ZERO": ("Unexpected zero in an order month", "Real event", "Kept; next order carries the demand"),
    "COVID": ("Lockdown / plant closure", "Real event", "Excluded from estimation (calendar event)"),
    "PREBUY": ("Early buying before price rise", "Real event", "Excluded from estimation; pull-forward + pay-back"),
    "STRIKE": ("Customer plant strike", "Real event", "Excluded from estimation; analog for planned shutdowns"),
    "LOGISTICS": ("Shipping disruption", "Real event", "Excluded from estimation (dip then catch-up)"),
}
TYPE_ORDER = list(TYPES)


def historical_baseline(pn: Panel, fit: ST.Fit):
    """Robust expected order per series-month over the whole history: latent demand (orders spread over their
    cycle) relative to the model shape, smoothed by a centred 13-month rolling median, re-accumulated on the
    actual order pattern. Robust to bulk orders and short events."""
    D = pn.D
    S, T = D.shape
    A = np.vstack([ST.deaggregate(D[i]) for i in range(S)])
    core = fit.base[:, :T]
    with np.errstate(all="ignore"):
        ratio = np.where(core > 0, A / core, np.nan)
    med = pd.DataFrame(ratio.T).rolling(13, center=True, min_periods=5).median().T.values
    med = pd.DataFrame(med.T).ffill().bfill().T.values
    lat = med * core
    exp = np.full((S, T), np.nan)
    acc = np.zeros(S)
    for t in range(T):
        v = D[:, t]
        isz = v == 0
        isn = np.isnan(v)
        e = np.nan_to_num(lat[:, t])
        exp[:, t] = np.where(isz, 0.0, e + acc)
        acc = np.where(isz, acc + e, 0.0)
        acc = np.where(isn, 0.0, acc)
    return exp, lat


def build_register(pn: Panel, fit: ST.Fit, train: pd.DataFrame, master: pd.DataFrame):
    k = pn.keys
    S, T = pn.D.shape
    sid = {(a, b): i for i, (a, b) in enumerate(zip(k["SKU_ID"], k["Region"]))}
    exp, lat = historical_baseline(pn, fit)
    rows = []        # (sid, t, type, observed, expected, note)

    # 1) value corrections made while cleaning
    fx = train[train["fix"] != ""]
    for r in fx.itertuples():
        i = sid[(r.SKU_ID, r.Region)]
        for code in r.fix.split("|"):
            if code.startswith("PRICE") or code == "CURRENCY_EUR":
                obs, ex = r.price_raw, r.Unit_Price_USD
            elif code.startswith("REVENUE"):
                obs, ex = r.rev_raw, r.Revenue_USD
            else:
                obs, ex = r.units_raw, r.Units_Sold
            if code == "UNITS_MISSING":
                ex = exp[i, r.t] if np.isfinite(exp[i, r.t]) else np.nan
            rows.append((i, r.t, code, obs, ex, r.Record_ID))
    rv = train[train["was_revised"]]
    for r in rv.itertuples():
        rows.append((sid[(r.SKU_ID, r.Region)], r.t, "REVISED_LOAD", np.nan, r.Units_Sold, r.Record_ID))
    # 2) rows missing inside the life of a series
    first, last = k["first"].values, k["last"].values
    tt = np.arange(T)
    miss = (pn.status == 1) & (tt[None, :] >= first[:, None]) & (tt[None, :] <= last[:, None])
    for i, t in zip(*np.nonzero(miss)):
        rows.append((int(i), int(t), "MISSING_ROW", np.nan, round(float(fit.level[i] * fit.shape[i, t]), 1), ""))
    for i, t in zip(*np.nonzero(pn.status == 3)):
        rows.append((int(i), int(t), "ROW_RECOVERED", np.nan, pn.U[i, t], "inventory_stockouts.csv"))
    # 3) stockouts
    listed = np.zeros((S, T), bool)
    for r in pn.stockouts.itertuples():
        if r.requested <= 0 and r.shipped <= 0:
            continue
        code = "STOCKOUT" if r.listed else "STOCKOUT_EST"
        listed[r.sid, r.t] = True
        rows.append((r.sid, r.t, code, r.shipped, r.requested, r.reason))
    bo = (pn.D < pn.U) & ~listed
    for i, t in zip(*np.nonzero(bo)):
        rows.append((int(i), int(t), "BACKORDER", pn.U[i, t], pn.D[i, t], "shipment includes prior-month back-orders"))
    # 4) calendar events (points inside the scope and window of an event that moved demand)
    special = fit.special
    ev_code = np.full((S, T), "", dtype=object)
    for ev in pn.events.itertuples():
        a = C.ym_to_t(ev.start_month)
        if a >= T:
            continue
        b = C.ym_to_t(ev.end_month) if ev.end_month else T - 1
        code = {"Disruption": "COVID", "Announcement": "PREBUY", "Logistics": "LOGISTICS"}.get(ev.Event_Type)
        if ev.Event_Type == "Customer Event" and ev.end_month:
            code = "STRIKE"
        if code is None:
            continue
        hi = b + (3 if code == "PREBUY" else 1 if code == "LOGISTICS" else 0)
        if code == "PREBUY":
            hi = a + 3
        rows_ = event_scope(pn, ev)
        if code == "LOGISTICS":
            rows_ = rows_ & k["Region"].isin(["Europe", "Middle East & Africa"]).values
        ev_code[np.ix_(rows_, np.arange(a, min(hi, T - 1) + 1))] = code
    with np.errstate(all="ignore"):
        rel = np.where(exp > 0, pn.D / exp, np.nan)
    dev = (ev_code != "") & np.isfinite(rel) & ((rel < 0.6) | (rel > 1.5)) & (exp >= 10)
    for i, t in zip(*np.nonzero(dev)):
        rows.append((int(i), int(t), ev_code[i, t], pn.D[i, t], round(float(exp[i, t]), 1), ""))
    # 5) statistical outliers outside known events
    free = (ev_code == "") & ~listed & np.isfinite(rel)
    sd = np.sqrt(exp + 0.11 * exp ** 2)
    bulk = free & (pn.D > 3.5 * exp) & (pn.D > exp + 6 * sd) & (exp > 0)
    for i, t in zip(*np.nonzero(bulk)):
        rows.append((int(i), int(t), "BULK", pn.D[i, t], round(float(exp[i, t]), 1), f"{pn.D[i, t] / exp[i, t]:.1f}x expected"))
    low = free & (pn.D > 0) & (rel < 0.3) & (exp >= 20) & ~bo
    nxt = np.zeros_like(low)
    nxt[:, :-1] = np.isfinite(rel[:, 1:]) & (rel[:, 1:] > 1.3)
    for i, t in zip(*np.nonzero(low)):
        code = "SUSPECT_STOCKOUT" if nxt[i, t] else "LOW"
        rows.append((int(i), int(t), code, pn.D[i, t], round(float(exp[i, t]), 1), f"{100 * rel[i, t]:.0f}% of expected"))
    # unexpected zero inside the current regime (order month by cycle, not a recurring shutdown month)
    on_exp = ~fit.off[:, :T] & ~fit.shut[:, np.arange(T) % 12] & (tt[None, :] >= fit.regime[:, None])
    dead_tail = tt[None, :] >= (T - ST.trailing_zero_run(pn.D, T))[:, None]
    zero = on_exp & (pn.D == 0) & ~dead_tail & (ev_code == "") & ~listed & (fit.level[:, None] * fit.shape[:, :T] >= 10)
    for i, t in zip(*np.nonzero(zero)):
        rows.append((int(i), int(t), "ZERO", 0.0, round(float(fit.level[i] * fit.shape[i, t]), 1), ""))

    reg = pd.DataFrame(rows, columns=["sid", "t", "type", "observed", "expected", "note"])
    reg["Date"] = reg["t"].map(C.t_to_ym)
    reg["SKU_ID"] = k["SKU_ID"].values[reg["sid"].values]
    reg["Region"] = k["Region"].values[reg["sid"].values]
    reg["label"] = reg["type"].map(lambda c: TYPES[c][0])
    reg["class"] = reg["type"].map(lambda c: TYPES[c][1])
    reg["action"] = reg["type"].map(lambda c: TYPES[c][2])
    reg = reg.sort_values(["t", "sid"]).reset_index(drop=True)
    reg.insert(0, "anomaly_id", [f"A-{i + 1:06d}" for i in range(len(reg))])

    # ---------------- event-level and series-level entries
    ev_rows = []
    for ev in pn.events.itertuples():
        a = C.ym_to_t(ev.start_month)
        b = C.ym_to_t(ev.end_month) if ev.end_month else None
        future = a >= T
        rows_ = event_scope(pn, ev)
        eff_txt, eff, action = "", np.nan, ""
        if not future:
            hi = min((b if b is not None else a + 11), T - 1)
            cols = np.arange(a, hi + 1)
            okc = np.isfinite(exp[np.ix_(rows_, cols)]) & ~np.isnan(pn.D[np.ix_(rows_, cols)])
            den = (np.nan_to_num(exp[np.ix_(rows_, cols)]) * okc).sum(0)
            num = (np.nan_to_num(pn.D[np.ix_(rows_, cols)]) * okc).sum(0)
            if den.sum() > 0:
                eff = float(num.sum() / den.sum() - 1)
                per = [f"{C.t_to_ym(c)} {100 * (n / d - 1):+.0f}%" for c, n, d in zip(cols, num, den) if d > 0][:6]
                eff_txt = "; ".join(per)
        typ = ev.Event_Type
        if future:
            if typ == "Customer Event" and "lanned" in ev.Description:
                eff = fit.diag["event_effects"].get(ev.Event_ID, np.nan) - 1
                action = "Modelled in the forecast with the measured effect of the past customer stoppage"
            elif typ == "Holiday":
                action = "In the forecast via regional seasonality / moving-holiday regressor"
            elif typ == "Price Change":
                action = "Applied to forecast revenue; increases below 5% showed no early buying in history"
            else:
                action = "Known future event; no demand effect modelled"
            cls = "Real event"
        else:
            cls = "Real event"
            if typ == "Holiday":
                action = "Modelled: regional seasonality (fixed month) or moving-holiday regressor (Lunar New Year, Ramadan)"
            elif typ in ("Disruption", "Logistics", "Announcement") or (typ == "Customer Event" and ev.end_month):
                action = "Kept in history, excluded from level / seasonality estimation"
            elif typ == "Customer Event":
                action = "Permanent step: level re-estimated from the event month"
            elif typ == "Supply Constraint":
                action = "Shipments replaced by unconstrained demand (requested units / fill-rate estimate)"
            elif typ == "Market Entry":
                action = "Modelled as a launch ramp for the new region"
            elif typ == "Price Change":
                action = "List price step on 1 January (and 6% surcharge 2022-H2) used to validate prices"
            elif typ == "System":
                action = "Explains missing quantities; rows kept as missing, not zero"
            else:
                action = "No measurable demand effect - no action" if not np.isfinite(eff) or abs(eff) < 0.05 \
                    else "Effect measured; not modelled (not repeatable)"
        ev_rows.append(dict(id=ev.Event_ID, level="event", type=typ, cls=cls, start=ev.start_month,
                            end=ev.end_month or "open", scope=f"{ev.Scope_Type}: {ev.Scope_Value}",
                            description=ev.Description, effect=(f"{100 * eff:+.0f}% vs expected" if np.isfinite(eff) else ""),
                            effect_pct=(round(100 * eff, 1) if np.isfinite(eff) else None), detail=eff_txt,
                            action=action, series=int(rows_.sum())))
    # series-level: customer switches, order-cycle changes, lost accounts, structural breaks
    n_ev = len(ev_rows)
    cust = pn.cust
    for i in range(S):
        row = cust[i, :T]
        nz = np.flatnonzero(row != "")
        for j in range(1, len(nz)):
            if row[nz[j]] != row[nz[j - 1]]:
                t = nz[j]
                with np.errstate(all="ignore"):
                    pre = np.nanmean(lat[i, max(0, t - 12):t] and 0 or 0) if False else np.nan
                A = ST.deaggregate(pn.D[i])
                c = fit.base[i, :T]
                a1 = np.nansum(A[max(0, t - 12):t]) / max(np.nansum(np.where(np.isnan(A[max(0, t - 12):t]), 0, c[max(0, t - 12):t])), 1e-9)
                a2 = np.nansum(A[t:t + 12]) / max(np.nansum(np.where(np.isnan(A[t:t + 12]), 0, c[t:t + 12])), 1e-9)
                ratio = a2 / a1 if a1 > 0 else np.nan
                ev_rows.append(dict(id=f"S-{len(ev_rows) - n_ev + 1:04d}", level="series", type="Customer switch",
                                    cls="Real event", start=C.t_to_ym(t), end="open",
                                    scope=f"{k['SKU_ID'].iloc[i]} | {k['Region'].iloc[i]}",
                                    description=f"{row[nz[j - 1]]} -> {row[t]}",
                                    effect=(f"level x{ratio:.2f}" if np.isfinite(ratio) else ""),
                                    effect_pct=(round(100 * (ratio - 1), 1) if np.isfinite(ratio) else None), detail="",
                                    action="Level re-estimated from the switch month only", series=1))
    full_pat, _ = ST.detect_patterns(pn.D, T, first)
    for i in np.flatnonzero(np.array([w == "order-cycle change" for w in fit.regime_why])):
        ev_rows.append(dict(id=f"S-{len(ev_rows) - n_ev + 1:04d}", level="series", type="Order-cycle change",
                            cls="Real event", start=C.t_to_ym(fit.regime[i]), end="open",
                            scope=f"{k['SKU_ID'].iloc[i]} | {k['Region'].iloc[i]}",
                            description=f"now {ST.PATTERN_NAME[fit.pat[i]].lower()}", effect="", effect_pct=None, detail="",
                            action="Cycle and phase taken from the months after the change", series=1))
    run = ST.trailing_zero_run(pn.D, T)
    for i in np.flatnonzero(fit.dead):
        ev_rows.append(dict(id=f"S-{len(ev_rows) - n_ev + 1:04d}", level="series", type="Lost account",
                            cls="Real event", start=C.t_to_ym(T - run[i]), end="open",
                            scope=f"{k['SKU_ID'].iloc[i]} | {k['Region'].iloc[i]}",
                            description=f"no order for {run[i]} consecutive months ({cust[i, T - 1]})",
                            effect="-100%", effect_pct=-100.0, detail="",
                            action="Forecast set to 0; flagged for the account team", series=1))
    for i, (t, ratio) in fit.diag.get("level_shift", {}).items():
        if fit.dead[i] or abs(fit.diag["zbest"][i]) < 4.5:
            continue
        ev_rows.append(dict(id=f"S-{len(ev_rows) - n_ev + 1:04d}", level="series", type="Structural break",
                            cls="Real event", start=C.t_to_ym(t), end="open",
                            scope=f"{k['SKU_ID'].iloc[i]} | {k['Region'].iloc[i]}",
                            description="persistent level shift not explained by drivers or calendar",
                            effect=f"level x{ratio:.2f}", effect_pct=round(100 * (ratio - 1), 1), detail="",
                            action="Level estimated from the months after the break", series=1))
    # master data vs transactions
    for r in master[master.get("launch_corrected", False) == True].itertuples():     # noqa: E712
        ev_rows.append(dict(id=f"M-{r.SKU_ID}", level="master", type="Launch date contradicts sales", cls="Master data",
                            start=r.Launch_Date, end=r.Launch_Date_Master, scope=r.SKU_ID,
                            description=f"master says {r.Launch_Date_Master}, first sales {r.Launch_Date} with a normal ramp",
                            effect="", effect_pct=None, detail="", action="Transactions trusted; launch date corrected",
                            series=int((k["SKU_ID"] == r.SKU_ID).sum())))
    events = pd.DataFrame(ev_rows)
    return reg, events, exp
