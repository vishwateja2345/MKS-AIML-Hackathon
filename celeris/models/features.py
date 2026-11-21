"""Feature builder for the global direct multi-horizon model.

A training example is (series s, origin T, horizon h). Features use only information allowed at T
(see celeris/panel.py). The target is demand in month T+h divided by the series scale at T.
The same builder produces backtest and final-forecast features, so there is no train/serve skew.

The design reflects what the data showed:
  * demand per series = level x region-month seasonality x macro cycle x noise (CV ~0.3),
  * customers order on a cycle (monthly / every 2nd / every 3rd month), and each order carries the
    demand of the whole cycle, so phase features decide WHICH months carry an order,
  * holiday zeros (Europe August, North America July, ...) repeat for the same series every year,
  * family demand follows PMI / new-vehicle orders with a 1-3 month lead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..panel import CATS, MACRO_COLS, Panel

MACRO_USE = ["ISM_Manufacturing_PMI", "New_Vehicle_Orders_Index", "Auto_Production_YoY_Pct",
             "Industrial_Util_Rate_Pct", "Vehicle_Inventory_Days", "EV_Adoption_Index"]
MACRO_LAGS = (1, 2, 3)


def _filled(p: Panel, T: int) -> tuple[np.ndarray, np.ndarray]:
    """Target up to T: internal gaps linearly interpolated, months before the series start set to 0.
    Returns (filled values [S, T+1], known mask [S, T+1])."""
    Y = p.history(T, "Y")[:, :T + 1].astype(float)
    known = ~np.isnan(Y)
    df = pd.DataFrame(Y.T).interpolate(limit_area="inside")
    Yf = df.T.values
    return np.where(np.isnan(Yf), 0.0, Yf), known


class FeatureBuilder:
    def __init__(self, p: Panel):
        self.p = p
        mac = p.macro[MACRO_USE].values.astype(float)          # [M, k]
        self.macro = mac
        self._cache: dict[int, dict] = {}

    # ------------------------------------------------------------------ per-origin state
    def origin_state(self, T: int) -> dict:
        if T in self._cache:
            return self._cache[T]
        p = self.p
        Yf, known = _filled(p, T)
        act = p.active[:, :T + 1]
        S = p.S

        def win(a, k):
            return a[:, max(0, T - k + 1):T + 1]
        w12, w24, w36 = win(Yf, 12), win(Yf, 24), win(Yf, 36)
        a12, a24 = win(act, 12), win(act, 24)
        n12, n24 = np.maximum(a12.sum(1), 1), np.maximum(a24.sum(1), 1)
        mean12 = (w12 * a12).sum(1) / n12
        mean24 = (w24 * a24).sum(1) / n24
        scale = np.where(mean12 > 0.5, mean12, np.maximum(mean24, 0.5))
        nzmask = Yf > 0
        idx_last = np.where(nzmask.any(1), T - np.argmax(nzmask[:, ::-1], axis=1), -999)
        # recent order months -> cycle length estimate (median gap of last 6 orders)
        gaps = np.full(S, 12.0)
        cyc_phase_ref = idx_last.copy()
        for s in range(S):
            ix = np.flatnonzero(nzmask[s, max(0, T - 23):T + 1])
            if len(ix) >= 3:
                gaps[s] = float(np.median(np.diff(ix[-7:])))
            elif len(ix) == 2:
                gaps[s] = float(ix[1] - ix[0])
        zero12 = ((w12 == 0) & a12).sum(1) / n12
        zero24 = ((w24 == 0) & a24).sum(1) / n24
        nzmean12 = np.where((w12 > 0).sum(1) > 0, w12.sum(1) / np.maximum((w12 > 0).sum(1), 1), 0.0)
        # year-on-year growth of 12-month sums
        prev12 = Yf[:, max(0, T - 23):max(1, T - 11)]
        yoy = (w12.sum(1) + 1) / (prev12.sum(1) + 1)
        trend6 = (win(Yf, 6).mean(1) + 1) / (Yf[:, max(0, T - 11):max(1, T - 5)].mean(1) + 1)
        age = np.clip(T - p.first, -1, 200)
        # region x family seasonal index from the last 36 months (shares of annual demand)
        lo = max(0, T - 35)
        mon = p.month_num[lo:T + 1]
        grp = pd.Series(p.region).astype(str) + "|" + pd.Series(p.family).astype(str)
        si = np.ones((S, 12))
        blk = Yf[:, lo:T + 1]
        for g, rows in grp.groupby(grp).groups.items():
            rows = np.asarray(rows)
            tot = blk[rows].sum(0)
            if tot.mean() > 0:
                si[rows] = [tot[mon == m].mean() / tot.mean() if (mon == m).any() else 1.0 for m in range(1, 13)]
        # series-level zero rate by calendar month over the last 4 years (holiday zeros repeat)
        lo4 = max(0, T - 47)
        mon4 = p.month_num[lo4:T + 1]
        z4 = (Yf[:, lo4:T + 1] == 0) & act[:, lo4:T + 1]
        a4 = act[:, lo4:T + 1]
        zero_by_month = np.zeros((S, 12))
        for m in range(1, 13):
            c = mon4 == m
            zero_by_month[:, m - 1] = z4[:, c].sum(1) / np.maximum(a4[:, c].sum(1), 1)
        # order pattern by calendar month over the last 24 months (observed months only): cycles of 1/2/3/4/6
        # months repeat every 12 months, so this gives the phase of the target month directly
        mon_all = p.month_num[:T + 1]
        on_prob = np.full((S, 12), np.nan)
        for m in range(1, 13):
            c = [t for t in range(max(0, T - 23), T + 1) if mon_all[t] == m]
            kn = known[:, c] & act[:, c]
            on_prob[:, m - 1] = np.where(kn.any(1), ((Yf[:, c] > 0) & kn).sum(1) / np.maximum(kn.sum(1), 1), np.nan)
        cnt = np.isfinite(on_prob).sum(1)
        order_share = np.where(cnt > 0, np.nansum(on_prob, axis=1) / np.maximum(cnt, 1), 1.0)
        on_prob = np.where(np.isnan(on_prob), order_share[:, None], on_prob)
        # monthly level after the latest customer switch (accounts change; the new account sets the level)
        sw = p.switch_at(T)
        start = np.maximum(p.first, np.where(sw >= 0, sw, 0))
        cols12 = np.arange(max(0, T - 11), T + 1)
        msk = known[:, cols12] & (cols12[None, :] >= start[:, None])
        lvl_post = np.where(msk.sum(1) >= 4, (Yf[:, cols12] * msk).sum(1) / np.maximum(msk.sum(1), 1), mean12)
        st = dict(on_prob=on_prob, order_share=order_share, lvl_post=lvl_post)
        st.update(Yf=Yf, known=known, scale=scale, mean12=mean12, mean24=mean24, idx_last=idx_last, gap=gaps,
                  zero12=zero12, zero24=zero24, nzmean12=nzmean12, yoy=yoy, trend6=trend6, age=age, si=si,
                  zero_by_month=zero_by_month, std12=w12.std(1), w36=w36)
        self._cache[T] = st
        return st

    # ------------------------------------------------------------------ feature matrix
    def build(self, T: int, series: np.ndarray, hs=range(1, 20)) -> tuple[pd.DataFrame, np.ndarray, np.ndarray,
                                                                          np.ndarray]:
        p, st = self.p, self.origin_state(T)
        Yf = st["Yf"][series]
        sc = st["scale"][series]
        n = len(series)
        sw_T = p.switch_at(T)[series]
        base = {
            "scale_log": np.log1p(sc),
            "l1": Yf[:, T] / sc, "l2": Yf[:, T - 1] / sc, "l3": Yf[:, T - 2] / sc,
            "ma3": Yf[:, T - 2:T + 1].mean(1) / sc, "ma6": Yf[:, T - 5:T + 1].mean(1) / sc,
            "ma24": st["mean24"][series] / sc, "std12": st["std12"][series] / sc,
            "zero12": st["zero12"][series], "zero24": st["zero24"][series],
            "nzmean12": st["nzmean12"][series] / sc, "yoy": st["yoy"][series], "trend6": st["trend6"][series],
            "gap": st["gap"][series], "since_last": np.clip(T - st["idx_last"][series], 0, 60),
            "age": st["age"][series],
            "switched_recently": ((sw_T >= 0) & (T - sw_T < 24)).astype(float),
            "months_since_switch": np.where(sw_T >= 0, np.clip(T - sw_T, -1, 99), 99),
            "helios_step_T": p.helios_step[series, T],
            "order_share": st["order_share"][series],
            "lvl_post_switch": st["lvl_post"][series] / sc,
        }
        for c in CATS:
            base[c] = p.att[c + "_code"].values[series]
        base["Customer_Name"] = p.customer_code_at(T, series)        # the customer known at the origin
        frames, sidx, tidx = [], [], []
        for h in hs:
            t = T + h
            if t >= p.M:
                break
            f = dict(base)
            f["h"] = np.full(n, h)
            m = p.month_num[t]
            f["month"] = np.full(n, m)
            # most recent same-calendar-month values available at T
            k1 = t - 12 * int(np.ceil(h / 12))
            for name, k in (("s1", k1), ("s2", k1 - 12), ("s3", k1 - 24)):
                f[name] = Yf[:, k] / sc if k >= 0 else np.full(n, np.nan)
                f[name + "_nz"] = (Yf[:, k] > 0).astype(float) if k >= 0 else np.full(n, np.nan)
            f["s_mean"] = np.nanmean(np.vstack([f["s1"], f["s2"], f["s3"]]), axis=0)
            f["s_nz_mean"] = np.nanmean(np.vstack([f["s1_nz"], f["s2_nz"], f["s3_nz"]]), axis=0)
            f["s_win"] = Yf[:, max(0, k1 - 1):k1 + 2].mean(1) / sc
            f["si_regfam"] = st["si"][series, m - 1]
            f["zero_rate_month"] = st["zero_by_month"][series, m - 1]
            f["on_prob"] = st["on_prob"][series, m - 1]
            f["struct_hint"] = np.where(f["on_prob"] >= 0.5, f["si_regfam"] / np.maximum(base["order_share"], 0.2), 0.0)
            # ordering phase relative to the last order
            dist = t - st["idx_last"][series]
            g = np.maximum(np.round(st["gap"][series]), 1)
            f["phase_gap"] = ((dist % g) == 0).astype(float)
            f["phase2"] = ((dist % 2) == 0).astype(float)
            f["phase3"] = ((dist % 3) == 0).astype(float)
            f["dist_last"] = np.clip(dist, 0, 80)
            # lifecycle
            f["since_launch"] = np.clip(t - p.launch_idx[series], -24, 240)
            f["to_eol"] = np.clip(p.eol_idx[series] - t, -24, 120)
            # calendar events in the target month and the next month (catch-up)
            for ch in ("holiday", "disruption", "customer", "logistics", "supply"):
                f["ev_" + ch] = p.events[ch][series, t]
            f["ev_holiday_prev"] = p.events["holiday"][series, t - 1]
            f["price_inc_next_jan"] = np.full(n, p.price_inc_next_jan[t])
            f["price_inc_this_jan"] = np.full(n, p.events["price_change"][0, t] if m <= 2 else 0.0)
            f["helios_step_new"] = p.helios_step[series, t] - p.helios_step[series, T]
            f["mea_age"] = np.where(p.region[series] == "Middle East & Africa", np.clip(t - p.mpos["2022-01"], 0, 99),
                                    -1)
            # macro: change between the target month and the origin, at several leads (values known in advance)
            for j, c in enumerate(MACRO_USE):
                for L in MACRO_LAGS:
                    a = self.macro[max(t - L, 0), j]
                    b = self.macro[max(T - L, 0), j]
                    f[f"md_{c[:12]}_{L}"] = np.full(n, a - b)
            frames.append(pd.DataFrame(f))
            sidx.append(series)
            tidx.append(np.full(n, t))
        X = pd.concat(frames, ignore_index=True)
        return X, np.concatenate(sidx), np.concatenate(tidx), np.tile(sc, len(frames))


def training_set(fb: FeatureBuilder, origins, max_target: int, hs=range(1, 20)):
    """Stack examples from several origins; targets must be <= max_target (no look-ahead)."""
    p = fb.p
    Xs, ys, ws, meta = [], [], [], []
    for T in origins:
        ser = np.flatnonzero(p.alive_at(T, min_history=4))
        X, s, t, sc = fb.build(T, ser, hs)
        keep = (t <= max_target)
        X, s, t, sc = X[keep], s[keep], t[keep], sc[keep]
        y = p.Y[s, t]
        ok = ~np.isnan(y) & p.active[s, t]
        w = p.W[s, t].copy()
        # history before a customer switch belongs to a different account: half weight, but only for switches
        # already known at the evaluation origin (max_target), so the backtest never sees a future switch
        sw = p.switch_at(max_target)[s]
        w = np.where((sw >= 0) & (t < sw), np.minimum(w, 0.5), w)
        ok &= w > 0
        Xs.append(X[ok].reset_index(drop=True))
        ys.append(y[ok] / sc[ok])
        ws.append(w[ok] * np.sqrt(sc[ok]))
        meta.append(pd.DataFrame({"s": s[ok], "t": t[ok], "T": T, "scale": sc[ok]}))
    return (pd.concat(Xs, ignore_index=True), np.concatenate(ys), np.concatenate(ws),
            pd.concat(meta, ignore_index=True))
