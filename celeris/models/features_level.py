"""Level and macro-path features (feature set v3) on top of the pooled-growth feature builder.

LevelFeatureBuilder(p) = PooledFeatureBuilder + ten groups of series-level and macro-path features. An oracle that
only fixes each series' 19-month level lowers backtest WAPE from 0.268 to 0.242, so most of the reducible error is
in the level. These groups give the model longer and more robust level estimates, levels relative to related
series, and the family macro and EV-adoption paths over the forecast window (macro values are known for every
month). Found by the round-2 research workflow (research/round2/r2f_*.py), where each group was tested on its own
and all ten together.

Leakage rule (celeris/panel.py): everything comes from the filled training target up to T (origin_state["Yf"]),
the active mask up to T, customer switches known at T (Panel.switch_at), static attributes and macro values.
Nothing reads an actual after T; tests/test_leakage.py perturbs every later actual and checks that no feature moves.

Groups (levels are divided by the series scale used for the target, i.e. they are ratios to the 12-month mean):
  lvl    x_L36d        36-month level, the two older years deflated by fixed-composition family x powertrain growth
         x_med6w12     median of the seven 6-month rolling means in the last 12 months (insensitive to order cycles)
         x_tmean12     trimmed mean of the last 12 months (largest and smallest month dropped)
  lvls   x_lvl12_sa / x_lvl24_sa / x_lvl36_sa
                       seasonally adjusted level over 12 / 24 / 36 months after the latest known customer switch
  lvlg   x_lvl36_fr / x_lvl36_sku
                       36-month mean x the 12m/36m ratio of the region x family group or of the same SKU in all
                       regions (fixed composition)
  ewm    x_ewm10 / x_ewm25   exponentially weighted de-seasonalised level (alpha 0.10 / 0.25) after the switch
  ds     x_ma3_ds / x_ma6_ds 3- and 6-month means de-seasonalised with the region x family index
  agg    x_rf_s1 / x_rf_s2 / x_s1_rel
                       target-month seasonal lags of the region x family aggregate (relative to its 12-month mean
                       of the same year) and the series' own seasonal lag relative to the aggregate's
  evp    x_ev_lr / x_ev_lr_signed
                       log EV-index path (2-month lead) vs its 12-month mean at the origin; signed +1 for EV-only,
                       -1 for ICE-only and 0 for Universal SKUs
  mdm    mdm_<macro>_<L> macro value at t-L minus its mean over the 12 months ending at T-L
  gmr    x_gmr_fr / x_gmr_sku / x_gmr_fp
                       log(36-month mean / 12-month mean) of the series' group: region x family, SKU, family x
                       powertrain
  fmac   x_fmac / x_evmac / x_icemac
                       log family macro multiplier path (macro_adjust.multipliers at full strength) and the EV /
                       ICE adoption paths x elasticities fitted on data <= T
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..panel import Panel
from . import macro_adjust as MA
from .features import MACRO_LAGS, MACRO_USE
from .features_pooled import PooledFeatureBuilder, _codes

GROUPS = {
    "lvl": ["x_L36d", "x_med6w12", "x_tmean12"],
    "lvls": ["x_lvl12_sa", "x_lvl24_sa", "x_lvl36_sa"],
    "lvlg": ["x_lvl36_fr", "x_lvl36_sku"],
    "ewm": ["x_ewm10", "x_ewm25"],
    "ds": ["x_ma3_ds", "x_ma6_ds"],
    "agg": ["x_rf_s1", "x_rf_s2", "x_s1_rel"],
    "evp": ["x_ev_lr", "x_ev_lr_signed"],
    "mdm": [f"mdm_{c[:12]}_{L}" for c in MACRO_USE for L in MACRO_LAGS],
    "gmr": ["x_gmr_fr", "x_gmr_sku", "x_gmr_fp"],
    "fmac": ["x_fmac", "x_evmac", "x_icemac"],
}
STATIC = ("lvl", "lvls", "lvlg", "ewm", "ds", "gmr")          # one value per series (same for every horizon)
LEVEL_COLUMNS = [c for cols in GROUPS.values() for c in cols]


def pt_beta(p: Panel, T: int, app_value: str, fit_months: int = 48) -> float:
    """Elasticity of fixed-composition demand of one powertrain class to the EV adoption index (data <= T).
    Same estimator as macro_adjust.ev_beta, for any powertrain class."""
    app = p.att.Powertrain_Application.values
    ev = p.macro["EV_Adoption_Index"].values
    lo = max(p.mpos["2021-01"], T - fit_months + 1)
    cols = np.arange(lo, T + 1)
    if len(cols) < 18:                       # too little history at early training origins
        return 0.0
    rows = (app == app_value) & p.active[:, cols].all(1) & (p.region != "Middle East & Africa")
    if rows.sum() < 10:
        return 0.0
    Y = pd.DataFrame(p.history(T, "Y")[np.ix_(rows, cols)].astype(float).T).interpolate(
        limit_direction="both").T.values
    y = np.log(np.maximum(Y.sum(0), 1.0))
    mo = p.month_num[cols]
    D = np.column_stack([(mo == m).astype(float) for m in range(2, 13)])
    X = np.column_stack([np.ones(len(cols)), D, ev[cols]])
    return float(np.linalg.lstsq(X, y, rcond=None)[0][-1])


class LevelFeatureBuilder(PooledFeatureBuilder):
    H = 19

    def __init__(self, p: Panel, extra=None):
        super().__init__(p, extra)
        att = p.att
        col = {c: att[c].fillna("NA").astype(str) for c in ["Product_Family", "Powertrain_Application"]}
        self.groups["fp"] = _codes(col["Product_Family"] + "|" + col["Powertrain_Application"])
        ptv = col["Powertrain_Application"].values
        self.pt_sign = np.where(ptv == "EV", 1.0, np.where(ptv == "ICE", -1.0, 0.0))
        self.is_ev, self.is_ice = ptv == "EV", ptv == "ICE"
        self.ev_idx = p.macro["EV_Adoption_Index"].values.astype(float)

    # ------------------------------------------------------------------ per-origin state
    def origin_state(self, T: int) -> dict:
        st = super().origin_state(T)
        if "_level" in st:
            return st
        p = self.p
        S = p.S
        Yf, known, si, sc = st["Yf"], st["known"], st["si"], st["scale"]
        act = p.active[:, :T + 1]
        mon = p.month_num[:T + 1]
        cols = np.arange(T + 1)
        mean12 = st["mean12"]

        def span_ok(lo):
            return act[:, lo:T + 1].all(1) if lo >= 0 else np.zeros(S, dtype=bool)

        def ssum(lo, hi):
            return Yf[:, lo:hi + 1].sum(1) if lo >= 0 else np.zeros(S)

        def gsum(g, v, ok):
            return np.bincount(g, weights=np.where(ok, v, 0.0), minlength=g.max() + 1)

        def gratio(g, num, den, ok):
            a, b = gsum(g, num, ok), gsum(g, den, ok)
            r = np.where(b > 0, a / np.maximum(b, 1e-9), np.nan)
            return r[g]

        ok24, ok36 = span_ok(T - 23), span_ok(T - 35)
        L12, P12, P24 = ssum(T - 11, T), ssum(T - 23, T - 12), ssum(T - 35, T - 24)
        S36 = L12 + P12 + P24
        # ---- lvl
        fp = self.groups["fp"]
        r1 = gratio(fp, L12, P12, ok24)
        r2 = gratio(fp, L12, P24, ok36)
        r1 = np.where(np.isfinite(r1), r1, 1.0)
        r2 = np.where(np.isfinite(r2), r2, r1 * r1)
        st["x_L36d"] = np.where(ok36, (L12 + P12 * r1 + P24 * r2) / 36.0,
                                np.where(ok24, (L12 + P12 * r1) / 24.0, mean12)) / sc
        ok12 = span_ok(T - 11)
        if T >= 11:
            cs = np.cumsum(np.concatenate([np.zeros((S, 1)), Yf[:, T - 11:T + 1]], axis=1), axis=1)
            w6 = cs[:, 6:] - cs[:, :-6]
            st["x_med6w12"] = np.where(ok12, np.median(w6, axis=1) / 6.0, mean12) / sc
            w = np.sort(Yf[:, T - 11:T + 1], axis=1)
            st["x_tmean12"] = np.where(ok12, w[:, 1:-1].mean(1), mean12) / sc
        else:
            st["x_med6w12"] = mean12 / sc
            st["x_tmean12"] = mean12 / sc
        # ---- lvls: seasonally adjusted levels after the latest known switch
        sw = p.switch_at(T)
        start0 = np.maximum(p.first, np.where(sw >= 0, sw, 0))
        sim = si[:, mon - 1]                                    # [S, T+1] index of each history month
        base_m = known & act
        for k, nmin in ((12, 6), (24, 12), (36, 18)):
            m = base_m & (cols[None, :] >= np.maximum(start0, T - k + 1)[:, None])
            n = m.sum(1)
            lv = (Yf * m).sum(1) / np.maximum((sim * m).sum(1), 1e-6)
            st[f"x_lvl{k}_sa"] = np.where(n >= nmin, lv, np.nan) / sc
        # ---- lvlg: 36-month mean x the group's 12m/36m ratio (fixed composition: full 36 months)
        for gk, nm in (("famreg", "x_lvl36_fr"), ("sku", "x_lvl36_sku")):
            gr = gratio(self.groups[gk], L12 / 12.0, S36 / 36.0, ok36)
            st[nm] = np.where(ok36 & np.isfinite(gr), S36 / 36.0 * gr, np.nan) / sc
        # ---- gmr: group log(36m mean / 12m mean)
        for gk, nm in (("famreg", "x_gmr_fr"), ("sku", "x_gmr_sku"), ("fp", "x_gmr_fp")):
            g = self.groups[gk]
            a, b = gsum(g, S36 / 36.0, ok36), gsum(g, L12 / 12.0, ok36)
            r = np.where((a > 0) & (b > 0), np.log(np.maximum(a, 1e-9) / np.maximum(b, 1e-9)), np.nan)
            st[nm] = r[g]
        # ---- ewm: de-seasonalised EWMA level after the switch (last 48 months)
        lo = max(0, T - 47)
        start = np.maximum(start0, lo)
        for a_, nm in ((0.10, "x_ewm10"), (0.25, "x_ewm25")):
            e = np.full(S, np.nan)
            for k in range(lo, T + 1):
                v = Yf[:, k] / np.maximum(si[:, mon[k] - 1], 0.2)
                ok = act[:, k] & (k >= start)
                e = np.where(ok, np.where(np.isnan(e), v, a_ * v + (1 - a_) * e), e)
            st[nm] = e / sc
        # ---- ds
        for k, nm in ((3, "x_ma3_ds"), (6, "x_ma6_ds")):
            c = np.arange(T - k + 1, T + 1)
            st[nm] = Yf[:, c].mean(1) / np.maximum(si[:, mon[c] - 1].mean(1), 0.2) / sc
        # ---- agg: region x family aggregate history (for target-month seasonal lags)
        g = self.groups["famreg"]
        A = np.zeros((g.max() + 1, T + 1))
        np.add.at(A, g, Yf)
        st["rf_agg"] = A
        st["rf_m12"] = A[:, max(0, T - 11):T + 1].mean(1)
        st["rf_m12p"] = A[:, max(0, T - 23):max(1, T - 11)].mean(1)
        # ---- fmac: family macro multiplier path and EV / ICE adoption paths (fitted on data <= T)
        H = self.H
        st["fmac"] = np.log(MA.multipliers(p, T, H, shrink=1.0)) if T >= 35 else np.zeros((S, H))
        ev = self.ev_idx
        ref = ev[max(0, T - 11):T + 1].mean()
        path = np.array([ev[min(T + h, p.M - 1)] - ref for h in range(1, H + 1)])
        b_ev, b_ice = pt_beta(p, T, "EV"), pt_beta(p, T, "ICE")
        st["evmac"] = np.where(self.is_ev[:, None], b_ev * path[None, :], 0.0)
        st["icemac"] = np.where(self.is_ice[:, None], b_ice * path[None, :], 0.0)
        st["_level"] = True
        return st

    # ------------------------------------------------------------------ feature matrix
    def build(self, T: int, series: np.ndarray, hs=range(1, 20)):
        X, s, t, sc = super().build(T, series, hs)
        st = self.origin_state(T)
        p = self.p
        reps = len(X) // max(len(series), 1)
        for gname in STATIC:
            for c in GROUPS[gname]:
                X[c] = np.tile(np.asarray(st[c], dtype=float)[series], reps)
        h = t - T
        # agg
        g = self.groups["famreg"][s]
        A = st["rf_agg"]
        k1 = t - 12 * np.ceil(h / 12).astype(int)
        m12 = np.maximum(st["rf_m12"][g], 1e-9)
        m12p = np.maximum(st["rf_m12p"][g], 1e-9)
        rf1 = np.where(k1 >= 0, A[g, np.clip(k1, 0, T)] / m12, np.nan)
        rf2 = np.where(k1 - 12 >= 0, A[g, np.clip(k1 - 12, 0, T)] / m12p, np.nan)
        X["x_rf_s1"] = rf1
        X["x_rf_s2"] = rf2
        X["x_s1_rel"] = X["s1"].values / np.maximum(rf1, 0.05)
        # evp
        ev = self.ev_idx
        L = 2
        ref = np.log(ev[max(0, T - L - 11):T - L + 1].mean())
        lr = np.log(ev[np.clip(t - L, 0, p.M - 1)]) - ref
        X["x_ev_lr"] = lr
        X["x_ev_lr_signed"] = lr * self.pt_sign[s]
        # mdm
        for j, c in enumerate(MACRO_USE):
            for L in MACRO_LAGS:
                ref = self.macro[max(0, T - L - 11):T - L + 1, j].mean()
                X[f"mdm_{c[:12]}_{L}"] = self.macro[np.clip(t - L, 0, p.M - 1), j] - ref
        # fmac
        X["x_fmac"] = st["fmac"][s, h - 1]
        X["x_evmac"] = st["evmac"][s, h - 1]
        X["x_icemac"] = st["icemac"][s, h - 1]
        return X, s, t, sc
