"""Round-2 series-level features (prefix r2f) on top of the production pooled feature builder.

R2FFeatureBuilder(p, groups=(...)) = celeris.models.features_pooled.PooledFeatureBuilder + optional groups.
Motivation: an oracle that only fixes each series' 19-month level lowers WAPE from 0.268 to 0.242, and the level
anchor in postprocess shows the GBM over-reacts to the last 12 months. These groups give the model longer and more
robust level estimates, group-relative levels and group mean-reversion signals.

Leakage rule (celeris/panel.py): everything comes from the filled training target up to T (origin_state["Yf"],
built from Panel.history(T)), the active mask in columns <= T, switches known at T (Panel.switch_at), static
attributes and macro values (known for every month). Nothing reads an actual after T.

Groups (feature names; every level is divided by the series scale used for the target, i.e. a ratio to mean12):
  lvl    x_L36d      36-month level with the two older years deflated by fixed-composition family x powertrain growth
         x_med6w12   median of the seven 6-month rolling means in the last 12 months (order-cycle insensitive)
         x_tmean12   trimmed mean of the last 12 months (largest and smallest month dropped)
  lvls   x_lvl12_sa / x_lvl24_sa / x_lvl36_sa   seasonally adjusted level over 12 / 24 / 36 months, after the
         latest known customer switch (the anchor level of postprocess.anchor_factor)
  lvlg   x_lvl36_fr / x_lvl36_sku   36-month mean deflated by the 12m/36m ratio of the region x family group or of
         the same SKU across regions (fixed composition)
  ewm    x_ewm10 / x_ewm25          exponentially weighted de-seasonalised level (alpha 0.10 / 0.25) after the switch
  ds     x_ma3_ds / x_ma6_ds        3- and 6-month means de-seasonalised with the region x family index
  agg    x_rf_s1 / x_rf_s2          target-month seasonal lags of the region x family aggregate (normalised by the
                                    aggregate's 12-month mean of the same year), x_s1_rel = s1 / x_rf_s1
  evp    x_ev_lr / x_ev_lr_signed   log EV-index path (2-month lead) vs its 12-month mean ending at the origin,
                                    signed +1 EV / -1 ICE / 0 Universal
  mdm    mdm_<macro>_<L>            macro value at t-L minus its mean over the 12 months ending at T-L
  gmr    x_gmr_fr / x_gmr_sku / x_gmr_fp   log(36-month mean / 12-month mean) of the series' group (fixed composition)
  fmac   x_fmac / x_evmac / x_icemac  log family macro multiplier (macro_adjust, shrink 1) and log EV / ICE adoption
                                    multipliers with elasticities fitted on data <= T
  ramp   x_ramp                     log(launch ramp at the target month's age / mean ramp over the 12 months ending
                                    at T), ramp curve of celeris.models.launch learned on data <= T (young series)
  struct x_struct / x_launch        forecast of the target month by celeris.models.structural (level x seasonality x
                                    order cycle) and celeris.models.launch (young series), divided by the scale
  pers   x_ac6 / x_vr6 / x_cv_ds    persistence of level changes: lag-1 autocorrelation of the six 6-month
                                    de-seasonalised means of the last 36 months, their variance relative to iid noise,
                                    and the noise CV of de-seasonalised months (which level window to trust)
  slope  x_slope36 / x_slope_fr     log-linear slope (per month) of the de-seasonalised series over the last 36 months
                                    (after the switch) and of its region x family group (seasonality removed)
  share  x_sh_sku / x_sh_fr         log of the series share of its SKU (resp. region x family) group over the last 12
                                    months relative to the same share over 36 months (fixed-composition groups)
  life   x_nl_fam_fut / x_nl_fam_past / x_eol_fam_fut / x_nl_fampt_fut   number of SKUs of the same family (or family x
                                    powertrain) whose Effective_Launch falls in (T, t] / (T-12, T], or whose Effective_EOL
                                    falls in (T, t]; lifecycle dates of the SKU master are known for every month
  anc    x_anc_h                    production level-anchor path at the target month (seasonally adjusted 36-month
                                    level after the switch x region-family index of the target month) / scale
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from celeris.models import launch as LA
from celeris.models import macro_adjust as MA
from celeris.models import structural as SM
from celeris.models.features import MACRO_LAGS, MACRO_USE
from celeris.models.features_pooled import PooledFeatureBuilder, _codes
from celeris.panel import Panel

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
    "ramp": ["x_ramp"],
    "struct": ["x_struct", "x_launch"],
    "pers": ["x_ac6", "x_vr6", "x_cv_ds"],
    "slope": ["x_slope36", "x_slope_fr"],
    "share": ["x_sh_sku", "x_sh_fr"],
    "life": ["x_nl_fam_fut", "x_nl_fam_past", "x_eol_fam_fut", "x_nl_fampt_fut"],
    "anc": ["x_anc_h"],
}
STATIC = {"lvl", "lvls", "lvlg", "ewm", "ds", "gmr", "pers", "slope", "share"}          # per series (same value for every horizon)
ALL_GROUPS = tuple(GROUPS)


def group_columns(groups) -> list[str]:
    return [c for g in groups for c in GROUPS[g]]


def pt_beta(p: Panel, T: int, app_value: str, fit_months: int = 48) -> float:
    """Elasticity of fixed-composition demand of one powertrain class to the EV adoption index (data <= T).
    Same estimator as celeris.models.macro_adjust.ev_beta, for any powertrain class."""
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


class R2FFeatureBuilder(PooledFeatureBuilder):
    def __init__(self, p: Panel, groups=ALL_GROUPS, extra=None):
        super().__init__(p, extra)
        self.r2f_groups = tuple(groups)
        att = p.att
        col = {c: att[c].fillna("NA").astype(str) for c in ["SKU_ID", "Region", "Product_Family",
                                                             "Powertrain_Application"]}
        self.groups["fp"] = _codes(col["Product_Family"] + "|" + col["Powertrain_Application"])
        ptv = col["Powertrain_Application"].values
        self.pt_sign = np.where(ptv == "EV", 1.0, np.where(ptv == "ICE", -1.0, 0.0))
        self.is_ev, self.is_ice = ptv == "EV", ptv == "ICE"
        self.ev_idx = p.macro["EV_Adoption_Index"].values.astype(float)

    # ------------------------------------------------------------------ per-origin state
    def origin_state(self, T: int) -> dict:
        st = super().origin_state(T)
        if "_r2f" in st:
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
            n = g.max() + 1
            return np.bincount(g, weights=np.where(ok, v, 0.0), minlength=n)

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
        # ---- lvlg: 36-month mean deflated by the group's 12m/36m ratio (fixed composition: full 36 months)
        for gk, nm in (("famreg", "x_lvl36_fr"), ("sku", "x_lvl36_sku")):
            g = self.groups[gk]
            gr = gratio(g, L12 / 12.0, S36 / 36.0, ok36)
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
        if "fmac" in self.r2f_groups:
            H = 19
            st["fmac"] = np.log(MA.multipliers(p, T, H, shrink=1.0)) if T >= 35 else np.zeros((S, H))
            ev = self.ev_idx
            ref = ev[max(0, T - 11):T + 1].mean()
            path = np.array([ev[min(T + h, p.M - 1)] - ref for h in range(1, H + 1)])
            b_ev, b_ice = pt_beta(p, T, "EV"), pt_beta(p, T, "ICE")
            st["evmac"] = np.where(self.is_ev[:, None], b_ev * path[None, :], 0.0)
            st["icemac"] = np.where(self.is_ice[:, None], b_ice * path[None, :], 0.0)
        if "ramp" in self.r2f_groups:
            R = LA.ramp_curve(p, T) if T >= 30 else np.clip(1 - np.exp(-np.arange(48) / 6.0), 0.1, 1.0)
            age = T - p.first
            acc, cnt = np.zeros(S), np.zeros(S)
            for j in range(12):
                k = age - j
                v = k >= 0
                acc += np.where(v, R[np.clip(k, 0, len(R) - 1)], 0.0)
                cnt += v
            st["ramp_R"] = R
            st["ramp_bar"] = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
        gs_ = self.r2f_groups
        if "struct" in gs_:
            st["F_struct"] = SM.predict(p, T, 19)
            st["F_launch"] = LA.predict(p, T, 19) if T >= 30 else np.zeros((S, 19))
        if "pers" in gs_ or "slope" in gs_:
            lo36 = max(0, T - 35)
            c36 = np.arange(lo36, T + 1)
            ds = Yf[:, c36] / np.maximum(si[:, mon[c36] - 1], 0.2)
            m36 = (known & act)[:, c36] & (c36[None, :] >= start0[:, None])
            if "pers" in gs_:
                nb = len(c36) // 6
                if nb >= 4:
                    off = len(c36) - nb * 6
                    B = ds[:, off:].reshape(S, nb, 6)
                    Mb = m36[:, off:].reshape(S, nb, 6)
                    okb = Mb.all(2).all(1)
                    bm = B.mean(2)
                    dv = bm - bm.mean(1, keepdims=True)
                    den = (dv ** 2).sum(1)
                    ac = np.where(okb & (den > 0), (dv[:, 1:] * dv[:, :-1]).sum(1) / np.maximum(den, 1e-12), np.nan)
                    wv = B.var(2, ddof=1).mean(1)                      # within-block monthly variance
                    vr = np.where(okb & (wv > 0), bm.var(1, ddof=1) / np.maximum(wv / 6.0, 1e-12), np.nan)
                    cv = np.where(okb, np.sqrt(wv) / np.maximum(bm.mean(1), 1e-6), np.nan)
                else:
                    ac = vr = cv = np.full(S, np.nan)
                st["x_ac6"], st["x_vr6"], st["x_cv_ds"] = ac, np.log1p(np.clip(vr, 0, 1e4)), cv
            if "slope" in gs_:
                tt = (c36 - T).astype(float)
                ly = np.log1p(ds)
                w = m36.astype(float)
                sw_ = w.sum(1)
                tm = (w * tt).sum(1) / np.maximum(sw_, 1)
                ym = (w * ly).sum(1) / np.maximum(sw_, 1)
                cov = (w * (tt - tm[:, None]) * (ly - ym[:, None])).sum(1)
                var = (w * (tt - tm[:, None]) ** 2).sum(1)
                st["x_slope36"] = np.where(sw_ >= 18, np.clip(cov / np.maximum(var, 1e-9), -0.1, 0.1), np.nan)
                g = self.groups["famreg"]
                full36 = m36.all(1)
                Ag = np.zeros((g.max() + 1, len(c36)))
                np.add.at(Ag, g[full36], Yf[np.ix_(full36, c36)])
                lg = np.log(np.maximum(Ag, 1e-3))
                mm = mon[c36]
                for k in range(1, 13):                                  # remove the group's own seasonality
                    cc = mm == k
                    if cc.any():
                        lg[:, cc] -= lg[:, cc].mean(1, keepdims=True)
                tmg = tt.mean()
                slg = ((tt - tmg)[None, :] * (lg - lg.mean(1, keepdims=True))).sum(1) / max(((tt - tmg) ** 2).sum(), 1e-9)
                okg = np.bincount(g[full36], minlength=g.max() + 1) >= 5
                st["x_slope_fr"] = np.where(okg[g] & (len(c36) >= 24), slg[g], np.nan)
        if "share" in gs_:
            for gk, nm in (("sku", "x_sh_sku"), ("famreg", "x_sh_fr")):
                g = self.groups[gk]
                n = g.max() + 1
                gl = np.bincount(g, weights=np.where(ok36, L12, 0.0), minlength=n)
                g3 = np.bincount(g, weights=np.where(ok36, S36, 0.0), minlength=n)
                sh12 = np.where(gl[g] > 0, L12 / np.maximum(gl[g], 1e-9), np.nan)
                sh36 = np.where(g3[g] > 0, S36 / np.maximum(g3[g], 1e-9), np.nan)
                st[nm] = np.where(ok36 & (sh36 > 0), np.log((sh12 + 1e-4) / (sh36 + 1e-4)), np.nan)
        if "anc" in gs_:
            from .r2f_post import _anchor_level
            A, skip = _anchor_level(p, T, 19)
            st["anc_A"] = np.where(skip[:, None], np.nan, A) / sc[:, None]
        st["_r2f"] = True
        return st

    # ------------------------------------------------------------------ feature matrix
    def build(self, T: int, series: np.ndarray, hs=range(1, 20)):
        X, s, t, sc = super().build(T, series, hs)
        st = self.origin_state(T)
        p = self.p
        reps = len(X) // max(len(series), 1)
        gs = self.r2f_groups
        for gname in gs:
            if gname in STATIC:
                for c in GROUPS[gname]:
                    X[c] = np.tile(np.asarray(st[c], dtype=float)[series], reps)
        h = t - T
        if "agg" in gs:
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
        if "evp" in gs:
            ev = self.ev_idx
            L = 2
            ref = np.log(ev[max(0, T - L - 11):T - L + 1].mean())
            lr = np.log(ev[np.clip(t - L, 0, p.M - 1)]) - ref
            X["x_ev_lr"] = lr
            X["x_ev_lr_signed"] = lr * self.pt_sign[s]
        if "mdm" in gs:
            for j, c in enumerate(MACRO_USE):
                for L in MACRO_LAGS:
                    ref = self.macro[max(0, T - L - 11):T - L + 1, j].mean()
                    X[f"mdm_{c[:12]}_{L}"] = self.macro[np.clip(t - L, 0, p.M - 1), j] - ref
        if "life" in gs:
            if not hasattr(self, "_sku_li"):
                a = p.att
                first = a.drop_duplicates("SKU_ID").set_index("SKU_ID")
                self._sku_li = np.array([int(p.launch_idx[i]) for i in a.drop_duplicates("SKU_ID").index])
                self._sku_ei = np.array([int(p.eol_idx[i]) for i in a.drop_duplicates("SKU_ID").index])
                fam_codes = pd.factorize(a.Product_Family.astype(str))[0]
                fp_codes = self.groups["fp"]
                idx0 = a.drop_duplicates("SKU_ID").index.values
                self._sku_fam = fam_codes[idx0]
                self._sku_fp = fp_codes[idx0]
                self._ser_fam = fam_codes
            li, ei = self._sku_li, self._sku_ei
            nf = self._ser_fam.max() + 1
            nfp = self.groups["fp"].max() + 1
            past = np.bincount(self._sku_fam, weights=((li > T - 12) & (li <= T)).astype(float), minlength=nf)
            X["x_nl_fam_past"] = past[self._ser_fam[s]]
            for name, vals, codes, ncode, ser_codes in (
                    ("x_nl_fam_fut", li, self._sku_fam, nf, self._ser_fam[s]),
                    ("x_eol_fam_fut", ei, self._sku_fam, nf, self._ser_fam[s]),
                    ("x_nl_fampt_fut", li, self._sku_fp, nfp, self.groups["fp"][s])):
                out = np.zeros(len(s))
                for hh in np.unique(h):
                    tt = T + hh
                    cnt = np.bincount(codes, weights=((vals > T) & (vals <= tt)).astype(float), minlength=ncode)
                    m = h == hh
                    out[m] = cnt[ser_codes[m]]
                X[name] = out
        if "anc" in gs:
            X["x_anc_h"] = st["anc_A"][s, h - 1]
        if "struct" in gs:
            scs = st["scale"][s]
            X["x_struct"] = st["F_struct"][s, h - 1] / scs
            X["x_launch"] = st["F_launch"][s, h - 1] / scs
        if "ramp" in gs:
            R = st["ramp_R"]
            k = np.clip(T - p.first[s] + h, 0, len(R) - 1)
            X["x_ramp"] = np.log(R[k] / st["ramp_bar"][s])
        if "fmac" in gs:
            X["x_fmac"] = st["fmac"][s, h - 1]
            X["x_evmac"] = st["evmac"][s, h - 1]
            X["x_icemac"] = st["icemac"][s, h - 1]
        return X, s, t, sc
