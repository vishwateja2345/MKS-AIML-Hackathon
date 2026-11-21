"""Post-model level correction for the global GBM (prefix lb = level / bias).

Why: the GBM forecasts each series from its own recent history (per-series CV ~0.3), so the common movement of a
product group over the next 19 months is learned only weakly: the macro cycle (PMI / new-vehicle orders / auto
production lead family demand by 1-4 months), the EV adoption curve (EV-only SKUs follow the EV adoption index,
ICE SKUs move against it) and the launch ramp of young series. In the backtest the GBM carries momentum forward:
EV -25% in 2023 (growth under-forecast), +28% in 2025 (EV adoption had flattened); Universal -6% in 2023-09/2024-03
(missed macro upswing).

How: a log-linear correction of the base forecast F at series s, horizon h,

    F'(s, h) = F(s, h) * exp( sum_j beta_j * z_j(s, T, h) ),

with a handful of physically motivated signals z_j that are all known at the origin T (macro values are known for
every month, calendar/lifecycle data too; nothing uses actuals after T):

  lm     log family macro multiplier (celeris.models.macro_adjust, shrink 1): indicator path vs trailing mean
  ev     EV-only SKUs: elasticity(EV index) x (EV index at T+h - trailing mean), elasticity fitted on data <= T
  ice    ICE SKUs: same with the ICE elasticity (negative)
  gg     damping of the GBM's implied growth for the series' (family x powertrain) group: log(group GBM / group
         trailing seasonal level), mature series only
  ramp   young series: log(ramp(age+h) / ramp over the trailing 12 months), from the launch curve (data <= T)
  y12    1[series younger than 12 months at T]
  const  1

The coefficients beta are fitted by minimising SKU-region-month WAPE (L1, the competition metric, so the
correction targets the median rather than the mean) over EARLIER origins, using only (origin, month) pairs whose
actual is known at T (nested, leakage-free), with a small ridge penalty toward 0 (= no correction).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..panel import Panel
from . import macro_adjust as MA

FEATURES = ["lm", "ev", "ice", "gg", "ramp", "y12", "const"]


# ----------------------------------------------------------------------------------------------- helpers
_HCACHE: dict = {}


def _hist(p: Panel, T: int):
    """Interpolated training target up to T (inside gaps), 0 outside active spans / unknown; ok mask."""
    key = (id(p), T)
    if key in _HCACHE:
        return _HCACHE[key]
    Y = p.history(T, "Y")[:, :T + 1].astype(float)
    Yi = pd.DataFrame(Y.T).interpolate(limit_area="inside").T.values
    ok = ~np.isnan(Yi) & p.active[:, :T + 1]
    Yi = np.where(ok, Yi, 0.0)
    if len(_HCACHE) > 40:
        _HCACHE.clear()
    _HCACHE[key] = (Yi, ok)
    return Yi, ok


def group_labels(p: Panel, kind: str = "fampt") -> np.ndarray:
    fam = pd.Series(p.family).astype(str)
    pt = pd.Series(p.att.Powertrain_Application.values).astype(str)
    reg = pd.Series(p.region).astype(str)
    g = {"fam": fam, "pt": pt, "fampt": fam + "|" + pt, "famreg": fam + "|" + reg,
         "famptreg": fam + "|" + pt + "|" + reg}[kind]
    return g.values


def seasonal_index(p: Panel, T: int, years: int = 3) -> np.ndarray:
    """[S, 12] region x family multiplicative month index from the last `years` years <= T."""
    Yi, ok = _hist(p, T)
    lo = max(0, T - 12 * years + 1)
    mon = p.month_num[lo:T + 1]
    grp = pd.Series(p.region).astype(str) + "|" + pd.Series(p.family).astype(str)
    si = np.ones((p.S, 12))
    for _, rows in grp.groupby(grp).groups.items():
        rows = np.asarray(rows)
        tot = Yi[rows, lo:T + 1].sum(0)
        if tot.mean() > 0:
            si[rows] = [tot[mon == m].mean() / tot.mean() if (mon == m).any() else 1.0 for m in range(1, 13)]
    return si


def pt_beta(p: Panel, T: int, pt: str, fit_months: int = 48) -> float:
    """Elasticity of fixed-composition demand of powertrain `pt` relative to Universal SKUs of the same families
    to the EV adoption index (data <= T). The ratio removes the common macro cycle."""
    app = p.att.Powertrain_Application.values
    ev = p.macro["EV_Adoption_Index"].values
    lo = max(p.mpos["2021-01"], T - fit_months + 1)
    cols = np.arange(lo, T + 1)
    Yi, ok = _hist(p, T)
    full = ok[:, cols].all(1) & (p.region != "Middle East & Africa")
    rows = (app == pt) & full
    if rows.sum() < 10:
        return 0.0
    fams = np.unique(p.family[rows])
    uni = (app == "Universal") & full & np.isin(p.family, fams)
    num = Yi[np.ix_(rows, cols)].sum(0)
    den = Yi[np.ix_(uni, cols)].sum(0)
    y = np.log(np.maximum(num, 1.0) / np.maximum(den, 1.0))
    mo = p.month_num[cols]
    D = np.column_stack([(mo == m).astype(float) for m in range(2, 13)])
    X = np.column_stack([np.ones(len(cols)), D, ev[cols]])
    return float(np.linalg.lstsq(X, y, rcond=None)[0][-1])


def ramp_curve(p: Panel, T: int, horizon: int = 60) -> np.ndarray:
    from .launch import ramp_curve as rc
    R = rc(p, T, horizon=horizon)
    return np.where(np.isfinite(R), R, 1.0)


# ----------------------------------------------------------------------------------------------- features
def features(p: Panel, T: int, H: int, F: np.ndarray, which=FEATURES) -> dict:
    """{name: [S, H] array} of correction signals known at T (F = base forecast at T)."""
    S = p.S
    app = p.att.Powertrain_Application.values
    out = {}
    hs = np.arange(1, H + 1)
    ts = np.minimum(T + hs, p.M - 1)
    age_T = T - p.first
    if "lm" in which:
        out["lm"] = np.log(MA.multipliers(p, T, H, shrink=1.0, min_r2=0.0))
    if "ev" in which or "ice" in which:
        ev = p.macro["EV_Adoption_Index"].values
        dev = ev[ts] - ev[max(0, T - 11):T + 1].mean()
        if "ev" in which:
            b = pt_beta(p, T, "EV")
            out["ev"] = np.where((app == "EV")[:, None], b * dev[None, :], 0.0)
        if "ice" in which:
            b = pt_beta(p, T, "ICE")
            out["ice"] = np.where((app == "ICE")[:, None], b * dev[None, :], 0.0)
    if "gg" in which or "ggs" in which:
        Yi, ok = _hist(p, T)
        si = seasonal_index(p, T)
        mon_tr = p.month_num[T - 11:T + 1] - 1
        L12 = Yi[:, T - 11:T + 1].sum(1) / np.maximum(si[:, mon_tr].sum(1), 1e-6)    # de-seasonalised level
        Lexp = L12[:, None] * si[:, p.month_num[ts] - 1]                            # [S, H]
        mature = (age_T >= 24) & ok[:, T - 11:T + 1].all(1) & (L12 > 0)
        if "gg" in which:
            lab = group_labels(p, "fampt")
            gg = np.zeros((S, H))
            for g in np.unique(lab):
                rows = lab == g
                m = rows & mature
                if m.sum() < 5:
                    continue
                gg[rows] = np.log(np.maximum(F[m].sum(0), 1e-6) / np.maximum(Lexp[m].sum(0), 1e-6))[None, :]
            out["gg"] = np.clip(gg, -1, 1)
        if "ggs" in which:
            r = np.where(mature[:, None], np.log((F + 1) / (Lexp + 1)), 0.0)
            out["ggs"] = np.clip(r, -1.5, 1.5)
    if "ramp" in which or "y12" in which or "y24" in which:
        if "ramp" in which:
            R = ramp_curve(p, T)
            K = len(R) - 1
            z = np.zeros((S, H))
            young = (age_T >= 0) & (age_T < 36)
            for s in np.flatnonzero(young):
                a = age_T[s]
                past = R[np.clip(np.arange(max(0, a - 11), a + 1), 0, K)].mean()
                fut = R[np.clip(a + hs, 0, K)]
                z[s] = np.log(fut / max(past, 1e-3))
            out["ramp"] = np.clip(z, 0, 2.5)
        if "y12" in which:
            out["y12"] = np.repeat(((age_T >= 0) & (age_T < 12)).astype(float)[:, None], H, axis=1)
        if "y24" in which:
            out["y24"] = np.repeat(((age_T >= 12) & (age_T < 24)).astype(float)[:, None], H, axis=1)
    if "lm0" in which:
        out["lm0"] = np.log(macro_mult_origin_ref(p, T, H))
    if any(k in which for k in ("gg_ev", "gg_ice", "gg_uni", "gmom", "gmr", "gg_h")):
        Yi, ok = _hist(p, T)
        si = seasonal_index(p, T)
        mon_tr = p.month_num[T - 11:T + 1] - 1
        L12 = Yi[:, T - 11:T + 1].sum(1) / np.maximum(si[:, mon_tr].sum(1), 1e-6)
        L3 = Yi[:, T - 2:T + 1].sum(1) / np.maximum(si[:, p.month_num[T - 2:T + 1] - 1].sum(1), 1e-6)
        lo36 = max(0, T - 35)
        L36 = Yi[:, lo36:T + 1].sum(1) / np.maximum(si[:, p.month_num[lo36:T + 1] - 1].sum(1), 1e-6)
        Lexp = L12[:, None] * si[:, p.month_num[ts] - 1]
        mature = (age_T >= 24) & ok[:, T - 11:T + 1].all(1) & (L12 > 0)
        mature36 = (age_T >= 48) & ok[:, lo36:T + 1].all(1) & (L12 > 0)
        lab = group_labels(p, "fampt")
        gg = np.zeros((S, H)); gm = np.zeros((S, H)); gr = np.zeros((S, H))
        for g in np.unique(lab):
            rows = lab == g
            m = rows & mature
            if m.sum() >= 5:
                gg[rows] = np.log(np.maximum(F[m].sum(0), 1e-6) / np.maximum(Lexp[m].sum(0), 1e-6))[None, :]
                gm[rows] = np.log(max(L3[m].sum(), 1e-6) / max(L12[m].sum(), 1e-6))
            m36 = rows & mature36
            if m36.sum() >= 5:
                gr[rows] = np.log(max(L36[m36].sum(), 1e-6) / max(L12[m36].sum(), 1e-6))
        gg = np.clip(gg, -1, 1)
        for k, ptv in (("gg_ev", "EV"), ("gg_ice", "ICE"), ("gg_uni", "Universal")):
            if k in which:
                out[k] = np.where((app == ptv)[:, None], gg, 0.0)
        if "gg_h" in which:
            out["gg_h"] = gg * (hs[None, :] / H)
        if "gmom" in which:
            out["gmom"] = np.clip(gm, -1, 1)
        if "gmr" in which:
            out["gmr"] = np.clip(gr, -1, 1)
    if any(k in which for k in ("smr", "smr24", "sl3", "sl6")):
        Yi, ok = _hist(p, T)
        si = seasonal_index(p, T)

        def lvl(k):
            lo = max(0, T - k + 1)
            return Yi[:, lo:T + 1].sum(1) / np.maximum(si[:, p.month_num[lo:T + 1] - 1].sum(1), 1e-6)
        L12 = lvl(12)
        if "smr" in which:
            okk = (age_T >= 36) & ok[:, T - 35:T + 1].all(1)
            out["smr"] = np.repeat(np.where(okk, np.clip(np.log((lvl(36) + 1) / (L12 + 1)), -1, 1), 0.0)[:, None], H, 1)
        if "smr24" in which:
            okk = (age_T >= 24) & ok[:, T - 23:T + 1].all(1)
            out["smr24"] = np.repeat(np.where(okk, np.clip(np.log((lvl(24) + 1) / (L12 + 1)), -1, 1), 0.0)[:, None], H, 1)
        if "sl3" in which:
            okk = (age_T >= 12) & ok[:, T - 11:T + 1].all(1)
            out["sl3"] = np.repeat(np.where(okk, np.clip(np.log((lvl(3) + 1) / (L12 + 1)), -1, 1), 0.0)[:, None], H, 1)
        if "sl6" in which:
            okk = (age_T >= 12) & ok[:, T - 11:T + 1].all(1)
            out["sl6"] = np.repeat(np.where(okk, np.clip(np.log((lvl(6) + 1) / (L12 + 1)), -1, 1), 0.0)[:, None], H, 1)
    if any(k in which for k in ("evr", "icer", "evr_h", "lm_h", "ev2")):
        ev = p.macro["EV_Adoption_Index"].values
        dev = ev[ts] - ev[max(0, T - 11):T + 1].mean()          # EV index path vs its trailing 12-month mean
        if "evr" in which:
            out["evr"] = np.where((app == "EV")[:, None], dev[None, :] / 10.0, 0.0)
        if "icer" in which:
            out["icer"] = np.where((app == "ICE")[:, None], dev[None, :] / 10.0, 0.0)
        if "evr_h" in which:
            out["evr_h"] = np.where((app == "EV")[:, None], dev[None, :] / 10.0 * (hs[None, :] / H), 0.0)
        if "ev2" in which:
            b = pt_beta2(p, T, "EV")
            out["ev2"] = np.where((app == "EV")[:, None], b * dev[None, :], 0.0)
        if "lm_h" in which:
            out["lm_h"] = np.log(MA.multipliers(p, T, H, shrink=1.0, min_r2=0.0)) * (hs[None, :] / H)
    if "const" in which:
        out["const"] = np.ones((S, H))
    return {k: out[k] for k in which}


def pt_beta2(p: Panel, T: int, pt: str, fit_months: int = 48, min_months: int = 18) -> float:
    """Robust version of pt_beta: no month dummies (the EV/Universal ratio has no common seasonality),
    at least `min_months` of data, else 0."""
    app = p.att.Powertrain_Application.values
    ev = p.macro["EV_Adoption_Index"].values
    lo = max(p.mpos["2021-01"], T - fit_months + 1)
    cols = np.arange(lo, T + 1)
    if len(cols) < min_months:
        return 0.0
    Yi, ok = _hist(p, T)
    full = ok[:, cols].all(1) & (p.region != "Middle East & Africa")
    rows = (app == pt) & full
    if rows.sum() < 10:
        return 0.0
    fams = np.unique(p.family[rows])
    uni = (app == "Universal") & full & np.isin(p.family, fams)
    y = np.log(np.maximum(Yi[np.ix_(rows, cols)].sum(0), 1.0) / np.maximum(Yi[np.ix_(uni, cols)].sum(0), 1.0))
    X = np.column_stack([np.ones(len(cols)), ev[cols]])
    return float(np.linalg.lstsq(X, y, rcond=None)[0][-1])


def macro_mult_origin_ref(p: Panel, T: int, H: int, models: dict | None = None) -> np.ndarray:
    """Family macro multiplier (shrink 1) with the indicator referenced to its value at T-L instead of the
    trailing 12-month mean (the GBM's own macro features are deltas to the origin value)."""
    models = models or MA.fit_family_models(p, T)
    out = np.ones((p.S, H))
    for f, m in models.items():
        x = p.macro[m["indicator"]].values
        L = m["lag"]
        ref = x[max(0, T - L)]
        rows = p.family == f
        for h in range(1, H + 1):
            out[rows, h - 1] = np.exp(m["beta"] * (x[min(T + h - L, p.M - 1)] - ref))
    return out


# ----------------------------------------------------------------------------------------------- fit / apply
def fit_beta(A: np.ndarray, F: np.ndarray, Z: np.ndarray, ridge: float = 0.0, bounds=None, x0=None):
    """beta minimising sum |A - F exp(Z beta)| / sum A + ridge * ||beta||^2 (L-BFGS-B with the L1 subgradient)."""
    sA = A.sum()
    K = Z.shape[1]

    def obj(b):
        k = np.exp(np.clip(Z @ b, -3, 3))
        fk = F * k
        e = A - fk
        val = np.abs(e).sum() / sA + ridge * (b ** 2).sum()
        g = -(np.sign(e) * fk) @ Z / sA + 2 * ridge * b
        return val, g

    res = minimize(obj, np.zeros(K) if x0 is None else x0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options=dict(maxiter=500))
    return res.x, res.fun


def apply(F: np.ndarray, feats: dict, beta: dict, clip=(0.5, 2.0)) -> np.ndarray:
    lk = np.zeros_like(F)
    for k, b in beta.items():
        lk += b * feats[k]
    return F * np.clip(np.exp(lk), clip[0], clip[1])
