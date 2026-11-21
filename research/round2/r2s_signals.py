"""r2s: leak-free correction signals for a log-linear post-correction of the ensemble forecast.

All signals at origin T use only: actuals <= T (Panel.history), customer switches known at T (Panel.switch_at),
macro indicators and calendar / lifecycle data (allowed for every month).

The base forecast F [S, H] enters series / group aggregates ONLY through cells in `mask` [S, H] (the cells that
exist: in the backtest the scored rows, in the final forecast every cell). Numerator and denominator of every
ratio are summed over the same cells, so a missing month does not bias a series' ratio.

signals(p, T, F, mask) -> dict name -> [S, H] float array
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from celeris.panel import Panel
from celeris.models import macro_adjust as MA
from celeris.models.baselines import seasonal_index as _bl_seasonal_index

_CACHE: dict = {}


def _hist(p: Panel, T: int):
    """Interpolated training target up to T (inside gaps), 0 outside; known mask (observed and active)."""
    key = ("hist", id(p), T)
    if key in _CACHE:
        return _CACHE[key]
    Y = p.history(T, "Y")[:, :T + 1].astype(float)
    known = ~np.isnan(Y) & p.active[:, :T + 1]
    Yi = pd.DataFrame(Y.T).interpolate(limit_area="inside").T.values
    ok = ~np.isnan(Yi) & p.active[:, :T + 1]
    Yi = np.where(ok, Yi, 0.0)
    if len(_CACHE) > 60:
        _CACHE.clear()
    _CACHE[key] = (Yi, ok, known)
    return Yi, ok, known


def seasonal_index(p: Panel, T: int) -> np.ndarray:
    key = ("si", id(p), T)
    if key not in _CACHE:
        _CACHE[key] = _bl_seasonal_index(p, T)           # region x family, last 3 years <= T
    return _CACHE[key]


def target_months(p: Panel, T: int, H: int) -> np.ndarray:
    return np.array([((p.month_num[T] + h - 1) % 12) + 1 for h in range(1, H + 1)])


def trailing_level(p: Panel, T: int, k: int, post_switch: bool = True):
    """De-seasonalised mean monthly level over the last k months (known months after the latest known switch).
    Returns (level [S], n_months [S])."""
    Yi, ok, known = _hist(p, T)
    si = seasonal_index(p, T)
    start = np.maximum(p.first, T - k + 1)
    if post_switch:
        sw = p.switch_at(T)
        start = np.maximum(start, np.where(sw >= 0, sw, 0))
    cols = np.arange(T + 1)
    m = known & (cols[None, :] >= start[:, None])
    n = m.sum(1)
    mon = p.month_num[:T + 1]
    num = (np.where(m, Yi, 0.0)).sum(1)
    den = (si[:, mon - 1] * m).sum(1)
    lvl = np.where(n > 0, num / np.maximum(den, 1e-6), np.nan)
    return lvl, n


def intermittency_at(p: Panel, T: int, window: int = 36) -> np.ndarray:
    """Syntetos-Boylan class from the last `window` known months <= T (no look-ahead). 0 Smooth, 1 Erratic,
    2 Intermittent, 3 Lumpy, 4 insufficient."""
    Yi, ok, known = _hist(p, T)
    lo = max(0, T - window + 1)
    Y = Yi[:, lo:]
    kn = known[:, lo:]
    nzm = (Y > 0) & kn
    n = kn.sum(1)
    nnz = nzm.sum(1)
    adi = np.where(nnz > 0, n / np.maximum(nnz, 1), np.inf)
    mu = np.where(nnz > 0, (Y * nzm).sum(1) / np.maximum(nnz, 1), 0.0)
    var = np.where(nnz > 0, ((Y - mu[:, None]) ** 2 * nzm).sum(1) / np.maximum(nnz, 1), 0.0)
    cv2 = np.where(mu > 0, var / np.maximum(mu, 1e-9) ** 2, 0.0)
    cls = np.where(adi < 1.32, np.where(cv2 < 0.49, 0, 1), np.where(cv2 < 0.49, 2, 3))
    return np.where(nnz < 2, 4, cls)


def group_labels(p: Panel, kind: str = "fampt") -> np.ndarray:
    fam = pd.Series(p.family).astype(str)
    pt = pd.Series(p.att.Powertrain_Application.values).astype(str)
    reg = pd.Series(p.region).astype(str)
    return {"fam": fam, "pt": pt, "fampt": fam + "|" + pt, "famreg": fam + "|" + reg,
            "famptreg": fam + "|" + pt + "|" + reg}[kind].values


def pt_beta(p: Panel, T: int, pt: str, fit_months: int = 48) -> float:
    """Elasticity (to the EV adoption index) of fixed-composition demand of powertrain `pt` relative to Universal
    SKUs of the same families, data <= T (round-1 lb_level.pt_beta, recomputed here)."""
    app = p.att.Powertrain_Application.values
    ev = p.macro["EV_Adoption_Index"].values
    lo = max(p.mpos["2021-01"], T - fit_months + 1)
    cols = np.arange(lo, T + 1)
    if len(cols) < 12:
        return 0.0
    Yi, ok, known = _hist(p, T)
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


def _safe_log_ratio(num, den, lo=-2.0, hi=2.0):
    r = np.where((num > 0) & (den > 0), np.log(np.maximum(num, 1e-9) / np.maximum(den, 1e-9)), 0.0)
    return np.clip(r, lo, hi)


def signals(p: Panel, T: int, F: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """Correction signals [S, H] at origin T for base forecast F (only cells in `mask` enter aggregates)."""
    S, H = F.shape
    mask = np.ones((S, H), dtype=bool) if mask is None else mask.astype(bool)
    Fm = np.where(mask, F, 0.0)
    app = p.att.Powertrain_Application.values
    hs = np.arange(1, H + 1)
    ts = np.minimum(T + hs, p.M - 1)
    tm = target_months(p, T, H)
    si = seasonal_index(p, T)
    SI = si[:, tm - 1]                                     # [S, H] seasonal index of the target months
    age = T - p.first
    out = {}
    # ---------------- macro and EV (paths known for the forecast window)
    out["lm"] = np.log(MA.multipliers(p, T, H, shrink=1.0))
    out["lm0"] = np.log(MA.multipliers(p, T, H, shrink=1.0, min_r2=0.0))
    out["ev"] = np.log(MA.ev_multipliers(p, T, H, 1.0))
    evi = p.macro["EV_Adoption_Index"].values
    dev = evi[ts] - evi[max(0, T - 11):T + 1].mean()
    out["evr"] = np.where((app == "EV")[:, None], dev[None, :] / 10.0, 0.0)
    out["icer"] = np.where((app == "ICE")[:, None], dev[None, :] / 10.0, 0.0)
    out["evrel"] = np.where((app == "EV")[:, None], pt_beta(p, T, "EV") * dev[None, :], 0.0)
    out["icerel"] = np.where((app == "ICE")[:, None], pt_beta(p, T, "ICE") * dev[None, :], 0.0)
    # ---------------- series trailing levels vs the forecast level (same cells)
    sF = Fm.sum(1)
    helios = p.helios_step.any(1)
    lv = {}
    for k in (3, 6, 12, 24, 36, 48):
        lvl, n = trailing_level(p, T, k)
        lv[k] = (lvl, n)
        A = np.where(np.isfinite(lvl)[:, None], np.nan_to_num(lvl)[:, None] * SI, 0.0)
        sA = np.where(mask, A, 0.0).sum(1)
        need = {3: 3, 6: 5, 12: 9, 24: 18, 36: 24, 48: 36}[k]
        okk = (n >= need) & (sF > 0) & (sA > 0) & ~helios
        out[f"l{k}"] = np.repeat(np.where(okk, _safe_log_ratio(sA, sF), 0.0)[:, None], H, axis=1)
        out[f"l{k}_ok"] = np.repeat(okk.astype(float)[:, None], H, axis=1)
    # production anchor ratio (36-month window, >= 24 months, not Helios), log of clip(A / F, 0.3, 3)
    lvl36, n36 = lv[36]
    A36 = np.nan_to_num(lvl36)[:, None] * SI
    sA36 = np.where(mask, A36, 0.0).sum(1)
    ratio = np.where((sF > 0) & np.isfinite(lvl36), np.clip(sA36 / np.maximum(sF, 1e-9), 0.3, 3.0), 1.0)
    anc = np.where((n36 < 24) | helios, 0.0, np.log(ratio))
    out["anc"] = np.repeat(anc[:, None], H, axis=1)
    # ---------------- group signals (family x powertrain), mature series only
    Yi, ok, known = _hist(p, T)
    L12, n12 = lv[12]
    L12 = np.nan_to_num(L12)
    Lexp = L12[:, None] * SI
    mature = (age >= 24) & ok[:, max(0, T - 11):T + 1].all(1) & (L12 > 0) & (n12 >= 12)
    lvl36_full, n36f = trailing_level(p, T, 36, post_switch=False)
    lvl12_full, n12f = trailing_level(p, T, 12, post_switch=False)
    mature36 = (age >= 48) & (n36f >= 36) & (np.nan_to_num(lvl12_full) > 0)
    for kind in ("fampt", "famreg", "fam"):
        lab = group_labels(p, kind)
        gg = np.zeros((S, H))
        ggt = np.zeros((S, H))
        gmr = np.zeros((S, H))
        for g in np.unique(lab):
            rows = lab == g
            m = rows & mature
            if m.sum() >= 5:
                num = Fm[m].sum(0)
                den = np.where(mask[m], Lexp[m], 0.0).sum(0)
                gg[rows] = _safe_log_ratio(num, den, -1, 1)[None, :]
                ggt[rows] = float(_safe_log_ratio(num.sum(), den.sum(), -1, 1))
            m36 = rows & mature36
            if m36.sum() >= 5:
                gmr[rows] = float(_safe_log_ratio(np.nan_to_num(lvl36_full[m36]).sum(),
                                                  np.nan_to_num(lvl12_full[m36]).sum(), -1, 1))
        sfx = "" if kind == "fampt" else "_" + kind
        out["gg" + sfx] = gg
        out["ggt" + sfx] = ggt
        out["gmr" + sfx] = gmr
    # series-level implied growth of the forecast vs trailing 12-month level (mature only)
    sL = np.where(mask, Lexp, 0.0).sum(1)
    out["ggs"] = np.repeat(np.where(mature, _safe_log_ratio(sF, sL, -1.5, 1.5), 0.0)[:, None], H, axis=1)
    # ---------------- shape: forecast month vs the series' mean forecast (sharpening / flattening)
    nF = np.maximum(mask.sum(1), 1)
    Fbar = sF / nF
    out["shape"] = np.where(mask & (Fbar[:, None] > 0),
                            np.clip(np.log((F + 0.05 * Fbar[:, None] + 1e-3) / (1.05 * Fbar[:, None] + 1e-3)), -3, 1),
                            0.0)
    # ---------------- static descriptors (for segmenting coefficients)
    out["h"] = np.repeat(hs[None, :].astype(float), S, axis=0)
    out["age"] = np.repeat(np.clip(age, -1, 200).astype(float)[:, None], H, axis=1)
    out["icls"] = np.repeat(intermittency_at(p, T).astype(float)[:, None], H, axis=1)
    m12 = np.nan_to_num(trailing_level(p, T, 12, post_switch=False)[0])
    out["lvl12"] = np.repeat(m12[:, None], H, axis=1)
    out["Fbar"] = np.repeat(Fbar[:, None], H, axis=1)
    out["const"] = np.ones((S, H))
    return out


def series_stats(p: Panel, T: int, window: int = 24) -> dict:
    """Per-series noise statistics at T from known months in the last `window` months (after the latest known
    switch): CV of de-seasonalised non-zero demand, zero share, and the log-normal median/mean factor."""
    Yi, ok, known = _hist(p, T)
    si = seasonal_index(p, T)
    sw = p.switch_at(T)
    start = np.maximum(np.maximum(p.first, np.where(sw >= 0, sw, 0)), T - window + 1)
    cols = np.arange(T + 1)
    m = known & (cols[None, :] >= start[:, None])
    mon = p.month_num[:T + 1]
    Yd = Yi / np.maximum(si[:, mon - 1], 0.05)
    nz = m & (Yi > 0)
    n = nz.sum(1)
    mu = np.where(n > 0, (Yd * nz).sum(1) / np.maximum(n, 1), 0.0)
    var = np.where(n > 1, (((Yd - mu[:, None]) ** 2) * nz).sum(1) / np.maximum(n - 1, 1), 0.0)
    cv = np.where(mu > 0, np.sqrt(var) / np.maximum(mu, 1e-9), 0.0)
    zs = np.where(m.sum(1) > 0, ((Yi == 0) & m).sum(1) / np.maximum(m.sum(1), 1), 0.0)
    # log-normal: median = mean / sqrt(1 + cv^2)
    lmed = -0.5 * np.log1p(np.clip(cv, 0, 3) ** 2)
    # month-to-month noise on the log scale (consecutive non-zero months, de-seasonalised)
    lY = np.where(nz, np.log(np.maximum(Yd, 1e-6)), np.nan)
    dl = np.diff(lY, axis=1)
    sd_dl = np.nanstd(np.where(np.isfinite(dl), dl, np.nan), axis=1)
    return {"cv": cv, "zs": zs, "lmed": np.where(n >= 6, lmed, 0.0), "n_nz": n.astype(float),
            "sd_dl": np.nan_to_num(sd_dl)}


def series_dynamics(p: Panel, T: int) -> dict:
    """Level dynamics per series at T (known months only, after the latest known switch, de-seasonalised):
    slope36   log-linear trend per month over the last 36 months
    wander    sd of the log 12-month rolling level (12 months apart) over the last 48 months: how much the level
              wanders (high -> the latest level persists, low -> mean reversion)
    spread    (computed elsewhere) member disagreement."""
    Yi, ok, known = _hist(p, T)
    si = seasonal_index(p, T)
    sw = p.switch_at(T)
    start = np.maximum(p.first, np.where(sw >= 0, sw, 0))
    mon = p.month_num[:T + 1]
    Yd = Yi / np.maximum(si[:, mon - 1], 0.05)
    S = p.S
    lo = max(0, T - 35)
    cols = np.arange(lo, T + 1)
    m = known[:, cols] & (cols[None, :] >= start[:, None])
    # 3-month block means to absorb ordering cycles, then log-linear slope
    x = (cols - T).astype(float)
    yv = np.where(m, Yd[:, cols], 0.0)
    n = m.sum(1)
    mx = np.where(n > 0, (x[None, :] * m).sum(1) / np.maximum(n, 1), 0)
    my = np.where(n > 0, yv.sum(1) / np.maximum(n, 1), 0)
    cov = ((x[None, :] - mx[:, None]) * (yv - my[:, None]) * m).sum(1)
    var = (((x[None, :] - mx[:, None]) ** 2) * m).sum(1)
    slope = np.where((n >= 24) & (my > 0) & (var > 0), cov / np.maximum(var, 1e-9) / np.maximum(my, 1e-9), 0.0)
    # wander: 12-month block means at T, T-12, T-24, T-36 (needs 48 months)
    blocks = []
    for k in range(4):
        hi = T - 12 * k
        c = np.arange(max(0, hi - 11), hi + 1)
        mm = known[:, c] & (c[None, :] >= start[:, None])
        b = np.where(mm.sum(1) >= 9, (np.where(mm, Yd[:, c], 0)).sum(1) / np.maximum(mm.sum(1), 1), np.nan)
        blocks.append(b)
    B = np.log(np.maximum(np.column_stack(blocks), 1e-3))
    okb = np.isfinite(np.column_stack(blocks)).all(1) & (np.nan_to_num(np.column_stack(blocks)) > 0).all(1)
    wander = np.where(okb, np.nanstd(np.diff(B, axis=1), axis=1), 0.0)
    ac = np.zeros(S)
    if True:
        d = np.diff(B, axis=1)
        num = (d[:, 1:] * d[:, :-1]).sum(1)
        den = (d ** 2).sum(1)
        ac = np.where(okb & (den > 0), num / np.maximum(den, 1e-9), 0.0)
    return {"slope36": np.clip(slope, -0.05, 0.05), "wander": np.clip(wander, 0, 1), "okb": okb.astype(float),
            "blk_ac": np.clip(ac, -1, 1)}


def share_signals(p: Panel, T: int, F: np.ndarray, mask: np.ndarray, kinds=("famreg", "sku", "custreg", "fampt", "famptreg"),
                  windows=(12, 24, 36)) -> dict:
    """Hierarchical share anchor: log( share_k(s) x sum_{g} Fd / Fd(s) ), where Fd(s) is the series' mean
    de-seasonalised forecast over its masked cells and share_k the series' share of its group's de-seasonalised
    trailing level over k months (data <= T). Only series with a complete k-month window (after the latest known
    switch) and a positive forecast enter a group; others get 0."""
    S, H = F.shape
    tm = target_months(p, T, H)
    si = seasonal_index(p, T)
    SI = si[:, tm - 1]
    nm = mask.sum(1)
    Fd = np.where(nm > 0, np.where(mask, F / np.maximum(SI, 0.05), 0.0).sum(1) / np.maximum(nm, 1), 0.0)
    cust = p.att.Customer_Name.values
    app = p.att.Powertrain_Application.values
    lab_all = {"famreg": p.family + "|" + p.region, "sku": p.keys.SKU_ID.values,
               "custreg": cust + "|" + p.region, "fampt": p.family + "|" + app,
               "famptreg": p.family + "|" + app + "|" + p.region}
    helios = p.helios_step.any(1)
    out = {}
    for k in windows:
        lvl, n = trailing_level(p, T, k)
        elig = (n >= k) & np.isfinite(lvl) & (np.nan_to_num(lvl) > 0) & (Fd > 0) & ~helios
        lv = np.where(elig, np.nan_to_num(lvl), 0.0)
        for kind in kinds:
            lab = pd.factorize(pd.Series(lab_all[kind]).astype(str))[0]
            G = lab.max() + 1
            sl = np.bincount(lab, weights=lv, minlength=G)
            sf = np.bincount(lab, weights=np.where(elig, Fd, 0.0), minlength=G)
            ne = np.bincount(lab, weights=elig.astype(float), minlength=G)
            ok = elig & (ne[lab] >= 2)
            implied = np.where(ok, lv / np.maximum(sl[lab], 1e-9) * sf[lab], 0.0)
            z = np.where(ok, np.clip(np.log(np.maximum(implied, 1e-9) / np.maximum(Fd, 1e-9)), -1.5, 1.5), 0.0)
            out[f"sh_{kind}_{k}"] = np.repeat(z[:, None], H, axis=1)
    return out


def alt_levels(p: Panel, T: int, F: np.ndarray, mask: np.ndarray, halflives=(6, 12, 24)) -> dict:
    """Alternative long-run level estimators for the anchor (all de-seasonalised, known months after the latest known
    switch, data <= T), as log(level-implied horizon total / forecast total) over the masked cells:
      ew{hl}   exponentially weighted mean level (half-life hl months, 48-month window)
      med36    median of de-seasonalised monthly values over 36 months (robust to lumpy orders)
      blk36    median of the three 12-month block means (36 months)"""
    S, H = F.shape
    Yi, ok, known = _hist(p, T)
    si = seasonal_index(p, T)
    sw = p.switch_at(T)
    start = np.maximum(p.first, np.where(sw >= 0, sw, 0))
    mon = p.month_num[:T + 1]
    tm = target_months(p, T, H)
    SI = si[:, tm - 1]
    sF = np.where(mask, F, 0.0).sum(1)
    sSI = np.where(mask, SI, 0.0).sum(1)
    helios = p.helios_step.any(1)
    cols = np.arange(T + 1)
    out = {}
    lo = max(0, T - 47)
    c = cols[lo:]
    m = known[:, lo:] & (c[None, :] >= start[:, None])
    y = Yi[:, lo:]
    s_ = si[:, mon[lo:] - 1]
    for hl in halflives:
        w = 0.5 ** ((T - c) / hl)
        num = (np.where(m, y, 0) * w).sum(1)
        den = (np.where(m, s_, 0) * w).sum(1)
        lvl = np.where(m.sum(1) >= 24, num / np.maximum(den, 1e-9), np.nan)
        okk = np.isfinite(lvl) & (sF > 0) & ~helios & (np.nan_to_num(lvl) > 0)
        z = np.where(okk, _safe_log_ratio(np.nan_to_num(lvl) * sSI, sF, -1.2, 1.2), 0.0)
        out[f"ew{hl}"] = np.repeat(z[:, None], H, axis=1)
    lo = max(0, T - 35)
    c = cols[lo:]
    m = known[:, lo:] & (c[None, :] >= start[:, None])
    yd = np.where(m, Yi[:, lo:] / np.maximum(si[:, mon[lo:] - 1], 0.05), np.nan)
    med = np.nanmedian(yd, axis=1)
    okk = (m.sum(1) >= 24) & np.isfinite(med) & (sF > 0) & ~helios & (np.nan_to_num(med) > 0)
    out["med36"] = np.repeat(np.where(okk, _safe_log_ratio(np.nan_to_num(med) * sSI, sF, -1.2, 1.2), 0.0)[:, None], H, axis=1)
    bl = []
    for k in range(3):
        hi = T - 12 * k
        cc = np.arange(max(0, hi - 11), hi + 1)
        mm = known[:, cc] & (cc[None, :] >= start[:, None])
        num = np.where(mm, Yi[:, cc], 0).sum(1)
        den = np.where(mm, si[:, mon[cc] - 1], 0).sum(1)
        bl.append(np.where(mm.sum(1) >= 9, num / np.maximum(den, 1e-9), np.nan))
    B = np.column_stack(bl)
    bm = np.nanmedian(B, axis=1)
    okk = np.isfinite(B).all(1) & (sF > 0) & ~helios & (np.nan_to_num(bm) > 0)
    out["blk36"] = np.repeat(np.where(okk, _safe_log_ratio(np.nan_to_num(bm) * sSI, sF, -1.2, 1.2), 0.0)[:, None], H, axis=1)
    return out


def extra_signals(p: Panel, T: int, F: np.ndarray, mask: np.ndarray) -> dict:
    """ramp (launch curve, round-1 lb_level idea), MEA region age, origin-referenced macro, EW anchors with other
    windows / minimum months."""
    from celeris.models.launch import ramp_curve
    S, H = F.shape
    hs = np.arange(1, H + 1)
    age = T - p.first
    out = {}
    R = ramp_curve(p, T, horizon=60)
    R = np.where(np.isfinite(R), R, 1.0)
    K = len(R) - 1
    z = np.zeros((S, H))
    young = (age >= 0) & (age < 36)
    for s in np.flatnonzero(young):
        a = age[s]
        past = R[np.clip(np.arange(max(0, a - 11), a + 1), 0, K)].mean()
        z[s] = np.log(R[np.clip(a + hs, 0, K)] / max(past, 1e-3))
    out["ramp"] = np.clip(z, 0, 2.5)
    mea = p.region == "Middle East & Africa"
    out["mea"] = np.repeat(mea.astype(float)[:, None], H, axis=1)
    out["mea_h"] = np.where(mea[:, None], hs[None, :] / H, 0.0)
    # origin-referenced family macro (indicator at T+h-L vs at T-L)
    models = MA.fit_family_models(p, T)
    lo = np.zeros((S, H))
    for f, m in models.items():
        if m["partial_r2"] < 0.15:
            continue
        x = p.macro[m["indicator"]].values
        L = m["lag"]
        rows = p.family == f
        for h in hs:
            lo[rows, h - 1] = m["beta"] * (x[min(T + h - L, p.M - 1)] - x[max(0, T - L)])
    out["lmo"] = lo
    # EW anchors: window 36/60 months, half-lives 9/12/18, min months 12/24
    Yi, ok, known = _hist(p, T)
    si = seasonal_index(p, T)
    sw = p.switch_at(T)
    start = np.maximum(p.first, np.where(sw >= 0, sw, 0))
    mon = p.month_num[:T + 1]
    tm = target_months(p, T, H)
    SI = si[:, tm - 1]
    sF = np.where(mask, F, 0.0).sum(1)
    sSI = np.where(mask, SI, 0.0).sum(1)
    helios = p.helios_step.any(1)
    cols = np.arange(T + 1)
    for win in (36, 60):
        lo_ = max(0, T - win + 1)
        c = cols[lo_:]
        m = known[:, lo_:] & (c[None, :] >= start[:, None])
        y = Yi[:, lo_:]
        s_ = si[:, mon[lo_:] - 1]
        for hl in (9, 12, 18):
            w = 0.5 ** ((T - c) / hl)
            num = (np.where(m, y, 0) * w).sum(1)
            den = (np.where(m, s_, 0) * w).sum(1)
            for mn in (12, 24):
                lvl = np.where(m.sum(1) >= mn, num / np.maximum(den, 1e-9), np.nan)
                okk = np.isfinite(lvl) & (sF > 0) & ~helios & (np.nan_to_num(lvl) > 0)
                zz = np.where(okk, _safe_log_ratio(np.nan_to_num(lvl) * sSI, sF, -1.2, 1.2), 0.0)
                out[f"ew{hl}w{win}m{mn}"] = np.repeat(zz[:, None], H, axis=1)
    return out


def ew_level(p: Panel, T: int, hl: float = 18, window: int = 60, min_months: int = 12, post_switch: bool = True):
    """Exponentially weighted de-seasonalised level (half-life hl) over the last `window` known months <= T after
    the latest known switch; NaN with fewer than `min_months` months. Returns (level [S], n [S])."""
    Yi, ok, known = _hist(p, T)
    si = seasonal_index(p, T)
    start = p.first.copy()
    if post_switch:
        sw = p.switch_at(T)
        start = np.maximum(start, np.where(sw >= 0, sw, 0))
    mon = p.month_num[:T + 1]
    lo = max(0, T - window + 1)
    c = np.arange(lo, T + 1)
    m = known[:, lo:] & (c[None, :] >= start[:, None])
    w = 0.5 ** ((T - c) / hl)
    num = (np.where(m, Yi[:, lo:], 0) * w).sum(1)
    den = (np.where(m, si[:, mon[lo:] - 1], 0) * w).sum(1)
    n = m.sum(1)
    return np.where(n >= min_months, num / np.maximum(den, 1e-9), np.nan), n


def pooled_anchor(p: Panel, T: int, F: np.ndarray, mask: np.ndarray, kinds=("sku", "custreg", "famreg"),
                  hl: float = 18, window: int = 60, min_months: int = 12) -> dict:
    """Group-pooled EW anchor: log( sum_g level x SI over masked cells / sum_g F over masked cells ) for the
    series' group (eligible series only: level known, not Helios)."""
    S, H = F.shape
    lvl, n = ew_level(p, T, hl, window, min_months)
    tm = target_months(p, T, H)
    SI = seasonal_index(p, T)[:, tm - 1]
    helios = p.helios_step.any(1)
    sF = np.where(mask, F, 0.0).sum(1)
    sA = np.nan_to_num(lvl) * np.where(mask, SI, 0.0).sum(1)
    elig = np.isfinite(lvl) & (sF > 0) & ~helios & (np.nan_to_num(lvl) > 0)
    cust = p.att.Customer_Name.values
    labs = {"sku": p.keys.SKU_ID.values, "custreg": cust + "|" + p.region, "famreg": p.family + "|" + p.region,
            "fampt": p.family + "|" + p.att.Powertrain_Application.values}
    out = {}
    for kind in kinds:
        lab = pd.factorize(pd.Series(labs[kind]).astype(str))[0]
        G = lab.max() + 1
        ga = np.bincount(lab, weights=np.where(elig, sA, 0.0), minlength=G)
        gf = np.bincount(lab, weights=np.where(elig, sF, 0.0), minlength=G)
        z = np.where(elig & (gf[lab] > 0), _safe_log_ratio(ga[lab], gf[lab], -1.2, 1.2), 0.0)
        out[f"pa_{kind}"] = np.repeat(z[:, None], H, axis=1)
    return out
