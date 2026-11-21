"""Nested post-correction of the ensemble forecast (recipe v3).

    F'(s, h) = F(s, h) x clip( exp( sum_j b_j z_j(s, h) ), 0.5, 2 )

Six signals z_j, all known at the forecast origin T (leakage rule of celeris/panel.py: actuals <= T, customer
switches via Panel.switch_at(T), macro and calendar values for every month):

  lm    family macro path: log of the family's leading-indicator multiplier at full strength
        (macro_adjust.multipliers, indicator and lag per family fitted on data <= T)
  evr   EV-only SKUs: (EV adoption index at T+h - its mean over the 12 months to T) / 10
  icer  ICE-only SKUs: the same EV-index deviation (ICE demand moves against EV adoption)
  anc   level anchor: log(level-implied horizon total / forecast total) per series. The level is an exponentially
        weighted de-seasonalised mean (half-life 18 months, last 60 months, at least 12 known months, after the
        latest known customer switch) x the region-family seasonal index of the target months. 0 for series
        held by Helios India at the origin (capacity step, EV-052).
  l24   the same ratio with a flat 24-month level (at least 18 months)
  gg    family x powertrain group: log(group forecast / group trailing 12-month seasonal level), mature series

The coefficients b are fitted by minimising SKU-region-month WAPE (L1) plus 0.25 x family-month WAPE plus
0.25 x total-month WAPE, with a small ridge, on the ensemble's own forecasts at EARLIER origins. At origin T the
fit uses only calibration origins T' < T and target months t <= T, i.e. actuals already known at T. In the backtest
every fold is therefore corrected with coefficients fitted strictly before it; the final forecast at 2026-10 uses
every calibration origin. The aggregate terms cost about 0.0002 row WAPE and improve every planner level.

Series and group totals use only the cells in `mask`: in the backtest the scored cells, in the final forecast the
test cells up to EOL. Numerator and denominator of every ratio cover the same cells.

Found by the round-2 research workflow (research/round2/r2s_*.py); it replaces the fixed-strength macro x EV x
36-month anchor chain of postprocess.py (recipe v2).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..panel import Panel
from . import macro_adjust as MA
from .baselines import seasonal_index

FEATURES = ("lm", "evr", "icer", "anc", "l24", "gg")
RIDGE = 1e-3
CLIP = (0.5, 2.0)
LAM_FAM = 0.25
LAM_TOT = 0.25
EW_HALF_LIFE = 18
EW_WINDOW = 60
EW_MIN_MONTHS = 12

_CACHE: dict = {}


# ----------------------------------------------------------------------------------------------- history helpers
def _hist(p: Panel, T: int):
    """Interpolated training target up to T (inside gaps), 0 outside; (values, ok, known) masks."""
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


def _season(p: Panel, T: int) -> np.ndarray:
    key = ("si", id(p), T)
    if key not in _CACHE:
        _CACHE[key] = seasonal_index(p, T)                # region x family, last 3 years <= T
    return _CACHE[key]


def _target_months(p: Panel, T: int, H: int) -> np.ndarray:
    return np.array([((p.month_num[T] + h - 1) % 12) + 1 for h in range(1, H + 1)])


def _switch_start(p: Panel, T: int) -> np.ndarray:
    sw = p.switch_at(T)
    return np.maximum(p.first, np.where(sw >= 0, sw, 0))


def trailing_level(p: Panel, T: int, k: int):
    """De-seasonalised mean monthly level over the last k months (known months after the latest known switch).
    Returns (level [S], months used [S])."""
    Yi, ok, known = _hist(p, T)
    si = _season(p, T)
    start = np.maximum(_switch_start(p, T), T - k + 1)
    cols = np.arange(T + 1)
    m = known & (cols[None, :] >= start[:, None])
    n = m.sum(1)
    mon = p.month_num[:T + 1]
    num = np.where(m, Yi, 0.0).sum(1)
    den = (si[:, mon - 1] * m).sum(1)
    return np.where(n > 0, num / np.maximum(den, 1e-6), np.nan), n


def ew_level(p: Panel, T: int, hl: float = EW_HALF_LIFE, window: int = EW_WINDOW, min_months: int = EW_MIN_MONTHS):
    """Exponentially weighted de-seasonalised level (half-life hl) over the last `window` known months <= T after
    the latest known switch; NaN with fewer than `min_months` months. Returns (level [S], months used [S])."""
    Yi, ok, known = _hist(p, T)
    si = _season(p, T)
    start = _switch_start(p, T)
    mon = p.month_num[:T + 1]
    lo = max(0, T - window + 1)
    c = np.arange(lo, T + 1)
    m = known[:, lo:] & (c[None, :] >= start[:, None])
    w = 0.5 ** ((T - c) / hl)
    num = (np.where(m, Yi[:, lo:], 0) * w).sum(1)
    den = (np.where(m, si[:, mon[lo:] - 1], 0) * w).sum(1)
    n = m.sum(1)
    return np.where(n >= min_months, num / np.maximum(den, 1e-9), np.nan), n


def helios_at(p: Panel, T: int) -> np.ndarray:
    """Series held by Helios Auto Parts in India at origin T. Its second line adds a permanent capacity step from
    2025-09 (EV-052, events calendar), so their long-run level is not used as an anchor. The customer is the one known
    at T (Panel.customer_code_at), not the test-window customer: a series that joins Helios later is not flagged."""
    names = list(p.cat_codes["Customer_Name"])
    if "Helios Auto Parts" not in names:
        return np.zeros(p.S, dtype=bool)
    code = names.index("Helios Auto Parts")
    return (p.customer_code_at(T, np.arange(p.S)) == code) & (p.region == "India")


def _log_ratio(num, den, lo=-2.0, hi=2.0):
    r = np.where((num > 0) & (den > 0), np.log(np.maximum(num, 1e-9) / np.maximum(den, 1e-9)), 0.0)
    return np.clip(r, lo, hi)


# ----------------------------------------------------------------------------------------------- signals
def signals(p: Panel, T: int, F: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """{name: [S, H]} correction signals at origin T for the base forecast F."""
    S, H = F.shape
    mask = np.ones((S, H), dtype=bool) if mask is None else mask.astype(bool)
    Fm = np.where(mask, F, 0.0)
    app = p.att.Powertrain_Application.values
    ts = np.minimum(T + np.arange(1, H + 1), p.M - 1)
    SI = _season(p, T)[:, _target_months(p, T, H) - 1]
    helios = helios_at(p, T)
    sF = Fm.sum(1)
    sSI = np.where(mask, SI, 0.0).sum(1)
    out = {"lm": np.log(MA.multipliers(p, T, H, shrink=1.0))}
    evi = p.macro["EV_Adoption_Index"].values
    dev = (evi[ts] - evi[max(0, T - 11):T + 1].mean()) / 10.0
    out["evr"] = np.where((app == "EV")[:, None], dev[None, :], 0.0)
    out["icer"] = np.where((app == "ICE")[:, None], dev[None, :], 0.0)
    lvl, _ = ew_level(p, T)
    ok = np.isfinite(lvl) & (np.nan_to_num(lvl) > 0) & (sF > 0) & ~helios
    z = np.where(ok, _log_ratio(np.nan_to_num(lvl) * sSI, sF, -1.2, 1.2), 0.0)
    out["anc"] = np.repeat(z[:, None], H, axis=1)
    lvl, n = trailing_level(p, T, 24)
    sA = np.nan_to_num(lvl) * sSI
    ok = (n >= 18) & (sF > 0) & (sA > 0) & ~helios
    out["l24"] = np.repeat(np.where(ok, _log_ratio(sA, sF), 0.0)[:, None], H, axis=1)
    Yi, okh, known = _hist(p, T)
    L12, n12 = trailing_level(p, T, 12)
    L12 = np.nan_to_num(L12)
    Lexp = L12[:, None] * SI
    mature = (T - p.first >= 24) & okh[:, max(0, T - 11):T + 1].all(1) & (L12 > 0) & (n12 >= 12)
    lab = (pd.Series(p.family).astype(str) + "|" + pd.Series(app).astype(str)).values
    gg = np.zeros((S, H))
    for g in np.unique(lab):
        rows = lab == g
        m = rows & mature
        if m.sum() >= 5:
            gg[rows] = _log_ratio(Fm[m].sum(0), np.where(mask[m], Lexp[m], 0.0).sum(0), -1, 1)[None, :]
    out["gg"] = gg
    return {k: out[k] for k in FEATURES}


def apply(F: np.ndarray, Z: dict, beta: dict, clip=CLIP) -> np.ndarray:
    lk = np.zeros_like(F, dtype=float)
    for k, b in beta.items():
        lk += b * Z[k]
    return F * np.clip(np.exp(lk), clip[0], clip[1])


# ----------------------------------------------------------------------------------------------- fitting
def fit_l1(A, F, Z, group_sets=(), lams=(), ridge: float = RIDGE) -> np.ndarray:
    """beta minimising  sum|A - F k| / sum A  +  sum_j lam_j sum_g |A_g - (F k)_g| / sum A  +  ridge |beta|^2,
    k = exp(Z beta); group_sets[j] holds an integer group id per row (e.g. origin x month x family)."""
    A, F, Z = (np.asarray(x, float) for x in (A, F, Z))
    sA = A.sum()
    gs = [np.asarray(g) for g in group_sets]
    Ags = [np.bincount(g, weights=A, minlength=g.max() + 1) for g in gs]

    def obj(b):
        fk = F * np.exp(np.clip(Z @ b, -3, 3))
        e = A - fk
        val = np.abs(e).sum() / sA + ridge * (b ** 2).sum()
        w = np.sign(e)
        for g, Ag, lam in zip(gs, Ags, lams):
            eg = Ag - np.bincount(g, weights=fk, minlength=len(Ag))
            val += lam * np.abs(eg).sum() / sA
            w = w + lam * np.sign(eg)[g]
        return val, -(w * fk) @ Z / sA + 2 * ridge * b

    res = minimize(obj, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=1000))
    return res.x


def calibration_rows(p: Panel, T: int, rows: pd.DataFrame, base: np.ndarray) -> pd.DataFrame:
    """Scored rows (s, t, h, actual) of one origin T with the base forecast and the signals for them."""
    s, h = rows.s.values, rows.h.values - 1
    F = np.zeros((p.S, 19))
    F[s, h] = base
    mask = np.zeros_like(F, dtype=bool)
    mask[s, h] = True
    Z = signals(p, T, F, mask)
    d = pd.DataFrame({"T": T, "s": s, "t": rows.t.values, "h": h + 1, "actual": rows.actual.values, "base": base})
    for k in FEATURES:
        d[k] = Z[k][s, h]
    return d


def fit(p: Panel, cal: pd.DataFrame, T: int, lam_fam: float = LAM_FAM, lam_tot: float = LAM_TOT) -> dict:
    """Coefficients for origin T from calibration rows of origins T' < T with target months t <= T."""
    tr = cal[(cal["T"] < T) & (cal.t <= T)].reset_index(drop=True)
    if tr.empty:
        return {k: 0.0 for k in FEATURES}
    fam = pd.Series(p.family[tr.s.values])
    g_fam = pd.DataFrame({"T": tr["T"], "t": tr.t, "f": fam}).groupby(["T", "t", "f"]).ngroup().values
    g_tot = tr.groupby(["T", "t"]).ngroup().values
    b = fit_l1(tr.actual.values, tr.base.values, tr[list(FEATURES)].values, [g_fam, g_tot], [lam_fam, lam_tot])
    return dict(zip(FEATURES, (float(x) for x in b)))


def correct(p: Panel, T: int, F: np.ndarray, beta: dict, mask: np.ndarray | None = None) -> np.ndarray:
    return apply(F, signals(p, T, F, mask), beta)
