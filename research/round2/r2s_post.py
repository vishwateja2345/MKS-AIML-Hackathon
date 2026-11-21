"""r2s post-correction of the 3-learner ensemble mean (round 2, prefix r2s).

    F'(s, h) = F(s, h) x clip( exp( b_lm x lm + b_evr x evr + b_icer x icer + b_anc x anc [+ b_l24 x l24 + b_gg x gg] ),
                              0.5, 2 )

Signals, all known at the origin T (leakage rule of celeris/panel.py: actuals <= T, switches via switch_at(T), macro
and calendar for every month):
  lm    log family macro multiplier at full strength (celeris.models.macro_adjust.multipliers, shrink 1): the family's
        leading-indicator path over the horizon vs its trailing 12-month mean (fitted on data <= T)
  evr   EV-only SKUs: (EV adoption index at T+h - trailing 12-month mean) / 10
  icer  ICE SKUs: the same EV-index deviation (ICE demand moves against EV adoption)
  anc   log(EW level-implied horizon total / forecast total), per series: exponentially weighted (half-life 18
        months, last 60 months, >= 12 known months, after the latest known customer switch) de-seasonalised level x
        the region-family seasonal index of the target months; 0 for the Helios India step series
  l24   log(24-month flat level-implied total / forecast total) (>= 18 known months)
  gg    family x powertrain group: log(group forecast / group trailing-12-month seasonal level), mature series

Coefficients b are fitted by minimising SKU-region-month WAPE (L1) with a small ridge (1e-3) on the ensemble's
forecasts at EARLIER origins (2021-03 .. ), using only target months <= T (actuals known at T). For the backtest
every fold uses only folds/origins before it (strictly nested); for the final forecast at 2026-10 the fit uses all
origins up to 2026-06 with targets <= 2026-10.

This replaces the production macro (shrink 0.5) x EV (shrink 0.25) x anchor (36-month flat, weight 0.2) chain of
celeris/models/postprocess.py with the same physical terms, separate EV / ICE adoption terms and nested-fitted
strengths.
"""
from __future__ import annotations

import numpy as np

from celeris.panel import Panel
from celeris.models import macro_adjust as MA

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2s_signals as SG  # noqa: E402

FEATURES = ("lm", "evr", "icer", "anc")
FEATURES_EXT = ("lm", "evr", "icer", "anc", "l24", "gg")
RIDGE = 1e-3
CLIP = (0.5, 2.0)
EW_HALF_LIFE = 18
EW_WINDOW = 60
EW_MIN_MONTHS = 12


def signals(p: Panel, T: int, F: np.ndarray, mask: np.ndarray | None = None, which=FEATURES_EXT) -> dict:
    """{name: [S, H]} correction signals at origin T for base forecast F. Only cells in `mask` enter the
    series / group totals (in the backtest: the scored cells; in the final forecast: every cell)."""
    S, H = F.shape
    mask = np.ones((S, H), dtype=bool) if mask is None else mask.astype(bool)
    Fm = np.where(mask, F, 0.0)
    app = p.att.Powertrain_Application.values
    hs = np.arange(1, H + 1)
    ts = np.minimum(T + hs, p.M - 1)
    tm = SG.target_months(p, T, H)
    SI = SG.seasonal_index(p, T)[:, tm - 1]
    helios = p.helios_step.any(1)
    sF = Fm.sum(1)
    sSI = np.where(mask, SI, 0.0).sum(1)
    out = {}
    if "lm" in which:
        out["lm"] = np.log(MA.multipliers(p, T, H, shrink=1.0))
    if "evr" in which or "icer" in which:
        evi = p.macro["EV_Adoption_Index"].values
        dev = (evi[ts] - evi[max(0, T - 11):T + 1].mean()) / 10.0
        out["evr"] = np.where((app == "EV")[:, None], dev[None, :], 0.0)
        out["icer"] = np.where((app == "ICE")[:, None], dev[None, :], 0.0)
    if "anc" in which:
        lvl, n = SG.ew_level(p, T, EW_HALF_LIFE, EW_WINDOW, EW_MIN_MONTHS)
        ok = np.isfinite(lvl) & (np.nan_to_num(lvl) > 0) & (sF > 0) & ~helios
        z = np.where(ok, SG._safe_log_ratio(np.nan_to_num(lvl) * sSI, sF, -1.2, 1.2), 0.0)
        out["anc"] = np.repeat(z[:, None], H, axis=1)
    if "l24" in which:
        lvl, n = SG.trailing_level(p, T, 24)
        sA = np.nan_to_num(lvl) * sSI
        ok = (n >= 18) & (sF > 0) & (sA > 0) & ~helios
        out["l24"] = np.repeat(np.where(ok, SG._safe_log_ratio(sA, sF), 0.0)[:, None], H, axis=1)
    if "gg" in which:
        Yi, okh, known = SG._hist(p, T)
        L12, n12 = SG.trailing_level(p, T, 12)
        L12 = np.nan_to_num(L12)
        Lexp = L12[:, None] * SI
        age = T - p.first
        mature = (age >= 24) & okh[:, max(0, T - 11):T + 1].all(1) & (L12 > 0) & (n12 >= 12)
        lab = SG.group_labels(p, "fampt")
        gg = np.zeros((S, H))
        for g in np.unique(lab):
            rows = lab == g
            m = rows & mature
            if m.sum() >= 5:
                gg[rows] = SG._safe_log_ratio(Fm[m].sum(0), np.where(mask[m], Lexp[m], 0.0).sum(0), -1, 1)[None, :]
        out["gg"] = gg
    return {k: out[k] for k in which}


def apply(F: np.ndarray, Z: dict, beta: dict, clip=CLIP) -> np.ndarray:
    lk = np.zeros_like(F, dtype=float)
    for k, b in beta.items():
        lk += b * Z[k]
    return F * np.clip(np.exp(lk), clip[0], clip[1])
