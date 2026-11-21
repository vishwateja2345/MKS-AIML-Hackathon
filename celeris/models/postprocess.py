"""Post-model level corrections applied to the ensemble forecast, all from data <= T.

1. Family macro re-levelling (macro_adjust.multipliers, shrink 0.5): each family follows its leading indicator
   path (PMI, new-vehicle orders, auto production), known for the whole forecast window.
2. EV adoption (macro_adjust.ev_multipliers, shrink 0.25): EV-only SKUs follow the EV adoption index.
3. Long-window level anchor (weight 0.2). The global model reacts strongly to the last 12 months; regressing the
   log-ratio actual / forecast of the 19-month series total on log(36-month level / 12-month level) is positive in
   every fold. The anchor moves each series' horizon total part of the way (in logs) toward its seasonally
   adjusted 36-month mean:

       anchor(s, t) = mean_{active k in [T-35, T], k after the latest known switch} y(s,k) / si(s, k) x si(s, t)
       F'(s, t)     = F(s, t) x clip(sum_t anchor(s, t) / sum_t F(s, t), 0.3, 3) ** w

   Series with fewer than 24 months in the window and the Helios India series (a known permanent capacity step,
   EV-052) are not anchored.
"""
from __future__ import annotations

import numpy as np

from ..panel import Panel
from . import macro_adjust as MA
from .baselines import seasonal_index

MACRO_SHRINK = 0.5
EV_SHRINK = 0.25
ANCHOR_W = 0.2
ANCHOR_WINDOW = 36
ANCHOR_MIN_MONTHS = 24


def anchor_factor(p: Panel, T: int, F: np.ndarray, w: float = ANCHOR_W, window: int = ANCHOR_WINDOW,
                  min_months: int = ANCHOR_MIN_MONTHS) -> np.ndarray:
    """[S] multiplicative factor per series."""
    H = F.shape[1]
    Y = p.history(T, "Y")[:, :T + 1].astype(float)
    known = ~np.isnan(Y) & p.active[:, :T + 1]
    si = seasonal_index(p, T)
    sw = p.switch_at(T)
    start = np.maximum(np.maximum(p.first, np.where(sw >= 0, sw, 0)), T - window + 1)
    cols = np.arange(T + 1)
    m = known & (cols[None, :] >= start[:, None])
    n = m.sum(1)
    mon = p.month_num[:T + 1]
    lvl = np.where(n > 0, (np.nan_to_num(Y) * m).sum(1) / np.maximum((si[:, mon - 1] * m).sum(1), 1e-6), np.nan)
    months = [p.month_num[min(T + h, p.M - 1)] for h in range(1, H + 1)]
    A = lvl[:, None] * si[:, np.array(months) - 1]
    tot_f = F.sum(1)
    ratio = np.where((tot_f > 0) & np.isfinite(A.sum(1)), np.clip(A.sum(1) / np.maximum(tot_f, 1e-9), 0.3, 3.0), 1.0)
    fac = ratio ** w
    skip = (n < min_months) | p.helios_step.any(1)
    return np.where(skip, 1.0, fac)


def apply(p: Panel, T: int, F: np.ndarray, macro: float = MACRO_SHRINK, ev: float = EV_SHRINK,
          anchor_w: float = ANCHOR_W) -> np.ndarray:
    H = F.shape[1]
    G = F * MA.multipliers(p, T, H, shrink=macro) * MA.ev_multipliers(p, T, H, ev)
    if anchor_w:
        G = G * anchor_factor(p, T, G, anchor_w)[:, None]
    return G
