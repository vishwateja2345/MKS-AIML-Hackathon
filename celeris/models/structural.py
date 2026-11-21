"""Structural "level x seasonality x cycle" forecaster.

This model encodes the demand structure found in profiling directly, instead of learning it:

    demand(s, t) = level(s) x seasonal(region, family, month) x macro(family, t) x cycle_share(s, t)

  level        robust average demand per month of the series over the last 12-24 months
               (monthly level, so every-2nd/3rd-month ordering does not bias it), after the latest
               customer switch, adjusted for the series' own trend and damped.
  seasonal     region x family month index from the last 4 years, holiday zeros included
               (shrunk toward the region index for small groups).
  cycle_share  for series that order every k months, an order carries ~k months of demand and lands on
               the recent phase; months off the cycle get 0. Holiday months where this series shipped
               nothing in most past years get 0 and the volume moves to the next month.
  macro        multiplier exp(beta_f x (x(t-L) - x(T-L))) with family-specific indicator and lead,
               estimated on data <= T only (default off; see blend).

It is fast (vectorised, < 2 s per origin) and complements the global GBM in a blend.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..panel import Panel


def _filled(p: Panel, T: int) -> tuple[np.ndarray, np.ndarray]:
    Y = p.history(T, "Y")[:, :T + 1].astype(float)
    known = ~np.isnan(Y) & p.active[:, :T + 1]
    Yf = pd.DataFrame(Y.T).interpolate(limit_area="inside").T.values
    return np.where(np.isnan(Yf), 0.0, Yf), known


def predict(p: Panel, T: int, H: int, years: int = 4, damp: float = 0.6) -> np.ndarray:
    Yf, known = _filled(p, T)
    S = p.S
    mon = p.month_num
    # ---------------- level: mean per active month over the last 12 months (24 when sparse),
    # restricted to months after the last customer switch when the switch is recent
    sw = p.switch_at(T)
    start = np.maximum(p.first, np.where(sw >= 0, sw, 0))
    lv = np.zeros(S)
    for win in (12, 24):
        lo = T - win + 1
        cols = np.arange(max(lo, 0), T + 1)
        m = known[:, cols] & (cols[None, :] >= start[:, None])
        n = m.sum(1)
        val = np.where(n > 0, (Yf[:, cols] * m).sum(1) / np.maximum(n, 1), np.nan)
        need = (lv == 0) & (n >= (6 if win == 12 else 4))
        lv[need] = val[need]
    # ---------------- seasonal index per region x family (from data <= T)
    lo = max(0, T - 12 * years + 1)
    cols = np.arange(lo, T + 1)
    grp = pd.Series(p.region).astype(str) + "|" + pd.Series(p.family).astype(str)
    reg = pd.Series(p.region).astype(str)
    si = np.ones((S, 12))
    deseas_level = np.ones(S)

    def index_for(rows):
        blk = Yf[np.ix_(rows, cols)] * known[np.ix_(rows, cols)]
        tot = blk.sum(0)
        cnt = known[np.ix_(rows, cols)].sum(0)
        avg = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
        mm = mon[cols]
        idx = np.array([np.nanmean(avg[mm == k]) for k in range(1, 13)])
        return idx / np.nanmean(idx)

    reg_idx = {r: index_for(np.flatnonzero(reg.values == r)) for r in reg.unique()}
    for g, rows in grp.groupby(grp).groups.items():
        rows = np.asarray(rows)
        gi = index_for(rows)
        r = reg.values[rows[0]]
        w = min(1.0, len(rows) / 60)
        si[rows] = w * gi + (1 - w) * reg_idx[r]
    # level was measured over the last 12 months, i.e. the average of seasonal months: undo that
    last12 = np.arange(max(0, T - 11), T + 1)
    deseas_level = si[:, mon[last12] - 1].mean(1)
    base = lv / np.maximum(deseas_level, 0.2)
    # ---------------- trend: damped ratio of last 12 to previous 12 months (capped)
    a = Yf[:, max(0, T - 11):T + 1].sum(1)
    b = Yf[:, max(0, T - 23):max(1, T - 11)].sum(1)
    tr = np.where((b > 0) & (p.active[:, max(0, T - 23)]), np.clip((a + 1) / (b + 1), 0.7, 1.4), 1.0)
    monthly_tr = tr ** (1 / 12)
    # ---------------- order pattern: which calendar months carry an order.
    # Cycles of 1, 2, 3, 4 or 6 months repeat exactly every 12 months, so the on/off pattern of the same
    # calendar month in the last two years (observed months only, never interpolated) gives the phase.
    Yo = np.where(known, Yf, np.nan)
    on_prob = np.full((S, 12), np.nan)
    for kk in range(1, 13):
        c = [t for t in range(max(0, T - 23), T + 1) if mon[t] == kk]
        vals = Yo[:, c]
        on_prob[:, kk - 1] = np.where(np.isfinite(vals).any(1), np.nanmean(vals > 0, axis=1), np.nan)
        # nanmean of a boolean comparison treats NaN as False: recompute with the known mask
        kn = known[:, c]
        on_prob[:, kk - 1] = np.where(kn.any(1), ((vals > 0) & kn).sum(1) / np.maximum(kn.sum(1), 1), np.nan)
    share = np.nanmean(on_prob, axis=1)
    share = np.where(np.isnan(share), 1.0, share)
    on_prob = np.where(np.isnan(on_prob), share[:, None], on_prob)
    out = np.zeros((S, H))
    for h in range(1, H + 1):
        t = T + h
        mm = mon[t] if t < p.M else ((mon[T] + h - 1) % 12) + 1
        lvl_t = base * si[:, mm - 1] * (monthly_tr ** (damp * min(h, 12)))
        # an order carries the demand of the months since the previous order: scale by 1 / share of order months
        on = on_prob[:, mm - 1] >= 0.5
        out[:, h - 1] = np.where(on, lvl_t / np.maximum(share, 0.2), 0.0)
    out[p.first > T] = 0.0
    return np.maximum(out, 0)
