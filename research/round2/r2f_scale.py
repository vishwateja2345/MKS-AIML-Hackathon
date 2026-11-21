"""Target-scale variant of the r2f feature builder (prefix r2f).

The global model learns y(T+h) / scale, scale = 12-month mean. Series-specific yearly growth is strongly
mean-reverting (corr of consecutive yearly growth of the series relative to its family x powertrain group about
-0.4; 4-year variance ratio 0.41), so the 12-month mean is a noisy prior for the next 19 months, and the model
(regularised trees, Tweedie on the ratio) stays close to it. This builder replaces the scale by a geometric blend
of the 12-month mean and a long-window level for mature series:

    scale' = scale x exp(a x clip(log(L / scale), -0.7, 0.7))         (scale' = scale where L is not available)

  L = "sa36"  seasonally adjusted 36-month level after the latest known switch (the level anchor's level)
  L = "fr36"  36-month mean x (region x family 12-month mean / 36-month mean): the series' long-run share of its
              group times the group's current level (fixed composition)
  L = "sku36" same with the SKU across regions as the group

Every scale-relative feature (base lags and means, s1..s3, r2f level groups, ma36) is computed against scale';
x_m12_rel = mean12 / scale' tells the model how far the prior moved. Data <= T only (all inputs are origin_state
quantities of the parent builders, which are leak-free; see tests in scratch/r2f_leak*.py).
"""
from __future__ import annotations

import numpy as np

from celeris.panel import Panel

from .r2f_features import ALL_GROUPS, R2FFeatureBuilder

LEVEL_COLS = ["x_L36d", "x_med6w12", "x_tmean12", "x_lvl12_sa", "x_lvl24_sa", "x_lvl36_sa", "x_lvl36_fr",
              "x_lvl36_sku", "x_ewm10", "x_ewm25", "x_ma3_ds", "x_ma6_ds"]


class R2FScaleBuilder(R2FFeatureBuilder):
    def __init__(self, p: Panel, groups=ALL_GROUPS, level: str = "fr36", a: float = 0.5, clip: float = 0.7,
                 extra=None):
        super().__init__(p, groups=groups, extra=extra)
        self.level, self.a, self.clip = level, a, clip

    def origin_state(self, T: int) -> dict:
        st = super().origin_state(T)
        if "_scale2" in st:
            return st
        p = self.p
        sc0 = st["scale"].copy()
        col = {"sa36": "x_lvl36_sa", "fr36": "x_lvl36_fr", "sku36": "x_lvl36_sku"}[self.level]
        rel = np.asarray(st[col], dtype=float)                       # L / sc0
        ok = np.isfinite(rel) & (rel > 0) & ~p.helios_step.any(1)
        lr = np.where(ok, np.clip(np.log(np.where(ok, rel, 1.0)), -self.clip, self.clip), 0.0)
        sc1 = sc0 * np.exp(self.a * lr)
        k = sc0 / sc1                                                # converts "/ sc0" features to "/ sc1"
        for c in LEVEL_COLS:
            if c in st:
                st[c] = np.asarray(st[c], dtype=float) * k
        st["ma36"] = st["ma36"] * k
        st["x_m12_rel"] = st["mean12"] / sc1
        st["scale_old"] = sc0
        st["scale"] = sc1
        st["_scale2"] = True
        return st

    def build(self, T: int, series: np.ndarray, hs=range(1, 20)):
        X, s, t, sc = super().build(T, series, hs)
        st = self.origin_state(T)
        reps = len(X) // max(len(series), 1)
        X["x_m12_rel"] = np.tile(st["x_m12_rel"][series], reps)
        return X, s, t, sc
