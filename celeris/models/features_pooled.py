"""Pooled-growth features: the base feature set plus growth signals pooled across related series.

Per-series growth (yoy, trend6) is noisy (CV ~0.3 per month). The same SKU in other regions moves with it, so
pooled growth ratios add signal (finding of the research workflow, model ei_twf2):

  sku_yoy12 / sku_yoy6 / sku_yoy3     SKU across regions: last 12/6/3 months vs the same months a year before
  famreg_yoy12 / famreg_yoy6          family x region
  ptreg_yoy12 / ptreg_yoy6            powertrain x region
  pt_yoy6                             powertrain (all regions)
  cust_yoy6                           customer x region (customer known at the origin)
  own_yoy6 / own_yoy3                 the series itself (same months a year before, no seasonal confound)
  ma36                                36-month mean / scale
  rel_size                            series 12-month mean / mean over the SKU's series
  sku_age                             months since the SKU's first active month in any region

Only series whose history covers both windows enter a pooled ratio (no launch composition effects). Everything
is computed from the filled training target up to the origin T (leakage rule of celeris/panel.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..panel import Panel
from .features import FeatureBuilder

EXTRA = ["sku_yoy12", "sku_yoy6", "sku_yoy3", "famreg_yoy12", "famreg_yoy6", "ptreg_yoy12", "ptreg_yoy6", "pt_yoy6",
         "cust_yoy6", "own_yoy6", "own_yoy3", "ma36", "rel_size", "sku_age"]


def _codes(values) -> np.ndarray:
    return pd.factorize(pd.Series(values).astype(str))[0]


class PooledFeatureBuilder(FeatureBuilder):
    def __init__(self, p: Panel, extra=None):
        super().__init__(p)
        self.extra = list(extra) if extra is not None else list(EXTRA)
        att = p.att
        col = {c: att[c].fillna("NA").astype(str) for c in ["SKU_ID", "Region", "Product_Family", "Powertrain_Application"]}
        self.groups = {
            "sku": _codes(col["SKU_ID"]),
            "famreg": _codes(col["Product_Family"] + "|" + col["Region"]),
            "ptreg": _codes(col["Powertrain_Application"] + "|" + col["Region"]),
            "pt": _codes(col["Powertrain_Application"]),
        }
        self.sku_first = pd.Series(p.first).groupby(self.groups["sku"]).transform("min").values

    def origin_state(self, T: int) -> dict:
        st = super().origin_state(T)
        if "own_yoy6" in st:
            return st
        p = self.p
        Yf = st["Yf"]

        def ysum(lo, hi):
            lo = max(lo, 0)
            if hi < lo:
                return np.zeros(p.S)
            return Yf[:, lo:hi + 1].sum(1)

        win = {12: (ysum(T - 11, T), ysum(T - 23, T - 12)), 6: (ysum(T - 5, T), ysum(T - 17, T - 12)),
               3: (ysum(T - 2, T), ysum(T - 14, T - 12))}
        elig = {k: (p.first <= T - 11 - k) & (p.eol_idx > T) for k in win}
        # customer x region groups use the customer known at the origin
        cust_t = p.customer_code_at(T, np.arange(p.S))
        groups = dict(self.groups)
        groups["cust"] = _codes(pd.Series(cust_t).astype(str) + "|" + pd.Series(p.region).astype(str))

        def pooled(gkey, k):
            g = groups[gkey]
            L, P = win[k]
            e = elig[k]
            n = g.max() + 1
            sl = np.bincount(g, weights=np.where(e, L, 0.0), minlength=n)
            sp = np.bincount(g, weights=np.where(e, P, 0.0), minlength=n)
            ne = np.bincount(g, weights=e.astype(float), minlength=n)
            r = np.where(ne > 0, (sl + 1.0) / (sp + 1.0), np.nan)
            return r[g]

        st["sku_yoy12"] = pooled("sku", 12)
        st["sku_yoy6"] = pooled("sku", 6)
        st["sku_yoy3"] = pooled("sku", 3)
        st["famreg_yoy12"] = pooled("famreg", 12)
        st["famreg_yoy6"] = pooled("famreg", 6)
        st["ptreg_yoy12"] = pooled("ptreg", 12)
        st["ptreg_yoy6"] = pooled("ptreg", 6)
        st["pt_yoy6"] = pooled("pt", 6)
        st["cust_yoy6"] = pooled("cust", 6)
        for k in (6, 3):
            L, P = win[k]
            st[f"own_yoy{k}"] = np.where(elig[k], (L + 1.0) / (P + 1.0), np.nan)
        st["ma36"] = st["w36"].mean(1) / st["scale"]
        g = self.groups["sku"]
        m12 = st["mean12"]
        sku_mean = np.bincount(g, weights=m12, minlength=g.max() + 1) / np.maximum(np.bincount(g, minlength=g.max() + 1), 1)
        st["rel_size"] = m12 / np.maximum(sku_mean[g], 0.5)
        st["sku_age"] = np.clip(T - self.sku_first, -1, 200).astype(float)
        return st

    def build(self, T: int, series: np.ndarray, hs=range(1, 20)):
        X, s, t, sc = super().build(T, series, hs)
        st = self.origin_state(T)
        reps = len(X) // max(len(series), 1)
        for name in self.extra:
            X[name] = np.tile(np.asarray(st[name], dtype=float)[series], reps)
        return X, s, t, sc
