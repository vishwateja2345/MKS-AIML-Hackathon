"""Alternative level anchors (prefix r2f): the production anchor pulls each series' 19-month total 20% (in logs)
toward its seasonally adjusted 36-month level. Here the target level and the weight can vary:

  level estimators L(s) (monthly, de-seasonalised, all from data <= T via R2FFeatureBuilder.origin_state):
      sa36   production anchor level (36 months after the latest known switch)
      L36d   36-month level with the older years deflated by family x powertrain growth
      fr36   36-month mean x region-family (12m / 36m) ratio
      sku36  36-month mean x SKU-across-regions (12m / 36m) ratio
      mix    geometric mean of sa36, fr36 and sku36 (where available)
  weight w(s) = w0 (+ w1 x 1[persistence class])                 chosen nested (LOFO / forward)

The anchored total is L(s) x sum_t si(s, t); skip rules as in production (fewer than 24 months, Helios step).
"""
from __future__ import annotations

import numpy as np

from celeris.models import postprocess as PP
from celeris.models.baselines import seasonal_index
from celeris.panel import Panel

from .r2f_features import R2FFeatureBuilder

_FB: dict = {}
_LV: dict = {}


def _fb(p: Panel) -> R2FFeatureBuilder:
    if id(p) not in _FB:
        _FB.clear()
        _FB[id(p)] = R2FFeatureBuilder(p, groups=("lvl", "lvls", "lvlg", "pers"))
    return _FB[id(p)]


def levels(p: Panel, T: int, H: int = 19) -> dict:
    """{name: A [S, H] anchor path} + skip mask + persistence features."""
    key = (id(p), T)
    if key in _LV:
        return _LV[key]
    st = _fb(p).origin_state(T)
    sc = st["scale"]
    si = seasonal_index(p, T)                     # same index as the production anchor
    months = np.array([p.month_num[min(T + h, p.M - 1)] for h in range(1, H + 1)])
    sif = si[:, months - 1]
    # convert features (ratios to the scale, region-family index of the builder) into monthly de-seasonalised levels
    mon12 = p.month_num[max(0, T - 11):T + 1]
    si12 = si[:, mon12 - 1].mean(1)               # mean index over the last 12 months (undo seasonal mix of means)
    out = {}
    from .r2f_post import _anchor_level
    A0, skip = _anchor_level(p, T, H)
    out["sa36"] = A0
    lvl_L36d = np.asarray(st["x_L36d"]) * sc / np.maximum(si12, 0.2)
    lvl_fr = np.asarray(st["x_lvl36_fr"]) * sc / np.maximum(si12, 0.2)
    lvl_sku = np.asarray(st["x_lvl36_sku"]) * sc / np.maximum(si12, 0.2)
    out["L36d"] = lvl_L36d[:, None] * sif
    out["fr36"] = lvl_fr[:, None] * sif
    out["sku36"] = lvl_sku[:, None] * sif
    sa = A0[:, 0] / np.maximum(sif[:, 0], 1e-9)
    stack = np.vstack([np.log(np.maximum(sa, 1e-6)), np.log(np.maximum(lvl_fr, 1e-6)),
                       np.log(np.maximum(lvl_sku, 1e-6))])
    okm = np.isfinite(stack)
    mix = np.where(okm.any(0), np.exp(np.nansum(np.where(okm, stack, 0), 0) / np.maximum(okm.sum(0), 1)), np.nan)
    out["mix"] = mix[:, None] * sif
    res = dict(A=out, skip=skip, ac6=np.asarray(st["x_ac6"]), vr6=np.asarray(st["x_vr6"]))
    _LV[key] = res
    return res


def anchor(p: Panel, T: int, F: np.ndarray, level: str = "sa36", w: float = PP.ANCHOR_W, w_by=None) -> np.ndarray:
    """F x clip(sum A / sum F, 0.3, 3) ** w(s); w_by = (mask [S], w_alt) uses w_alt on the masked series."""
    d = levels(p, T, F.shape[1])
    A = d["A"][level]
    tot = F.sum(1)
    ok = (tot > 0) & np.isfinite(A.sum(1))
    ratio = np.where(ok, np.clip(A.sum(1) / np.maximum(tot, 1e-9), 0.3, 3.0), 1.0)
    ww = np.full(p.S, float(w))
    if w_by is not None:
        ww = np.where(w_by[0], w_by[1], ww)
    fac = np.where(d["skip"], 1.0, ratio ** ww)
    return F * fac[:, None]
