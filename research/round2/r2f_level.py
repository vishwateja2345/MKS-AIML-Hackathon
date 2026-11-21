"""Series-level model (prefix r2f): one row per (series, origin), target = log of the next-K-month mean demand over the
series scale (12-month mean at the origin). Monthly targets are noisy (CV ~0.3), a K-month mean much less, so a
model fitted on level targets can use the long-window / group signals that the monthly GBM gives little weight.

Leakage rule: the model used at origin T is trained on origins T' with T' + K <= T (every target month <= T), and its
features at T' come from R2FFeatureBuilder.origin_state(T') (data <= T' only).

    fit_level(p, T)      -> fitted model for origin T
    predict_level(p, T)  -> [S] predicted log(level / scale) at T (NaN where the series is not alive)
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from celeris.models import launch as LA
from celeris.panel import CATS, Panel

from .r2f_features import R2FFeatureBuilder

FIRST = 14
LEVEL_FEATS = ["scale_log", "ma3", "ma6", "ma24", "ma36", "x_L36d", "x_med6w12", "x_tmean12", "x_lvl12_sa",
               "x_lvl24_sa", "x_lvl36_sa", "x_lvl36_fr", "x_lvl36_sku", "x_ewm10", "x_ewm25", "x_ma3_ds", "x_ma6_ds",
               "lvl_post", "yoy", "trend6", "own_yoy6", "own_yoy3", "sku_yoy12", "sku_yoy6", "sku_yoy3",
               "famreg_yoy12", "famreg_yoy6", "ptreg_yoy12", "ptreg_yoy6", "pt_yoy6", "cust_yoy6", "x_gmr_fr",
               "x_gmr_sku", "x_gmr_fp", "x_slope36", "x_slope_fr", "x_sh_sku", "x_sh_fr", "x_ac6", "x_vr6", "x_cv_ds",
               "zero12", "zero24", "std12", "order_share", "gap", "age", "sku_age", "rel_size", "to_eol_mid",
               "since_launch", "ramp_ratio", "months_since_switch", "helios_new", "fmac_m", "evmac_m", "icemac_m",
               "month_T"]

_FB: dict = {}


def _fb(p: Panel) -> R2FFeatureBuilder:
    if id(p) not in _FB:
        _FB.clear()
        _FB[id(p)] = R2FFeatureBuilder(p, groups=("lvl", "lvls", "lvlg", "ewm", "ds", "gmr", "fmac", "ramp", "pers",
                                                  "slope", "share"))
    return _FB[id(p)]


def level_frame(p: Panel, T: int, K: int = 12) -> pd.DataFrame:
    """Features of every series alive at T (data <= T) + the K-month target where it is known in the panel
    (the caller decides which targets may be used)."""
    fb = _fb(p)
    st = fb.origin_state(T)
    ser = np.flatnonzero(p.alive_at(T, min_history=4))
    sc = st["scale"][ser]
    Yf = st["Yf"][ser]
    d = {"s": ser, "T": np.full(len(ser), T)}
    d["scale_log"] = np.log1p(sc)
    d["ma3"] = Yf[:, T - 2:T + 1].mean(1) / sc
    d["ma6"] = Yf[:, T - 5:T + 1].mean(1) / sc
    d["ma24"] = st["mean24"][ser] / sc
    for c in ["ma36", "x_L36d", "x_med6w12", "x_tmean12", "x_lvl12_sa", "x_lvl24_sa", "x_lvl36_sa", "x_lvl36_fr",
              "x_lvl36_sku", "x_ewm10", "x_ewm25", "x_ma3_ds", "x_ma6_ds", "yoy", "trend6", "own_yoy6", "own_yoy3",
              "sku_yoy12", "sku_yoy6", "sku_yoy3", "famreg_yoy12", "famreg_yoy6", "ptreg_yoy12", "ptreg_yoy6",
              "pt_yoy6", "cust_yoy6", "x_gmr_fr", "x_gmr_sku", "x_gmr_fp", "x_slope36", "x_slope_fr", "x_sh_sku",
              "x_sh_fr", "x_ac6", "x_vr6", "x_cv_ds", "zero12", "zero24", "order_share", "gap", "age", "sku_age",
              "rel_size"]:
        d[c] = np.asarray(st[c], dtype=float)[ser]
    d["lvl_post"] = st["lvl_post"][ser] / sc
    d["std12"] = st["std12"][ser] / sc
    mid = T + (K + 1) // 2
    d["to_eol_mid"] = np.clip(p.eol_idx[ser] - mid, -24, 120)
    d["since_launch"] = np.clip(T - p.launch_idx[ser], -24, 240)
    R = st["ramp_R"]
    age = T - p.first[ser]
    fut = np.mean([R[np.clip(age + h, 0, len(R) - 1)] for h in range(1, K + 1)], axis=0)
    d["ramp_ratio"] = np.log(fut / st["ramp_bar"][ser])
    sw = p.switch_at(T)[ser]
    d["months_since_switch"] = np.where(sw >= 0, np.clip(T - sw, -1, 99), 99)
    d["helios_new"] = p.helios_step[ser][:, min(T + 1, p.M - 1):min(T + K + 1, p.M)].mean(1) - p.helios_step[ser, T]
    d["fmac_m"] = st["fmac"][ser, :K].mean(1)
    d["evmac_m"] = st["evmac"][ser, :K].mean(1)
    d["icemac_m"] = st["icemac"][ser, :K].mean(1)
    d["month_T"] = np.full(len(ser), p.month_num[T])
    for c in CATS:
        d[c] = p.att[c + "_code"].values[ser]
    d["Customer_Name"] = p.customer_code_at(T, ser)
    f = pd.DataFrame(d)
    # target: mean of the training target over the next K months (known, active months), relative to the scale
    hi = min(T + K, p.M - 1)
    cols = np.arange(T + 1, hi + 1)
    Y = p.Y[np.ix_(ser, cols)].astype(float)
    W = p.W[np.ix_(ser, cols)]
    ok = np.isfinite(Y) & p.active[np.ix_(ser, cols)] & (W > 0)
    n = ok.sum(1)
    m = np.where(n > 0, np.where(ok, Y, 0).sum(1) / np.maximum(n, 1), np.nan)
    f["n_tgt"] = n
    f["tmax"] = T + K
    f["y"] = np.log((m + 0.5) / (sc + 0.5))
    f["w"] = sc
    return f


_LF: dict = {}


def frames(p: Panel, Ts, K: int = 12) -> pd.DataFrame:
    out = []
    for T in Ts:
        key = (id(p), T, K)
        if key not in _LF:
            _LF[key] = level_frame(p, T, K)
        out.append(_LF[key])
    return pd.concat(out, ignore_index=True)


PARAMS = dict(objective="l2", learning_rate=0.03, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=2, seed=5)


def fit_level(p: Panel, T: int, K: int = 12, params=None, rounds: int = 400, step: int = 1):
    """Level model for origin T: training origins T' = FIRST .. T - K (every target month <= T)."""
    Ts = list(range(FIRST, T - K + 1, step))
    if len(Ts) < 6:
        return None
    D = frames(p, Ts, K)
    D = D[(D.n_tgt >= max(K // 2, 1)) & (D.tmax <= T)]
    feats = LEVEL_FEATS + CATS
    ds = lgb.Dataset(D[feats].astype(np.float32), D.y.values, weight=D.w.values,
                     categorical_feature=[c for c in CATS], free_raw_data=True)
    return lgb.train(dict(params or PARAMS), ds, num_boost_round=rounds), feats


def predict_level(p: Panel, T: int, model=None, K: int = 12, **kw) -> np.ndarray:
    out = np.full(p.S, np.nan)
    if model is None:
        model = fit_level(p, T, K, **kw)
    if model is None:
        return out
    m, feats = model
    f = frames(p, [T], K)
    out[f.s.values] = m.predict(f[feats].astype(np.float32))
    return out
