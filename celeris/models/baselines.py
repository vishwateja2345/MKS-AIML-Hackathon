"""Baseline and classical forecasters. Each function follows the backtest contract:
predict(panel, T, H) -> array [S, H].

  naive_seasonal   demand in the same month of the last year available at T            (baseline 1)
  ma12             mean of the last 12 months                                          (baseline 2)
  seasonal_ma      12-month mean x region-family seasonal index (data <= T)
  croston_sba      Croston with Syntetos-Boylan bias correction (intermittent demand)
  tsb              Teunter-Syntetos-Babai (intermittent demand with obsolescence)
  ets_damped       additive damped trend on log level x seasonal index (Holt-Winters style)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..panel import Panel


def _filled_history(p: Panel, T: int) -> np.ndarray:
    """Training target up to T with internal gaps interpolated and pre-launch months set to 0."""
    Y = p.history(T, "Y")[:, :T + 1].astype(float)
    df = pd.DataFrame(Y.T)
    df = df.interpolate(limit_area="inside")
    Y = df.T.values
    return np.where(np.isnan(Y), 0.0, Y)


def naive_seasonal(p: Panel, T: int, H: int) -> np.ndarray:
    Y = _filled_history(p, T)
    out = np.zeros((p.S, H))
    for h in range(1, H + 1):
        k = T + h - 12 * int(np.ceil(h / 12))
        out[:, h - 1] = Y[:, k] if k >= 0 else 0.0
    return out


def ma12(p: Panel, T: int, H: int) -> np.ndarray:
    Y = _filled_history(p, T)
    act = p.active[:, max(0, T - 11):T + 1]
    n = np.maximum(act.sum(1), 1)
    m = (Y[:, max(0, T - 11):T + 1] * act).sum(1) / n
    return np.repeat(m[:, None], H, axis=1)


def seasonal_index(p: Panel, T: int, years: int = 3) -> np.ndarray:
    """[S, 12] multiplicative index per region x family from the last `years` years <= T."""
    Y = _filled_history(p, T)
    lo = max(0, T - 12 * years + 1)
    blk = Y[:, lo:T + 1]
    mon = p.month_num[lo:T + 1]
    grp = pd.Series(p.region).astype(str) + "|" + pd.Series(p.family).astype(str)
    idx = np.ones((p.S, 12))
    for g, rows in grp.groupby(grp).groups.items():
        rows = np.asarray(rows)
        tot = blk[rows].sum(0)
        mean = tot.mean()
        if mean <= 0:
            continue
        si = np.array([tot[mon == m].mean() / mean if (mon == m).any() else 1.0 for m in range(1, 13)])
        idx[rows] = si
    return idx


def seasonal_ma(p: Panel, T: int, H: int) -> np.ndarray:
    base = ma12(p, T, H)
    si = seasonal_index(p, T)
    out = np.zeros_like(base)
    for h in range(1, H + 1):
        m = p.month_num[T + h] if T + h < p.M else ((p.month_num[T] + h - 1) % 12) + 1
        out[:, h - 1] = base[:, h - 1] * si[:, m - 1]
    return out


def _croston_core(Y: np.ndarray, start: np.ndarray, alpha: float, beta: float, mode: str) -> np.ndarray:
    S, M = Y.shape
    z = np.zeros(S)
    x = np.ones(S)          # interval (Croston) or probability (TSB)
    q = np.ones(S)
    init = np.zeros(S, dtype=bool)
    for t in range(M):
        y = Y[:, t]
        act = t >= start
        o = (y > 0) & act
        new = act & ~init & o
        z[new] = y[new]
        if mode == "tsb":
            x[new] = 1.0
        else:
            x[new] = 1.0
        q[new] = 1.0
        init |= new
        upd = act & init & ~new
        if mode == "tsb":
            z[upd & o] += alpha * (y[upd & o] - z[upd & o])
            x[upd] += beta * (o[upd].astype(float) - x[upd])
        else:
            u = upd & o
            z[u] += alpha * (y[u] - z[u])
            x[u] += beta * (q[u] - x[u])
            q[u] = 1.0
            q[upd & ~o] += 1.0
    if mode == "tsb":
        return z * x
    return (1 - beta / 2) * z / np.maximum(x, 1e-9)


def croston_sba(p: Panel, T: int, H: int, alpha: float = 0.1, beta: float = 0.1) -> np.ndarray:
    Y = _filled_history(p, T)
    f = _croston_core(Y, p.first, alpha, beta, "sba")
    f[~init_mask(p, T)] = 0.0
    return np.repeat(f[:, None], H, axis=1)


def tsb(p: Panel, T: int, H: int, alpha: float = 0.1, beta: float = 0.1) -> np.ndarray:
    Y = _filled_history(p, T)
    f = _croston_core(Y, p.first, alpha, beta, "tsb")
    return np.repeat(f[:, None], H, axis=1)


def init_mask(p: Panel, T: int) -> np.ndarray:
    return (p.first <= T)


def ets_damped(p: Panel, T: int, H: int, alpha: float = 0.2, beta: float = 0.05, phi: float = 0.9) -> np.ndarray:
    """Damped-trend exponential smoothing on the deseasonalised 3-month mean (handles ordering cycles)."""
    Y = _filled_history(p, T)
    si = seasonal_index(p, T)
    S = p.S
    lo = max(0, T - 47)
    lvl = np.zeros(S)
    trd = np.zeros(S)
    init = np.zeros(S, dtype=bool)
    for t in range(lo + 2, T + 1):
        m3 = Y[:, t - 2:t + 1].mean(1)
        sidx = si[:, [p.month_num[k] - 1 for k in range(t - 2, t + 1)]].mean(1)
        y = m3 / np.maximum(sidx, 0.05)
        act = (t - 2) >= p.first
        new = act & ~init
        lvl[new] = y[new]
        trd[new] = 0.0
        init |= new
        u = act & ~new
        prev = lvl[u].copy()
        lvl[u] = alpha * y[u] + (1 - alpha) * (prev + phi * trd[u])
        trd[u] = beta * (lvl[u] - prev) + (1 - beta) * phi * trd[u]
    out = np.zeros((S, H))
    damp = 0.0
    for h in range(1, H + 1):
        damp += phi ** h
        m = p.month_num[T + h] if T + h < p.M else ((p.month_num[T] + h - 1) % 12) + 1
        out[:, h - 1] = np.maximum(lvl + damp * trd, 0) * si[:, m - 1]
    return out


BASELINES = {
    "naive_seasonal": naive_seasonal,
    "ma12": ma12,
    "seasonal_ma": seasonal_ma,
    "croston_sba": croston_sba,
    "tsb": tsb,
    "ets_damped": ets_damped,
}
