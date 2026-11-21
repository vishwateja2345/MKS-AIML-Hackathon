"""r2h last-mile submission post-processing for the Celeris forecast (round 2, prefix r2h).

Applied AFTER the recipe (recipe.predict_final / recipe.combine_backtest) and the lifecycle / event rules of
celeris/forecast.py, at the point where forecast.py turns the continuous P50 into integers. Everything here is
calibrated on backtest residuals with nesting (numbers: scratch/r2h_report.py, scratch/r2h_v3_fuel2.py).

RECOMMENDED (robust under every nesting scheme, recipe v2 and v3):
  1. integerise(F, z): round half up, and forecasts below z units become 0. The WAPE-optimal point forecast is the
     conditional median; for a forecast below ~3 units the model mean is mostly the probability of a rare order and
     the median is 0 (backtest rows with forecast in (0.5, 2]: ~90% zero actuals; (2, 3]: 54%, median 0). z is chosen on calibration folds
     by grid search (fit_zero_threshold): 2.0-3.0 in every fold and scheme, 3.0 on all 5 folds. Nested gain vs np.round: about -0.5e-4
     WAPE (v2 and v3), 5/5 folds; vs the continuous forecast -1.6 to -1.7e-4.
  2. Orion Driveline NA retooling (EV-062, Jul-Aug 2027): orion_factor() = forecast-weighted MEDIAN of the per-series
     Nexon-strike ratio (0.157) instead of the aggregate ratio (0.247). For row-level WAPE the median is optimal; on
     the production model's own forecasts of the Nexon strike rows, the factor chosen leave-one-fold-out is 0.17-0.19
     and beats 0.247 on all 4 folds (held-out relative error 0.48-0.56 vs 0.56-0.61).

OPTIONAL (positive in nested 5-fold backtests, NOT robust out of time, so not recommended for the submission):
  3. apply_channel(F, channel, effects): relative Sales-channel multiplier (Aftermarket under-forecast vs the other
     channels in every production fold, +4..+8% log). Nested 5-fold gain -6..-8e-4 (purged LOFO), -3.8..-4.9e-4
     (forward), but it reverses on the 2021-09 / 2022-03 folds (+16..+28e-4) and on the out-of-time origins
     2025-09 / 2026-03 (+0.1..+3.5e-4). The effect follows the fuel-price cycle (corr -0.9 with the window change of
     the fuel index) and is shrinking. Inside the v3 nested correction an Aftermarket indicator gives -1.8e-4 on the
     5 folds but +8.9e-4 on the 2 late origins.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CHANNEL_KEY = "Sales_Channel"
Z_GRID = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
DEFAULT_Z = 3.0                      # chosen on the 5 production folds (v2 and v3 both give 3.0)


def _wmedian(x, w) -> float:
    x, w = np.asarray(x, float), np.asarray(w, float)
    if len(x) == 0 or w.sum() <= 0:
        return 1.0
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w)
    return float(x[np.searchsorted(c, 0.5 * c[-1])])


# ------------------------------------------------------------------------------------------------ integers
def integerise(F, z: float = DEFAULT_Z) -> np.ndarray:
    """Round half up; forecasts below z become 0. Works on any array shape."""
    F = np.clip(np.asarray(F, float), 0, None)
    return np.where(F < z, 0.0, np.floor(F + 0.5))


def fit_zero_threshold(actual, forecast, grid=Z_GRID) -> float:
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    return float(min(grid, key=lambda z: np.abs(a - integerise(f, z)).sum()))


# ------------------------------------------------------------------------------------------------ Orion
def orion_factor(demand: pd.DataFrame) -> float:
    """WAPE-optimal multiplier for a 2-month customer shutdown, from the Nexon Europe strike (EV-038, Oct-Nov 2023):
    forecast-weighted median over the analogue series of (strike-month demand / Jun-Sep 2023 mean)."""
    nx = demand[demand.Customer_Name.eq("Nexon Motor Group") & demand.Region.eq("Europe")]
    pv = nx.pivot_table(index="SKU_ID", columns="Date", values="Demand_Unconstrained")
    base = pv.loc[:, "2023-06":"2023-09"].mean(1)
    x = pd.concat([pd.DataFrame({"r": pv[m] / base, "w": base}) for m in ("2023-10", "2023-11")]).dropna()
    x = x[x.w > 0]
    return _wmedian(x.r.values, x.w.values)


def orion_factor_aggregate(demand: pd.DataFrame) -> float:
    """The factor celeris/forecast.py uses today (aggregate ratio, 0.247)."""
    nex = (demand[demand.Customer_Name.eq("Nexon Motor Group") & demand.Region.eq("Europe")]
           .groupby("Date").Demand_Unconstrained.sum())
    return float(nex.loc["2023-10":"2023-11"].mean() / nex.loc["2023-06":"2023-09"].mean())


def orion_factor_backtest(bt: pd.DataFrame, col: str = "final", grid=None) -> float:
    """WAPE-optimal multiplier on the MODEL forecast of the Nexon strike rows (Nexon Motor Group, Europe, Oct-Nov 2023)
    pooled over the backtest folds whose window covers them (2022-03 .. 2023-09 origins). This is exactly the
    operation applied to the Orion rows (model forecast x factor). 0.18 on the production model; leave-one-fold-out
    0.17-0.19."""
    grid = np.round(np.arange(0.05, 0.41, 0.01), 2) if grid is None else grid
    b = bt[bt.Customer_Name.eq("Nexon Motor Group") & bt.Region.eq("Europe") & bt.Date.isin(["2023-10", "2023-11"])]
    if b.empty:
        raise ValueError("no Nexon strike rows in the backtest frame")
    return float(min(grid, key=lambda k: np.abs(b.actual.values - k * b[col].values).sum()))


# ------------------------------------------------------------------------------------------------ channel (optional)
def channel_fold_effects(bt: pd.DataFrame, col: str = "final", key: str = CHANNEL_KEY) -> pd.DataFrame:
    """[channel x fold] log f-weighted median of actual/forecast, relative to the fold's overall value."""
    bt = bt[bt[col] > 0]
    out = []
    for o, g in bt.groupby("Origin"):
        ka = _wmedian(g.actual / g[col], g[col])
        e = g.groupby(key).apply(lambda d: np.log(_wmedian(d.actual / d[col], d[col]) / ka), include_groups=False)
        out.append(e.rename(o))
    return pd.concat(out, axis=1)


def fit_channel(bt: pd.DataFrame, col: str = "final", key: str = CHANNEL_KEY) -> dict:
    """Empirical-Bayes shrunk relative channel effect (log) from the folds in `bt` (factor t^2 / (1 + t^2))."""
    pf = channel_fold_effects(bt, col, key)
    m = pf.mean(axis=1)
    if pf.shape[1] < 2:
        return {k: 0.0 for k in m.index}
    se = pf.std(axis=1, ddof=1) / np.sqrt(pf.notna().sum(axis=1))
    t2 = (m / se) ** 2
    return (m * (t2 / (1.0 + t2)).fillna(0.0)).to_dict()


def apply_channel(F: np.ndarray, channel: np.ndarray, effects: dict) -> np.ndarray:
    e = pd.Series(np.asarray(channel)).map(effects).fillna(0.0).values
    return F * (np.exp(e) if np.ndim(F) == 1 else np.exp(e)[:, None])


# ------------------------------------------------------------------------------------------------ wrappers
def fit(bt: pd.DataFrame, col: str = "final", channel: bool = False) -> dict:
    """Last-mile state from backtest rows (Origin, actual, <col>[, Sales_Channel])."""
    eff = fit_channel(bt, col) if channel else {}
    f1 = apply_channel(bt[col].values, bt[CHANNEL_KEY].values, eff) if channel else bt[col].values
    return {"channel_effects": eff, "zero_threshold": fit_zero_threshold(bt.actual.values, f1)}


def apply_backtest(state: dict, rows: pd.DataFrame, col: str = "final") -> np.ndarray:
    f = rows[col].values.astype(float)
    if state.get("channel_effects"):
        f = apply_channel(f, rows[CHANNEL_KEY].values, state["channel_effects"])
    return integerise(f, state["zero_threshold"])


def submission_p50(fc: pd.DataFrame, state: dict, orion_old: float | None = None, orion_new: float | None = None,
                   col: str = "P50", method_col: str = "Method") -> np.ndarray:
    """Integer P50 for celeris/forecast.py. `fc` is the forecast frame AFTER apply_lifecycle and future_events and
    BEFORE rounding (continuous P50). Rule rows (post-EOL, lost accounts) stay 0. Orion event rows are re-scaled
    from orion_old to orion_new when both are given.
    The zero threshold applies to plain model rows only: it was calibrated on backtest rows, where a forecast below
    3 units means a rare order. Event-scaled rows (a scaled-down regular order) and launch-analogue rows (early ramp)
    are rounded half up without it."""
    f = fc[col].values.astype(float).copy()
    meth = fc[method_col].astype(str)
    model = meth.str.startswith("Global LightGBM").values
    ev = meth.str.contains("x event").values
    if state.get("channel_effects"):
        f[model] = apply_channel(f[model], fc[CHANNEL_KEY].values[model], state["channel_effects"])
    if orion_old and orion_new:
        f[ev] = f[ev] * orion_new / orion_old
    plain = model & ~ev
    out = np.where(plain, integerise(f, state["zero_threshold"]), integerise(f, 0.0))
    out[meth.eq("Rule").values] = 0.0
    return out.astype(int)
