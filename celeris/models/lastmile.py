"""Last-mile steps between the continuous forecast and the integer submission (Workstream 4).

Two small, separately validated steps (round-2 research, research/round2/r2h_lastmile.py):

1. Zero threshold in the integer rounding. WAPE is minimised by the median, and for a series whose model mean is
   below about 3 units a month that mean is mostly the probability of a rare order: about 90% of backtest rows
   forecast at 0.5-2 units have an actual of 0. Plain model rows below z become 0, all others are rounded half up.
   z is chosen on backtest rows from the grid below (2.5-3.0 in every nested fold, 3.0 on all five folds).
   Nested 5-fold gain over plain rounding: about 0.5e-4 WAPE; over the continuous forecast: 1.7e-4.
   Event-scaled rows, launch analogues and rule rows are not thresholded.

2. Customer-shutdown factor for a known event in the forecast window (Orion Driveline NA retooling, Jul-Aug 2027,
   EV-062). The analogue is the Nexon Europe strike (EV-038, Oct-Nov 2023). The factor applied to the model
   forecast is the WAPE-optimal multiplier of the model's own backtest forecasts of the strike months, i.e. exactly
   the operation applied to the Orion rows. The aggregate demand ratio (0.25) over-states demand in a shutdown
   because the per-series ratios are skewed (median 0.16); the fitted factor is 0.17, and leave-one-origin-out it
   lowers the held-out error of the strike rows in both folds.

Both steps use only backtest rows and history up to 2026-10.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

Z_GRID = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
FACTOR_GRID = np.round(np.arange(0.05, 0.41, 0.01), 2)


def integerise(F, z: float) -> np.ndarray:
    """Round half up; forecasts below z become 0."""
    F = np.asarray(F, float)
    return np.where(F < z, 0.0, np.floor(F + 0.5))


def fit_zero_threshold(actual, forecast, grid=Z_GRID) -> float:
    """z from `grid` with the lowest absolute error of integerise(forecast, z) on backtest rows."""
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    return float(min(grid, key=lambda z: np.abs(a - integerise(f, z)).sum()))


def shutdown_factor(bt: pd.DataFrame, history: pd.DataFrame, customer: str = "Nexon Motor Group",
                    region: str = "Europe", months=("2023-10", "2023-11"), col: str = "final",
                    grid=FACTOR_GRID) -> float | None:
    """WAPE-optimal multiplier on the model's backtest forecasts of a past customer shutdown.

    bt: backtest rows (SKU_ID, Region, Date, actual, <col>). history: demand history (Date, SKU_ID, Region,
    Customer_Name); the analogue series are those the customer held in the shutdown months (the customer at the
    time, not the test-window customer). None when the backtest has no such rows."""
    months = list(months)
    held = history[history.Customer_Name.eq(customer) & history.Region.eq(region) & history.Date.isin(months)]
    keys = pd.MultiIndex.from_frame(held[["SKU_ID", "Region", "Date"]].drop_duplicates())
    rows = pd.MultiIndex.from_frame(bt[["SKU_ID", "Region", "Date"]])
    b = bt[rows.isin(keys)]
    if b.empty:
        return None
    return float(min(grid, key=lambda k: np.abs(b.actual.values - k * b[col].values).sum()))


def submission_p50(P50, plain_model, rule, z: float) -> np.ndarray:
    """Integer P50: plain model rows thresholded at z, other rows rounded half up, rule rows 0."""
    P50 = np.asarray(P50, float)
    out = np.where(np.asarray(plain_model, bool), integerise(P50, z), integerise(P50, 0.0))
    out[np.asarray(rule, bool)] = 0.0
    return np.clip(out, 0, None).astype(int)
