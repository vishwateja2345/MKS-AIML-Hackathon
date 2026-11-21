"""Round 3, experiment 13: how robust is the choice of a median-like forecast to the scoring metric (which the brief does not name)?

Scores the final backtest forecast and uniform scalings of it under WAPE, RMSE, MAPE (actual > 0), sMAPE, RMSLE and bias.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = open(ROOT / "scratch" / "r3_cache" / "exp13.txt", "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)


df = pd.read_parquet(ROOT / "outputs" / "backtest" / "backtest_predictions.parquet")
a = df.Actual.values.astype(float)
f0 = df.Final.values.astype(float)


def metrics(f):
    pos = a > 0
    denom = np.abs(a) + np.abs(f)
    smape = np.where(denom > 0, 2 * np.abs(a - f) / np.where(denom > 0, denom, 1), 0.0).mean()
    return dict(WAPE=np.abs(a - f).sum() / a.sum(), RMSE=float(np.sqrt(np.mean((a - f) ** 2))),
                MAPE=float(np.mean(np.abs(a[pos] - f[pos]) / a[pos])), sMAPE=float(smape),
                RMSLE=float(np.sqrt(np.mean((np.log1p(f) - np.log1p(a)) ** 2))), bias=float((f.sum() - a.sum()) / a.sum()))


P("uniform scaling of the final backtest forecast (continuous, 5 folds, 276k rows)")
P(f"{'scale':>6} {'WAPE':>8} {'RMSE':>8} {'MAPE':>8} {'sMAPE':>8} {'RMSLE':>8} {'bias':>8}")
base = metrics(f0)
for k in (0.90, 0.95, 1.00, 1.02, 1.04, 1.06, 1.10):
    m = metrics(f0 * k)
    P(f"{k:>6.2f} " + " ".join(f"{m[c]:>8.4f}" if c != "RMSE" else f"{m[c]:>8.3f}" for c in ("WAPE", "RMSE", "MAPE", "sMAPE", "RMSLE", "bias")))
P("\nrelative to scale 1.00 (percent change):")
for k in (0.95, 1.02, 1.04, 1.06):
    m = metrics(f0 * k)
    P(f"{k:>6.2f} " + " ".join(f"{c} {100 * (m[c] / base[c] - 1):+6.2f}%" if c != "bias" else "" for c in ("WAPE", "RMSE", "MAPE", "sMAPE", "RMSLE")))
OUT.close()
