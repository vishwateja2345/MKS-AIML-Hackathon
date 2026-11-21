"""Round 3, experiment 11: aggregator of the six learners and blends of the final forecast with the simple baselines.

Both scored on the cached final backtest predictions. (a) uncorrected aggregators: mean, median, trimmed mean, geometric
mean of the six members. (b) leave-one-fold-out blend weights between Final and each baseline, by intermittency class.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from celeris.backtest import bias, wape  # noqa: E402

OUT = open(ROOT / "scratch" / "r3_cache" / "exp11.txt", "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)


df = pd.read_parquet(ROOT / "outputs" / "backtest" / "backtest_predictions.parquet")
a = df.Actual.values.astype(float)
M = ["ens_tw", "ens_twf2", "ens_twf2b", "lvl_tw", "lvl_twf2", "lvl_twf2b"]
X = np.clip(df[M].values.astype(float), 0, None)
folds = sorted(df.Origin.unique())
fm = {o: (df.Origin == o).values for o in folds}


def line(lab, v):
    per = " ".join(f"{wape(a[fm[o]], v[fm[o]]):.4f}" for o in folds)
    P(f"  {lab:<34} WAPE {wape(a, v):.4f} bias {bias(a, v):+.4f}  per fold {per}")


P("(a) uncorrected aggregators of the six learners (production: mean, then the nested correction)")
line("mean", X.mean(axis=1))
line("median", np.median(X, axis=1))
Xs = np.sort(X, axis=1)
line("trimmed mean (drop min and max)", Xs[:, 1:-1].mean(axis=1))
line("geometric mean (+1)", np.expm1(np.log1p(X).mean(axis=1)))
line("base three only", X[:, :3].mean(axis=1))
line("level three only", X[:, 3:].mean(axis=1))
line("0.25 base + 0.75 level", 0.25 * X[:, :3].mean(axis=1) + 0.75 * X[:, 3:].mean(axis=1))
line("Final (corrected, for reference)", df.Final.values.astype(float))

P("\n(b) blend of Final with a baseline, weight chosen leave-one-fold-out per intermittency class")
cls = df.Intermittency_Class.astype(str).values
W = [0.0, 0.05, 0.1, 0.2, 0.3]
F = df.Final.values.astype(float)
for base in ["naive_seasonal", "ma12", "seasonal_ma", "tsb", "croston_sba", "ets_damped"]:
    B = np.clip(df[base].values.astype(float), 0, None)
    pred = F.copy()
    chosen = {}
    for o in folds:
        tr = ~fm[o]
        for c in np.unique(cls):
            m = tr & (cls == c)
            errs = [np.abs(a[m] - ((1 - w) * F[m] + w * B[m])).sum() for w in W]
            w = W[int(np.argmin(errs))]
            chosen[(o, c)] = w
            t = fm[o] & (cls == c)
            pred[t] = (1 - w) * F[t] + w * B[t]
    ws = " ".join(f"{chosen[(o, 'Smooth')]:.2f}" if (o, "Smooth") in chosen else "-" for o in folds)
    line(f"Final + {base}", pred)
    P(f"      weights chosen for Smooth by fold: {ws}")
OUT.close()
