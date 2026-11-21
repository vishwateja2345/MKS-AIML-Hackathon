"""Round 3, experiment 10: leave-one-fold-out bucket multipliers on the final backtest predictions.

For cells of forecast size x intermittency class (x horizon bucket) the WAPE-optimal multiplier k solves
min_k sum |a - k f| (weighted median of a / f with weights f). Fitted on four backtest folds and scored on the fifth.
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

OUT = open(ROOT / "scratch" / "r3_cache" / "exp10.txt", "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)


df = pd.read_parquet(ROOT / "outputs" / "backtest" / "backtest_predictions.parquet")
a = df.Actual.values.astype(float)
f = df.Final.values.astype(float)
P(f"rows {len(df):,}; Final WAPE {wape(a, f):.4f} bias {bias(a, f):+.4f}; integer share {np.mean(np.isclose(f, np.round(f))):.3f}")

SIZE_EDGES = [0, 1, 2, 4, 8, 16, 32, 64, 128, 1e9]
df["sz"] = pd.cut(df.Final, SIZE_EDGES, right=False, labels=False).astype(int)
df["hb"] = pd.cut(df.h, [0, 6, 12, 19], labels=False).astype(int)
df["cls"] = df.Intermittency_Class.astype(str)
folds = sorted(df.Origin.unique())
fold_mask = {o: (df.Origin == o).values for o in folds}


def wmedian(r, w):
    o = np.argsort(r)
    r, w = r[o], w[o]
    c = np.cumsum(w)
    return float(r[np.searchsorted(c, 0.5 * c[-1])])


def lofo(keys, lam=1.0, min_rows=300):
    pred = f.copy()
    for o in folds:
        tr = df[(df.Origin != o) & (df.Final > 0)]
        mult = {}
        for k, g in tr.groupby(keys):
            if len(g) >= min_rows:
                r = g.Actual.values / g.Final.values
                mult[k] = 1.0 + lam * (wmedian(r, g.Final.values) - 1.0)
        idx = np.flatnonzero(fold_mask[o] & (df.Final.values > 0))
        sub = df.iloc[idx]
        ks = list(sub[keys].itertuples(index=False, name=None)) if len(keys) > 1 else sub[keys[0]].tolist()
        pred[idx] = f[idx] * np.array([mult.get(k, 1.0) for k in ks])
    return pred


P("\nleave-one-fold-out bucket multipliers (weighted median of actual / forecast, weights = forecast), continuous result:")
P(f"  baseline Final                       WAPE {wape(a, f):.4f} bias {bias(a, f):+.4f}")
for lab, keys in [("size", ["sz"]), ("size x class", ["sz", "cls"]), ("size x horizon", ["sz", "hb"]),
                  ("size x class x horizon", ["sz", "cls", "hb"])]:
    for lam in (1.0, 0.5):
        pr = lofo(keys, lam)
        per = " ".join(f"{wape(a[fold_mask[o]], pr[fold_mask[o]]):.4f}" for o in folds)
        P(f"  {lab:<24} lam {lam:.1f}  WAPE {wape(a, pr):.4f} bias {bias(a, pr):+.4f}   per fold {per}")
P("  folds:", folds)
P("  baseline per fold:  " + " ".join(f"{wape(a[fold_mask[o]], f[fold_mask[o]]):.4f}" for o in folds))

P("\nmultipliers on all five folds (size x class), cells with >= 300 rows:")
tr = df[df.Final > 0]
P("  size_bucket class          n   weighted-median-ratio  sum-ratio")
for (s, c), g in tr.groupby(["sz", "cls"]):
    if len(g) >= 300:
        r = g.Actual.values / g.Final.values
        P(f"  {int(s)} {c:<16} {len(g):>6}  {wmedian(r, g.Final.values):.3f}  {g.Actual.sum() / g.Final.sum():.3f}")
OUT.close()
