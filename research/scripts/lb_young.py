"""Young-series checks: blend GBM with the launch-curve model; WAPE-optimal multiplier by age bucket."""
import warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250)
from celeris.panel import get_panel
from celeris.backtest import load_preds, wape, bias
p = get_panel()
res = load_preds(["gbm_v2", "launch"], p)
res["age"] = (res.t - res.h) - p.first[res.s.values]
young = (res.age < 24).values
A, G, L = res.actual.values, res.gbm_v2.values, res.launch.values
print("young rows", young.sum(), "share of actual", A[young].sum() / A.sum())
print("young: gbm WAPE %.4f bias %+.4f | launch WAPE %.4f bias %+.4f" % (wape(A[young], G[young]), bias(A[young], G[young]),
                                                                         wape(A[young], L[young]), bias(A[young], L[young])))
for w in [0.0, 0.1, 0.2, 0.3, 0.5]:
    f = G.copy()
    f[young] = (1 - w) * G[young] + w * L[young]
    pf = [round(wape(A[res.Origin.values == o], f[res.Origin.values == o]), 4) for o in sorted(res.Origin.unique())]
    print(f"blend w={w}: overall {wape(A, f):.4f} bias {bias(A, f):+.4f} young {wape(A[young], f[young]):.4f} folds {pf}")
for k in [0.9, 1.0, 1.05, 1.1, 1.2]:
    f = G.copy(); f[young] *= k
    print(f"young x{k}: overall {wape(A, f):.4f} young {wape(A[young], f[young]):.4f} bias {bias(A[young], f[young]):+.4f}")
for lo, hi in [(0, 6), (6, 12), (12, 24), (24, 36)]:
    m = (res.age >= lo).values & (res.age < hi).values
    best = min(((wape(A[m], G[m] * k), k) for k in np.arange(0.8, 1.41, 0.05)))
    print(f"age [{lo},{hi}): WAPE {wape(A[m], G[m]):.4f} bias {bias(A[m], G[m]):+.4f} best k {best[1]:.2f} -> {best[0]:.4f}")
