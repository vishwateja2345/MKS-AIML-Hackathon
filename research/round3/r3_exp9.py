"""Round 3, experiment 9: do regularised learners help at the ensemble level?

Refits the six production learners with stronger regularisation (larger min_data_in_leaf, lambda_l2 = 10, a smaller
feature fraction) at the five backtest origins and compares the uncorrected six-learner means (production vs
regularised vs all twelve). The production backtest members are read from outputs/backtest/preds_*.parquet.
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from celeris import config as C  # noqa: E402
from celeris.backtest import bias, eval_frame, load_preds, wape  # noqa: E402
from celeris.models import ensemble as E  # noqa: E402
from celeris.models import ensemble_level as L  # noqa: E402
from celeris.models.recipe import MEMBER_NAMES  # noqa: E402
from celeris.panel import get_panel  # noqa: E402

CACHE = ROOT / "scratch" / "r3_cache"
OUT = open(CACHE / "exp9.txt", "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)


REG = {
    "tw": dict(params=dict(E.BASE, objective="tweedie", tweedie_variance_power=1.2, min_data_in_leaf=500,
                           lambda_l2=10.0, feature_fraction=0.6), rounds=600, fb="base"),
    "twf2": dict(params=dict(E.BASE, objective="tweedie", tweedie_variance_power=1.2, min_data_in_leaf=500,
                             lambda_l2=10.0, feature_fraction=0.6), rounds=600, fb="pooled"),
    "twf2b": dict(params=dict(E.BASE, objective="tweedie", tweedie_variance_power=1.3, num_leaves=127,
                              min_data_in_leaf=500, feature_fraction=0.5, lambda_l2=10.0, seed=11), rounds=500,
                  fb="pooled"),
}
L.MEMBERS = {f"lvl_{k}": dict(v) for k, v in REG.items()}
NEW = [f"reg_{n}" for n in MEMBER_NAMES]

p = get_panel()
prod = load_preds(MEMBER_NAMES, p)
frames = []
ORDER = ["2025-03", "2024-09", "2024-03", "2023-09", "2023-03"]


def report():
    R = pd.concat(frames, ignore_index=True)
    R.to_parquet(CACHE / "exp9_frame.parquet", index=False)
    P(f"origins done: {sorted(R.Origin.unique())}   rows {len(R):,}")
    P("\nper member (pooled over the origins done):")
    for n in MEMBER_NAMES:
        P(f"  {n:<10} prod {wape(R.actual, R[n]):.4f} ({bias(R.actual, R[n]):+.4f})   reg {wape(R.actual, R['reg_' + n]):.4f} "
          f"({bias(R.actual, R['reg_' + n]):+.4f})")
    pm = R[MEMBER_NAMES].clip(lower=0).mean(axis=1)
    rm = R[NEW].clip(lower=0).mean(axis=1)
    am = R[MEMBER_NAMES + NEW].clip(lower=0).mean(axis=1)
    P("\nuncorrected means (pooled):")
    for lab, v in [("production six", pm), ("regularised six", rm), ("all twelve", am)]:
        P(f"  {lab:<16} WAPE {wape(R.actual, v):.4f} bias {bias(R.actual, v):+.4f}   per origin: "
          + " ".join(f"{o} {wape(g.actual, v[g.index]):.4f}" for o, g in R.groupby('Origin')))
    # the same comparison at the production bias (one scalar), so a level difference does not decide
    k_r = pm.sum() / rm.sum()
    k_a = pm.sum() / am.sum()
    P(f"  regularised six x{k_r:.4f} (bias matched) WAPE {wape(R.actual, rm * k_r):.4f};  twelve x{k_a:.4f} WAPE {wape(R.actual, am * k_a):.4f}")


for o in ORDER:
    t0 = time.time()
    T = p.mpos[o]
    ens = E.Ensemble(p, members=REG)
    lens = L.LevelEnsemble(p)
    new = dict(ens.predict_members(T, 19))
    new.update(lens.predict_members(T, 19))
    f = eval_frame(p, T)
    g = prod[prod.Origin == o][["s", "t"] + MEMBER_NAMES]
    f = f.merge(g, on=["s", "t"], how="inner")
    f["Origin"] = o
    for n in MEMBER_NAMES:
        key = n[4:] if n.startswith("ens_") else n
        f["reg_" + n] = np.clip(new[key][f.s.values, f.h.values - 1], 0, None)
    frames.append(f)
    P(f"== {o}: {len(f):,} rows, {time.time() - t0:.0f}s")
    report()
OUT.close()
