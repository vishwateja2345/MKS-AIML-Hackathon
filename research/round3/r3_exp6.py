"""Round 3, experiment 6: regularisation / step-size search for the base-feature learner (uncorrected), four backtest origins.
Production 'tw': 63 leaves, min 100 rows per leaf, lambda_l2 1, lr 0.05, 600 rounds, Tweedie 1.2."""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402

from celeris.backtest import bias, eval_frame, wape  # noqa: E402
from celeris.models import ensemble as E  # noqa: E402
from celeris.panel import get_panel  # noqa: E402

CACHE = ROOT / "scratch" / "r3_cache"
OUT = open(CACHE / "exp6.txt", "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)


p = get_panel()
b = E.MEMBERS["tw"]["params"]


def spec(rounds=600, **kw):
    return dict(params=dict(b, objective="tweedie", tweedie_variance_power=1.2, **kw), rounds=rounds, fb="base")


CONFIGS = {
    "C0 production": spec(),
    "C1 l127 m500 l2=10 r500": spec(500, num_leaves=127, min_data_in_leaf=500, lambda_l2=10.0),
    "C2 l127 m1000 l2=10 r500": spec(500, num_leaves=127, min_data_in_leaf=1000, lambda_l2=10.0),
    "C3 l255 m1000 l2=20 ff.7 r400": spec(400, num_leaves=255, min_data_in_leaf=1000, lambda_l2=20.0, feature_fraction=0.7),
    "C4 l63 m500 l2=10 ff.6 r600": spec(600, num_leaves=63, min_data_in_leaf=500, lambda_l2=10.0, feature_fraction=0.6),
    "C5 l127 m500 l2=50 r500": spec(500, num_leaves=127, min_data_in_leaf=500, lambda_l2=50.0),
    "C6 l127 m500 l2=10 lr.03 r900": spec(900, num_leaves=127, min_data_in_leaf=500, lambda_l2=10.0, learning_rate=0.03),
    "C7 l63 m2000 l2=10 r500": spec(500, num_leaves=63, min_data_in_leaf=2000, lambda_l2=10.0),
    "C8 C1 + extra_trees": spec(500, num_leaves=127, min_data_in_leaf=500, lambda_l2=10.0, extra_trees=True),
    "C9 l127 m300 l2=10 ff.5 r500": spec(500, num_leaves=127, min_data_in_leaf=300, lambda_l2=10.0, feature_fraction=0.5),
}
ens = E.Ensemble(p, members=CONFIGS)
res = {k: [] for k in CONFIGS}
for o in ["2023-09", "2024-03", "2024-09", "2025-03"]:
    T = p.mpos[o]
    t0 = time.time()
    ens.fit(T, verbose=False)
    pr = ens.predict_members(T, 19)
    f = eval_frame(p, T)
    for k in CONFIGS:
        pred = np.clip(pr[k][f.s.values, f.h.values - 1], 0, None)
        res[k].append((f.actual.values, pred))
        P(f"{o} {k:32s} WAPE {wape(f.actual, pred):.4f} bias {bias(f.actual, pred):+.4f}")
    P(f"  ({time.time() - t0:.0f}s)")
    ens.models.clear()
P("\npooled over the four origins:")
for k in CONFIGS:
    a = np.concatenate([x[0] for x in res[k]])
    pr = np.concatenate([x[1] for x in res[k]])
    per = " ".join(f"{wape(x[0], x[1]):.4f}" for x in res[k])
    P(f"{k:32s} WAPE {wape(a, pr):.4f} bias {bias(a, pr):+.4f}   per origin: {per}")
OUT.close()
