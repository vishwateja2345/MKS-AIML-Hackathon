"""Round 3, experiment 4: Tweedie variance power of the base learner (1.2 in production) at two origins, uncorrected."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import os  # noqa: E402

os.chdir(ROOT)

import numpy as np  # noqa: E402

from celeris.backtest import eval_frame, wape, bias  # noqa: E402
from celeris.models import ensemble as E  # noqa: E402
from celeris.panel import get_panel  # noqa: E402

CACHE = ROOT / "scratch" / "r3_cache"
OUT = open(CACHE / "exp4.txt", "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)
    print(*a, flush=True)


p = get_panel()
base = E.MEMBERS["tw"]
members = {f"tw_p{str(pw).replace('.', '')}": dict(params=dict(base["params"], tweedie_variance_power=pw), rounds=base["rounds"], fb="base")
           for pw in (1.2, 1.5, 1.8)}
members["tw_p12_r1000_lr03"] = dict(params=dict(base["params"], tweedie_variance_power=1.2, learning_rate=0.03), rounds=1000, fb="base")
members["tw_p12_l31"] = dict(params=dict(base["params"], tweedie_variance_power=1.2, num_leaves=31, min_data_in_leaf=200), rounds=800, fb="base")
members["tw_p12_l127_m500"] = dict(params=dict(base["params"], tweedie_variance_power=1.2, num_leaves=127, min_data_in_leaf=500, lambda_l2=10.0), rounds=500, fb="base")
ens = E.Ensemble(p, members=members)
res = {k: [] for k in members}
for o in ["2024-03", "2025-03"]:
    T = p.mpos[o]
    t0 = time.time()
    ens.fit(T, verbose=False)
    pr = ens.predict_members(T, 19)
    f = eval_frame(p, T)
    for k in members:
        pred = np.clip(pr[k][f.s.values, f.h.values - 1], 0, None)
        res[k].append((f.actual.values, pred))
        P(f"{o} {k:22s} WAPE {wape(f.actual, pred):.4f} bias {bias(f.actual, pred):+.4f}")
    P(f"  ({time.time() - t0:.0f}s)")
P("\npooled over the two origins:")
for k in members:
    a = np.concatenate([x[0] for x in res[k]])
    pr = np.concatenate([x[1] for x in res[k]])
    P(f"{k:22s} WAPE {wape(a, pr):.4f} bias {bias(a, pr):+.4f}")
OUT.close()
