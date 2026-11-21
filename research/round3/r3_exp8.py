"""Round 3, experiment 8: volume exponent of the training weights (production: Model_Weight x sqrt(scale)) for the base learner."""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402

from celeris.backtest import bias, eval_frame, wape  # noqa: E402
from celeris.models import ensemble as E  # noqa: E402
from celeris.models.features import FeatureBuilder, training_set  # noqa: E402
from celeris.panel import CATS, get_panel  # noqa: E402

CACHE = ROOT / "scratch" / "r3_cache"
OUT = open(CACHE / "exp8.txt", "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)


p = get_panel()
fb = FeatureBuilder(p)
spec = E.MEMBERS["tw"]
ALPHAS = [0.0, 0.5, 1.0, 1.5]
res = {a: [] for a in ALPHAS}
for o in ["2023-09", "2024-09", "2025-03"]:
    T = p.mpos[o]
    t0 = time.time()
    X, y, w, meta = training_set(fb, E.train_origins(T, 2), max_target=T)
    X = X.astype({c: np.float32 for c in X.columns if X[c].dtype == np.float64})
    y = np.clip(y, 0, 20)
    sc = meta.scale.values
    w_base = w / np.sqrt(sc)                       # Model_Weight (switch-adjusted) without the volume factor
    Xp, s, t, scale = fb.build(T, np.arange(p.S), range(1, 20))
    Xp = Xp[list(X.columns)].astype({c: np.float32 for c in X.columns if Xp[c].dtype == np.float64})
    f = eval_frame(p, T)
    for a in ALPHAS:
        ds = lgb.Dataset(X, y, weight=w_base * sc ** a, categorical_feature=[c for c in CATS if c in X.columns], free_raw_data=False)
        model = lgb.train(dict(spec["params"]), ds, num_boost_round=spec["rounds"])
        pr = np.clip(model.predict(Xp), 0, None) * scale
        M = np.zeros((p.S, 19))
        M[s, t - T - 1] = pr
        pred = np.clip(M[f.s.values, f.h.values - 1], 0, None)
        res[a].append((f.actual.values, pred))
        P(f"{o} alpha={a:.1f}  WAPE {wape(f.actual, pred):.4f} bias {bias(f.actual, pred):+.4f}")
    P(f"  ({time.time() - t0:.0f}s)")
P("\npooled:")
for a in ALPHAS:
    aa = np.concatenate([x[0] for x in res[a]])
    pp = np.concatenate([x[1] for x in res[a]])
    P(f"alpha={a:.1f}  WAPE {wape(aa, pp):.4f} bias {bias(aa, pp):+.4f}  per origin: " + " ".join(f"{wape(x[0], x[1]):.4f}" for x in res[a]))
OUT.close()
