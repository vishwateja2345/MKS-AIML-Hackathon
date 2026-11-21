"""Run gt_gbm specs through the rolling-origin backtest, sharing one training superset per origin.
usage: python -P scratch/gt_run.py SPEC1,SPEC2 ORIGINS [--force]
   ORIGINS: all | 2f (2024-03,2025-03) | comma list.   Per-origin results cached in scratch/gt_cache/.
   When a spec has all 5 origins cached, outputs/backtest/preds_gt_<spec>.parquet is written."""
import gc, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from celeris import config as C
from celeris.panel import get_panel
from celeris.backtest import eval_frame, attach_attributes, wape, bias
from celeris.models import gt_gbm
from gt_specs import S as SPECS

CACHE = Path(__file__).resolve().parent / "gt_cache"
CACHE.mkdir(exist_ok=True)
names = sys.argv[1].split(",")
o_arg = sys.argv[2] if len(sys.argv) > 2 else "2f"
origins = C.BACKTEST_ORIGINS if o_arg == "all" else (["2024-03", "2025-03"] if o_arg == "2f" else o_arg.split(","))
force = "--force" in sys.argv
p = get_panel()
H = C.HORIZON
for o in origins:
    todo = [n for n in names if force or not (CACHE / f"{n}@{o}.parquet").exists()]
    if not todo:
        continue
    T = p.mpos[o]
    t0 = time.time()
    sps = [SPECS[n] for n in todo]
    step = gt_gbm.superset_step(sps)
    D = gt_gbm.training_superset(p, T, step=step, min_origin=min(sp["min_origin"] for sp in sps))
    PF = gt_gbm.prediction_frame(p, T, H)
    ev = eval_frame(p, T)
    print(f"[{o}] superset step {step}: {len(D['y']):,} rows ({time.time() - t0:.0f}s)", flush=True)
    for n, sp in zip(todo, sps):
        t1 = time.time()
        members = gt_gbm.fit(p, T, sp, D=D, verbose=False)
        F = gt_gbm.predict_with(p, members, T, H, PF=PF)
        imp = {}
        for mdl, cols, hb in members:
            for c, v in zip(cols, mdl.feature_importance("gain")):
                imp[c] = imp.get(c, 0.0) + float(v)
        pd.Series(imp).sort_values(ascending=False).to_csv(CACHE / f"{n}@{o}_imp.csv")
        f = ev.copy()
        f["pred"] = np.clip(np.nan_to_num(F[f.s.values, f.h.values - 1], nan=0.0), 0, None)
        f["Origin"] = o
        f.to_parquet(CACHE / f"{n}@{o}.parquet", index=False)
        for k in sp.get("iters", ()):           # same fit scored at fewer boosting rounds
            Fk = gt_gbm.predict_with(p, members, T, H, PF=PF, num_iteration=k)
            fk = ev.copy()
            fk["pred"] = np.clip(np.nan_to_num(Fk[fk.s.values, fk.h.values - 1], nan=0.0), 0, None)
            fk["Origin"] = o
            fk.to_parquet(CACHE / f"{n}~{k}@{o}.parquet", index=False)
            print(f"  {n + '~' + str(k):28s} @ {o}: WAPE {wape(fk.actual, fk.pred):.4f}  bias {bias(fk.actual, fk.pred):+.4f}",
                  flush=True)
        print(f"  {n:28s} @ {o}: WAPE {wape(f.actual, f.pred):.4f}  bias {bias(f.actual, f.pred):+.4f}  "
              f"({len(members)} models, {time.time() - t1:.0f}s)", flush=True)
        del members
        gc.collect()
    del D, PF
    gc.collect()
# write full backtests
for n in names:
    fs = [CACHE / f"{n}@{o}.parquet" for o in C.BACKTEST_ORIGINS]
    if all(f.exists() for f in fs):
        res = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
        res[["Origin", "s", "t", "h", "actual", "pred"]].to_parquet(C.BACKTEST_DIR / f"preds_gt_{n}.parquet", index=False)
