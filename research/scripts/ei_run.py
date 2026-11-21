"""Run ei_gbm variants through the backtest harness.
usage: python -P scratch/ei_run.py VARIANTS ORIGINS TAG [key=value overrides]
  VARIANTS comma list of ei_gbm.SPECS names; ORIGINS comma list or 'all'; TAG suffix ('' for none)."""
import sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
from celeris.panel import get_panel
from celeris.backtest import run_backtest
from celeris.models import ei_gbm

variants = sys.argv[1].split(",")
origins = None if sys.argv[2] == "all" else sys.argv[2].split(",")
tag = sys.argv[3] if len(sys.argv) > 3 else ""
over = {}
for kv in sys.argv[4:]:
    k, v = kv.split("=")
    over[k] = int(v) if v.isdigit() else v
p = get_panel()
for v in variants:
    t0 = time.time()
    name = f"ei_{v}{('_' + tag) if tag else ''}"
    run_backtest(ei_gbm.make_predict(v, **over), name, origins=origins, panel=p)
    print(f"done {name} {time.time() - t0:.0f}s", flush=True)
