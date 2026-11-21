"""Fit the base GBM at the backtest origins (+ earlier pseudo-origins) and cache full [S, H] matrices."""
import sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
from celeris.panel import get_panel
from celeris import config as C
from celeris.backtest import run_backtest
from celeris.models import lb_gbm

t0 = time.time()
p = get_panel()
extra = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] else []
run_backtest(lb_gbm.predict, "lb_gbm_base", origins=C.BACKTEST_ORIGINS, panel=p)
for o in extra:
    T = p.mpos[o]
    lb_gbm.base_forecast(p, T, C.HORIZON)
    print("cached extra origin", o, f"{time.time() - t0:.0f}s", flush=True)
print(f"done {time.time() - t0:.0f}s", flush=True)
