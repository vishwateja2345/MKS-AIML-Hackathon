"""Two-part model backtest: saves ei_twopart (mean), ei_twopart_hard, ei_twopart_soft."""
import sys, time, warnings; warnings.filterwarnings("ignore")
import numpy as np
from celeris.panel import get_panel
from celeris.backtest import run_backtest
from celeris.models import ei_gbm
origins = None if len(sys.argv) < 2 or sys.argv[1] == "all" else sys.argv[1].split(",")
p = get_panel()
store = {}
t0 = time.time()
run_backtest(ei_gbm.make_predict("twopart", store=store), "ei_twopart", origins=origins, panel=p)
for mode in ["hard", "soft"]:
    run_backtest(lambda p_, T, H: store[T][mode], f"ei_twopart_{mode}", origins=origins, panel=p)
print(f"done ei_twopart {time.time() - t0:.0f}s", flush=True)
