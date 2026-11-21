import sys, time, warnings
warnings.filterwarnings("ignore")
from celeris.panel import get_panel
from celeris import config as C
from celeris.models import lb_gbm
t0 = time.time()
p = get_panel()
for o in sys.argv[1].split(","):
    lb_gbm.base_forecast(p, p.mpos[o], C.HORIZON)
    print("cached", o, f"{time.time() - t0:.0f}s", flush=True)
print("done", flush=True)
