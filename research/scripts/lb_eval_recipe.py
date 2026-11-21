import warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.models import macro_adjust as MA
import sys
sys.path.insert(0, "scratch")
from lb_eval1 import score, BASE, ORIG, p, H
score(None, "base")
for msh in [0.0, 0.5]:
    for esh in [0.0, 0.25, 0.5, 0.75, 1.0]:
        mults = {o: MA.multipliers(p, p.mpos[o], H, shrink=msh) * MA.ev_multipliers(p, p.mpos[o], H, esh) for o in ORIG}
        score(mults, f"macro {msh} x ev {esh}")
for o in ORIG:
    print(o, "ev_beta", round(MA.ev_beta(p, p.mpos[o]), 4))
