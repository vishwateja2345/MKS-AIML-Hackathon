"""Row-level stacking data for the level correction: every cached origin, eval-frame rows + features."""
import time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import eval_frame
from celeris.models import lb_gbm, lb_level as LV

FEATS = ["lm", "lm0", "ev", "ice", "gg", "ggs", "gg_ev", "gg_ice", "gg_uni", "gg_h", "gmom", "gmr", "ramp", "y12", "y24", "smr", "smr24", "sl3", "sl6", "evr", "icer", "evr_h", "ev2", "lm_h", "const"]


def build(origins, H=19, feats=FEATS, p=None):
    p = p or get_panel()
    out = []
    for T in origins:
        t0 = time.time()
        F = lb_gbm.base_forecast(p, T, H)
        Z = LV.features(p, T, H, F, which=feats)
        fr = eval_frame(p, T)
        s, h = fr.s.values, fr.h.values - 1
        d = pd.DataFrame({"T": T, "s": s, "t": fr.t.values, "h": h + 1, "A": fr.actual.values, "F": F[s, h]})
        for k in feats:
            d[k] = Z[k][s, h]
        out.append(d)
        print("  rows @", T, len(d), f"{time.time() - t0:.1f}s", flush=True)
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    t0 = time.time()
    import sys
    D = build(list(range(32, 75, 3)))
    D.to_parquet("outputs/backtest/lb_cache/stack_rows.parquet", index=False)
    print(len(D), f"{time.time() - t0:.0f}s")
