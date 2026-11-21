"""Check that ei_post reproduces the analysis numbers on saved preds (anchor ratio over eval rows only)."""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.models import ei_blend as B, ei_post as P
p = get_panel()
members = sys.argv[1].split(",")
df = B.library(members, p)
df["ens"] = B.nested(df, members, "all", "lofo").values
rows = []
for cfg in [dict(macro=0.5, ev=1.0, anchor_w=0.2, window=48), dict(macro=0.5, ev=1.0, anchor_w=0.2, window=36),
            dict(macro=0.5, ev=0.25, anchor_w=0.0)]:
    out = np.zeros(len(df))
    for o, idx in df.groupby("Origin").groups.items():
        T = p.mpos[o]; g = df.loc[idx]
        F = np.zeros((p.S, 19)); V = np.zeros((p.S, 19), dtype=bool)
        F[g.s.values, g.h.values - 1] = g.ens.values; V[g.s.values, g.h.values - 1] = True
        G = P.apply_post(p, T, F, valid=V, **cfg)
        out[df.index.get_indexer(idx)] = G[g.s.values, g.h.values - 1]
    rows.append(B.report(df, out, str(cfg)))
print(pd.DataFrame(rows).set_index("name").round(4).to_string())
