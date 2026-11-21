"""Do the recipe's family-macro (shrink .5) and EV (shrink .25) multipliers stack on top of an ensemble?"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import wape
from celeris.models import ei_blend as B
from celeris.models import macro_adjust as MA
pd.set_option("display.width", 250)
p = get_panel()
members = sys.argv[1].split(",")
df = B.library(members, p)
Mm = np.ones(len(df)); Me = np.ones(len(df))
for o, idx in df.groupby("Origin").groups.items():
    T = p.mpos[o]
    s = df.loc[idx, "s"].values; h = df.loc[idx, "h"].values
    Mm[idx] = MA.multipliers(p, T, 19, shrink=1.0)[s, h - 1]
    Me[idx] = MA.ev_multipliers(p, T, 19, shrink=1.0)[s, h - 1]
lm, le = np.log(Mm), np.log(Me)
f_lofo = B.nested(df, members, "all", "lofo").values
f_fwd = B.nested(df, members, "all", "fwd", prior={m: (1.0 if m == "gbm_v2" else 0.0) for m in members}).values
rows = []
for base_name, base in [("gbm_v2", df.gbm_v2.values), ("ens_lofo", f_lofo), ("ens_fwd", f_fwd)]:
    for sm in [0.0, 0.25, 0.5]:
        for se in [0.0, 0.25, 0.5]:
            f = base * np.exp(sm * lm + se * le)
            rows.append(B.report(df, f, f"{base_name} macro{sm} ev{se}"))
print(pd.DataFrame(rows).set_index("name").round(4).to_string())
