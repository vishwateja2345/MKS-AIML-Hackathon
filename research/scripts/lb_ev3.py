"""EV deep dive: group-level actual vs GBM vs trailing level vs EV-index path, per origin and horizon bucket."""
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "scratch")
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
from lb_nested import D, EVAL, LV, p

app = p.att.Powertrain_Application.values
D = D.copy()
D["pt"] = app[D.s.values]
D["age"] = D["T"] - p.first[D.s.values]
D["hb"] = pd.cut(D.h, [0, 6, 12, 19], labels=["h1-6", "h7-12", "h13-19"])
for pt in ["EV", "ICE", "Universal"]:
    d = D[(D.pt == pt)]
    # Lexp-based structural: exp(ev) * Lexp ;  F*exp(-gg) = Lexp(group)
    g = d.groupby(["T", "hb"]).apply(lambda x: pd.Series({
        "log_A_F": np.log(x.A.sum() / x.F.sum()),
        "gg": np.average(x.gg, weights=x.F), "ev": np.average(x.ev, weights=x.F) if pt == "EV" else np.average(x.ice, weights=x.F) if pt == "ICE" else np.average(x.lm, weights=x.F),
        "young_share": (x.A[x.age < 24].sum() / x.A.sum())}))
    g["struct_err"] = g.log_A_F - (g.ev - g.gg)
    print(pt)
    print(g.round(3).unstack(1).to_string())
