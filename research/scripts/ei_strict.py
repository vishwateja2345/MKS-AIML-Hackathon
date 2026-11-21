"""Compare nesting schemes (lofo / fwd / strict) for a member set."""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.models import ei_blend as B
pd.set_option("display.width", 250)
p = get_panel()
members = sys.argv[1].split(",")
hows = sys.argv[2].split(",") if len(sys.argv) > 2 else ["all"]
prior_name = sys.argv[3] if len(sys.argv) > 3 else members[0]
df = B.library(members, p)
prior = {m: (1.0 if m == prior_name else 0.0) for m in members}
rows = []
for how in hows:
    for scheme in ["lofo", "fwd", "strict"]:
        f, ws = B.nested(df, members, how=how, scheme=scheme, shrink=0.5 if how != "all" else 0.0, prior=prior, return_weights=True)
        rows.append(B.report(df, f.values, f"{scheme}:{how}"))
        print(scheme, how, {o: {k: round(float(v), 3) for k, v in w["__global__"].items() if v > 0} for o, w in ws.items()})
print(pd.DataFrame(rows).set_index("name").round(4).to_string())
