import sys
from pathlib import Path
import pandas as pd
CACHE = Path(__file__).resolve().parent / "gt_cache"
n = sys.argv[1]
fs = sorted(CACHE.glob(f"{n}@*_imp.csv"))
d = pd.concat([pd.read_csv(f, index_col=0).iloc[:, 0].rename(f.stem.split("@")[1]) for f in fs], axis=1)
d = d / d.sum()
d["mean"] = d.mean(1)
pd.set_option("display.max_rows", 200)
print(d.sort_values("mean", ascending=False).round(4).to_string())
