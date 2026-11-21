import warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 200)
from celeris.panel import get_panel
p = get_panel()
Yu = np.nan_to_num(p.Yu[:, :p.T_end + 1]); Y = np.nan_to_num(p.Y[:, :p.T_end + 1])
months = np.array(p.months[:p.T_end + 1])
print("spike/cap share: sum(Yu-Y)/sum(Yu) =", round((Yu - Y).sum() / Yu.sum(), 4))
yrs = p.year_num[:p.T_end + 1]
for y in range(2019, 2027):
    c = yrs == y
    print(y, "Yu-Y share", round((Yu[:, c] - Y[:, c]).sum() / Yu[:, c].sum(), 4))
pt = p.att.Powertrain_Application.values
df = pd.DataFrame(Yu.T, index=months)
fam = pd.Series(p.family)
tot = pd.DataFrame({f: Yu[fam.values == f].sum(0) for f in sorted(fam.unique())}, index=months)
for k in ["EV", "ICE", "Universal"]:
    tot["PT_" + k] = Yu[pt == k].sum(0)
tot["ALL"] = Yu.sum(0)
mac = p.macro.iloc[:p.T_end + 1]
yr = tot.groupby(months.astype(str).astype(object).__array__().astype(str).astype("U4") if False else [m[:4] for m in months]).sum()
print((yr / yr.shift(1)).round(3).T)
# rolling 12m sum yoy by month (from 2021)
r12 = tot.rolling(12).sum()
g = (r12 / r12.shift(12)).iloc[24:]
print(g.iloc[::3].round(3).to_string())
print(mac.iloc[::3].round(1).to_string())
print("future macro:")
print(p.macro.iloc[p.T_end - 2:].round(1).to_string())
