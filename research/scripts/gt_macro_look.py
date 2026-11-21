import numpy as np, pandas as pd
from celeris.panel import get_panel
p = get_panel()
pd.set_option('display.width', 250)
m = p.macro.copy()
print(m.iloc[::3].round(2).to_string())
