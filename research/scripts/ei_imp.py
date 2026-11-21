"""Feature importance (gain) of the twf2 model at the last fold, to see what the pooled features contribute."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.models import ei_gbm
p = get_panel()
T = p.mpos["2025-03"]
spec = dict(ei_gbm.SPECS["twf2"]); spec["rounds"] = 200
model, cols = ei_gbm.fit(p, T, spec)
imp = pd.Series(model.feature_importance("gain"), index=cols)
imp = (imp / imp.sum()).sort_values(ascending=False)
print(imp.head(30).round(4).to_string())
from celeris.models.ei_features2 import EXTRA
print("extra share:", imp[EXTRA].sum().round(4)); print(imp[EXTRA].sort_values(ascending=False).round(4).to_string())
