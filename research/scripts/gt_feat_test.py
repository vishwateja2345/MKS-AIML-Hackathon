import time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.models.gt_features import FeatureBuilder, EXTRA_GROUPS
from celeris.models.features import FeatureBuilder as FB0
p = get_panel()
fb = FeatureBuilder(p); fb0 = FB0(p)
T = 62
ser = np.flatnonzero(p.alive_at(T, min_history=4))
t0 = time.time(); X, s, t, sc = fb.build(T, ser, range(1, 20)); print("build", round(time.time() - t0, 2), X.shape)
X0, s0, t0_, sc0 = fb0.build(T, ser, range(1, 20))
common = [c for c in X0.columns]
diff = [c for c in common if not np.allclose(X[c].values.astype(float), X0[c].values.astype(float), equal_nan=True)]
print("base cols identical:", len(diff) == 0, diff)
xc = [c for c in X.columns if c not in X0.columns]
print("extra cols", xc)
allg = sum(EXTRA_GROUPS.values(), [])
print("missing from groups:", set(xc) - set(allg), set(allg) - set(xc))
pd.set_option("display.width", 250)
print(X[xc].describe().T.round(3))
