import warnings, time; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.models.ei_features2 import FeatureBuilder2, EXTRA
p = get_panel()
fb = FeatureBuilder2(p)
T = p.mpos["2025-03"]
t0 = time.time()
X, s, t, sc = fb.build(T, np.arange(p.S), range(1, 20))
print(X.shape, time.time() - t0)
print(X[EXTRA].describe().T.round(3))
