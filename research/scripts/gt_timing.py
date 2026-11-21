import time
t0 = time.time()
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.models.features import FeatureBuilder
p = get_panel()
print("panel", round(time.time()-t0,1), "S", p.S, "M", p.M, "T_end", p.T_end)
fb = FeatureBuilder(p)
for T in [40, 62]:
    t1 = time.time(); st = fb.origin_state(T); t2 = time.time()
    ser = np.flatnonzero(p.alive_at(T, min_history=4))
    X, s, t, sc = fb.build(T, ser, range(1, 20)); t3 = time.time()
    print(T, "state", round(t2-t1,2), "build", round(t3-t2,2), X.shape, X.dtypes.value_counts().to_dict())
print(list(X.columns))
