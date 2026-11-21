import time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lightgbm as lgb
from celeris.panel import get_panel, CATS
from celeris.models.ei_features import FeatureBuilder, training_set
from celeris.models import gbm
p = get_panel()
fb = FeatureBuilder(p)
T = p.mpos["2025-03"]
t0 = time.time()
X, y, w, meta = training_set(fb, gbm.train_origins(T, 2), max_target=T)
print("train set", X.shape, f"{time.time()-t0:.0f}s", X.memory_usage().sum() / 1e6, "MB")
print(X.dtypes.value_counts())
t0 = time.time()
params = dict(gbm.PARAMS); params["num_threads"] = 2
ds = lgb.Dataset(X, np.clip(y, 0, 20), weight=w, categorical_feature=[c for c in CATS if c in X.columns], free_raw_data=False)
ds.construct()
print("ds construct", f"{time.time()-t0:.0f}s")
t0 = time.time()
mdl = lgb.train(params, ds, num_boost_round=100)
print("100 rounds", f"{time.time()-t0:.0f}s")
