import warnings; warnings.filterwarnings("ignore")
import numpy as np
from celeris.panel import get_panel
p = get_panel()
d = np.flatnonzero(p.eol_idx < 9999)
for s in d[:12]:
    print(p.keys.SKU_ID[s], p.keys.Region[s], "eol", p.months[p.eol_idx[s]] if p.eol_idx[s] < p.M else p.eol_idx[s],
          "last_hist", p.months[p.last_hist[s]] if p.last_hist[s] >= 0 else None,
          "test months", p.in_test[s].sum(), "first test", p.months[np.argmax(p.in_test[s])] if p.in_test[s].any() else None)
