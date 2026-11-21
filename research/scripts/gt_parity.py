# With step-2 training origins T-1, T-3, ... does the (h, target calendar month) combination of the forecast
# origin ever appear in training? Count, for T = 2025-03, which (h, month) pairs are covered.
import numpy as np
from celeris.panel import get_panel
p = get_panel()
for o in ["2025-03", "2026-10"]:
    T = p.mpos[o]
    for off, name in [(0, "T-1,T-3.."), (1, "T-2,T-4..")]:
        tr = list(range(T - 1 - off, 13, -2))
        seen = {(t2 - To, p.month_num[t2]) for To in tr for t2 in range(To + 1, min(To + 20, T + 1))}
        need = {(h, p.month_num[T + h] if T + h < p.M else ((p.month_num[T] + h - 1) % 12) + 1) for h in range(1, 20)}
        print(o, name, "pairs needed", len(need), "covered", len(need & seen), "month_T values in training", sorted({p.month_num[x] for x in tr}))
