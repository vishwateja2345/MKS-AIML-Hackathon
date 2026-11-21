"""Small helpers for month arithmetic on 'YYYY-MM' strings."""
from __future__ import annotations

import numpy as np
import pandas as pd

BASE_YEAR = 2019


def ym_to_idx(s) -> pd.Series | int:
    """'YYYY-MM' -> integer month index (2019-01 = 0). Works on scalars and Series."""
    if isinstance(s, str):
        return (int(s[:4]) - BASE_YEAR) * 12 + int(s[5:7]) - 1
    s = pd.Series(s).astype(str)
    return (s.str[:4].astype(int) - BASE_YEAR) * 12 + s.str[5:7].astype(int) - 1


def idx_to_ym(i):
    """Integer month index -> 'YYYY-MM'. Works on scalars and array-likes."""
    if np.isscalar(i):
        i = int(i)
        return f"{BASE_YEAR + i // 12:04d}-{i % 12 + 1:02d}"
    arr = np.asarray(i, dtype=int)
    return pd.Series([f"{BASE_YEAR + v // 12:04d}-{v % 12 + 1:02d}" for v in arr])


def ym_add(ym: str, k: int) -> str:
    return idx_to_ym(ym_to_idx(ym) + k)


def month_range(start: str, end: str) -> list[str]:
    return [idx_to_ym(i) for i in range(ym_to_idx(start), ym_to_idx(end) + 1)]
