"""Forecasts of the two vendored external solutions, members of the stacked recipe (see external/README.md).

  Fable  (external/fable)   structural order-cycle model             Structural
  Astra  (external/astra)   dynamic-factor and cadence models        DynamicFactors, Lab_Mixed

Each runs in its own subprocess (their module names would clash with this package) at the recipe's calibration origins and at
the final origin. The continuous forecasts are cached in outputs/backtest/ext_<name>.parquet next to a JSON fingerprint of the
raw files, the vendored code, the columns and the origins; a cache is reused only while that fingerprint is unchanged.
A forecast at origin o uses demand up to o only (Fable: structure.fit_structure(pn, T0); Astra: production.vint rebuilds the
warehouse as known at o). Macro paths, the events calendar, lifecycle dates and the customer / channel of the forecast window
are inputs, as they are in the real forecast (test.csv carries no customer change inside the window).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as C
from ..panel import Panel

EXT_DIR = Path(__file__).resolve().parents[2] / "external"
RAW_FILES = ["train.csv", "test.csv", "sku_master.csv", "macro_indicators.csv", "events_calendar.csv",
             "inventory_stockouts.csv"]
# name -> (solution, column in the solution's output)
COMPONENTS = {
    "fable_structural": ("fable", "Structural"),
    "astra_dynamic_factors": ("astra", "DynamicFactors"),
    "astra_cadence": ("astra", "Lab_Mixed"),
}
SOLUTION_COLUMNS = {"fable": ["Structural"], "astra": ["DynamicFactors", "Lab_Mixed"]}
ASTRA_WORKERS = 3
_CACHE: dict = {}


def _cache_path(solution: str) -> Path:
    return C.BACKTEST_DIR / f"ext_{solution}.parquet"


def _fingerprint(solution: str, origins: list[str]) -> str:
    h = hashlib.md5()
    for f in RAW_FILES:
        h.update((C.RAW_DIR / f).read_bytes().replace(b"\r\n", b"\n"))      # same hash on any line-ending checkout
    for f in sorted((EXT_DIR / solution).rglob("*.py")):
        h.update(f.read_text(encoding="utf-8").encode())          # universal newlines
    h.update(json.dumps([SOLUTION_COLUMNS[solution], sorted(origins)]).encode())
    return h.hexdigest()


def _run(cmd: list[str], log: str) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-P", *cmd], stdout=open(log, "w", encoding="utf-8"), stderr=subprocess.STDOUT)


def _wait(procs: list[tuple[subprocess.Popen, str]], what: str) -> None:
    for pr, log in procs:
        if pr.wait() != 0:
            tail = Path(log).read_text(encoding="utf-8", errors="replace")[-1500:]
            raise RuntimeError(f"{what} failed (log {log}):\n{tail}")


def ensure(origins: list[str], final_origin: str, fresh: bool = False, verbose: bool = True) -> None:
    """Compute (or reuse) the cached forecasts of both solutions at `origins` plus the final origin."""
    work = C.OUT_DIR / "external"
    work.mkdir(parents=True, exist_ok=True)
    for solution in ("fable", "astra"):
        path = _cache_path(solution)
        side = path.with_suffix(".json")
        fp = _fingerprint(solution, origins + [final_origin])
        if not fresh and path.exists() and side.exists() and json.loads(side.read_text()).get("fingerprint") == fp:
            continue
        t0 = time.time()
        if verbose:
            print(f"  external forecasts: running {solution} at {len(origins)} origins + final ...", flush=True)
        tmp = work / f"{solution}_parts"
        tmp.mkdir(parents=True, exist_ok=True)
        if solution == "fable":
            out = tmp / "part_0.parquet"
            _wait([(_run([str(EXT_DIR / "fable" / "run_origins.py"), "--raw", str(C.RAW_DIR), "--out", str(out),
                          "--origins", *origins, "--final"], str(tmp / "log_0.txt")), str(tmp / "log_0.txt"))], "fable")
            parts = [out]
        else:
            run = EXT_DIR / "astra" / "run_origins.py"
            base = [str(run), "--raw", str(C.RAW_DIR), "--work", str(work / "astra_clean")]
            subprocess.run([sys.executable, "-P", *base, "--prepare"], check=True, stdout=subprocess.DEVNULL)
            n = max(1, min(ASTRA_WORKERS, os.cpu_count() or 1))
            groups = [origins[i::n] for i in range(n)]
            procs, parts = [], []
            for i, g in enumerate(groups):
                part, log = tmp / f"part_{i}.parquet", str(tmp / f"log_{i}.txt")
                cmd = base + ["--out", str(part), "--names", *SOLUTION_COLUMNS["astra"], "--origins", *g]
                if i == 0:
                    cmd.append("--final")
                procs.append((_run(cmd, log), log))
                parts.append(part)
            _wait(procs, "astra")
        pd.concat([pd.read_parquet(f) for f in parts], ignore_index=True).to_parquet(path, index=False)
        side.write_text(json.dumps({"fingerprint": fp, "origins": origins + [final_origin],
                                    "columns": SOLUTION_COLUMNS[solution], "seconds": round(time.time() - t0)}))
        _CACHE.clear()
        if verbose:
            print(f"  external forecasts: {solution} done in {time.time() - t0:.0f}s", flush=True)


def available() -> bool:
    return all(_cache_path(s).exists() for s in ("fable", "astra"))


def component_frame(p: Panel) -> pd.DataFrame:
    """One row per (origin, series, target month) with the continuous forecast of every component (NaN where a solution has none)."""
    if id(p) in _CACHE:
        return _CACHE[id(p)]
    kmap = pd.Series(p.kpos)
    frames = []
    for solution in ("fable", "astra"):
        d = pd.read_parquet(_cache_path(solution))
        mi = pd.MultiIndex.from_frame(d[["SKU_ID", "Region"]])
        d["s"] = kmap.reindex(mi).to_numpy()
        d["t"] = d.Date.map(p.mpos).to_numpy()
        d = d[d.s.notna() & d.t.notna()].copy()
        d["s"], d["t"] = d.s.astype(int), d.t.astype(int)
        cols = {name: col for name, (sol, col) in COMPONENTS.items() if sol == solution}
        d = d.rename(columns={v: k for k, v in cols.items()})
        frames.append(d[["Origin", "s", "t"] + list(cols)])
    out = frames[0].merge(frames[1], on=["Origin", "s", "t"], how="outer")
    _CACHE[id(p)] = out
    return out


def final_matrices(p: Panel, T: int, H: int) -> dict[str, np.ndarray]:
    """[S, H] forecasts of every component from the final origin (NaN where missing)."""
    d = component_frame(p)
    d = d[d.Origin == p.months[T]]
    out = {}
    for name in COMPONENTS:
        a = np.full((p.S, H), np.nan)
        g = d[d[name].notna()]
        a[g.s.values, g.t.values - T - 1] = g[name].values
        out[name] = a
    return out
