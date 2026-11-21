#!/usr/bin/env python3
"""Astra component forecasts at forecast origins, members of the stacked recipe (vendored solution 'Astra', see ../README.md).

    python external/astra/run_origins.py --raw data/raw --work outputs/external/astra --out part.parquet \
        --names DynamicFactors Lab_Mixed ML --origins 2021-03 2021-09 ... --final
    python external/astra/run_origins.py --raw data/raw --work outputs/external/astra --prepare     (clean once, no forecasts)

Every origin reuses the kit's own code path unchanged: production.vint rebuilds the warehouse as known at the origin
(clean.py --through <origin> --as-of <first day of the next month>), race.fit forecasts the next 19 months from it.
Output columns: Origin, Date, h, SKU_ID, Region and one continuous (unrounded) column per requested specification.
'--final' adds the forecast for the test rows from the last history month (race.LAST).
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

for _k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ[_k] = "1"                  # as in the kit's run.py: deterministic single-thread numerics
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pandas as pd  # noqa: E402


def prepare(raw: Path, work: Path) -> None:
    """Clean the seven raw files once (history.csv.gz, master.csv, macro.csv, ... in `work`)."""
    work.mkdir(parents=True, exist_ok=True)
    if (work / "history.csv.gz").exists() and (work / "master.csv").exists() and (work / "macro.csv").exists():
        return
    subprocess.run([sys.executable, "-P", str(HERE / "clean.py"), "--input", str(raw), "--out", str(work)], check=True,
                   stdout=subprocess.DEVNULL)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True, help="folder for the kit's cleaned inputs")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--names", nargs="*", default=["DynamicFactors", "Lab_Mixed"])
    ap.add_argument("--origins", nargs="*", default=[])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--prepare", action="store_true", help="only clean the raw files")
    args = ap.parse_args()
    raw, work = args.raw.resolve(), args.work.resolve()
    prepare(raw, work)
    if args.prepare:
        return
    from production import global_input, roster, vint
    from race import KEY, LAST, fit

    t0 = time.time()
    hist, test, master, macro, events = global_input(raw, work)
    frames = []
    for o in args.origins:
        h, fm, fx = vint(raw, o)
        f, _ = roster(hist, fm, o)
        assert h.Date.max() <= o and f.Date.min() > o, "vintage / roster window violated"
        v = fit(h, f, fm, fx, events, o, args.names, diag=False).reset_index(drop=True)
        origin = o
        frames.append((origin, v))
        print(f"astra origin {o}: {len(v):,} rows {time.time() - t0:.0f}s", flush=True)
    if args.final:
        v = fit(hist, test, master, macro, events, LAST, args.names, diag=False).reset_index(drop=True)
        assert v[KEY].reset_index(drop=True).equals(test[KEY].reset_index(drop=True)), "final rows differ from test.csv"
        frames.append((LAST, v))
        print(f"astra final {LAST}: {len(v):,} rows {time.time() - t0:.0f}s", flush=True)
    out = []
    for origin, v in frames:
        hz = (pd.PeriodIndex(v.Date, freq="M").asi8 - pd.Period(origin, "M").ordinal).astype("int64")
        assert hz.min() >= 1 and hz.max() <= 19, "horizon outside 1..19"
        d = pd.DataFrame({"Origin": origin, "Date": v.Date.astype(str).to_numpy(), "h": hz,
                          "SKU_ID": v.SKU_ID.astype(str).to_numpy(), "Region": v.Region.astype(str).to_numpy()})
        for n in args.names:
            d[n] = v[n].to_numpy(float)
        out.append(d)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(out, ignore_index=True).to_parquet(args.out, index=False)
    print(f"astra done in {time.time() - t0:.0f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
