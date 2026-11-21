#!/usr/bin/env python3
"""Look-ahead test input for the Astra runner: copy the raw folder and randomise everything that must not matter at one origin.

Multiplied by a seeded random factor in [0.3, 3] (rounded to a whole count):
  * train.csv   Units_Sold of every row whose delivery month is later than the origin (the month as the kit resolves it:
                parsed Date, else the exported Year / Month where the Date is unusable)
  * train.csv   Units_Sold of every row loaded after the vintage close (late ERP revisions of earlier months)
  * inventory_stockouts.csv   the five unit columns of every ledger row later than the origin
Macro, events, SKU master and test.csv are copied byte for byte (the kit treats them as supplied scenarios).

    python external/astra/lookahead_perturb.py --src data/raw --dst <folder> --origin 2024-03
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import clean  # noqa: E402  (the kit's own month and number parsers)

STOCK = ["Requested_Units", "Carried_In_Units", "Shipped_Units", "Backordered_Units", "Lost_Units"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--origin", default="2024-03")
    ap.add_argument("--seed", type=int, default=20240301)
    a = ap.parse_args()
    o, src, dst = a.origin, a.src, a.dst
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("*.csv")):
        shutil.copy2(f, dst / f.name)
    rng = np.random.default_rng(a.seed)

    tr = pd.read_csv(src / "train.csv", dtype=str, keep_default_na=False)
    test = pd.read_csv(src / "test.csv", dtype=str, keep_default_na=False)
    test_start = min(clean.map_month(test.Date))
    ts = pd.to_datetime(tr.Load_Timestamp, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    date = clean.map_month(tr.Date)
    year = clean.num(tr.Year).astype("Int64").astype(str)
    mon = clean.num(tr.Month).astype("Int64").astype(str).str.zfill(2)
    exported = year + "-" + mon
    invalid = date.eq("") | date.ge(test_start) | date.str[:4].lt("2000")
    eff = date.where(~invalid, exported)
    eff = eff.where(eff.str.fullmatch(r"\d{4}-\d{2}"), "")
    close = str((pd.Period(o, "M") + 1).start_time.date())
    cutoff = pd.Timestamp(close) + pd.Timedelta(days=1)
    later = (eff.gt(o) | eff.eq("")).to_numpy()
    revised = (ts.ge(cutoff) | ts.isna()).to_numpy()
    u = clean.num(tr.Units_Sold)
    # one factor per (Record_ID, Load_Timestamp): byte-identical replays must stay identical or the kit refuses to clean them
    codes, _ = pd.factorize(tr.Record_ID + "|" + tr.Load_Timestamp)
    factor = rng.uniform(0.3, 3.0, codes.max() + 1)[codes]
    hit = (later | revised) & u.notna().to_numpy()
    new = np.rint(u.to_numpy() * factor)
    tr2 = tr.copy()
    tr2.loc[hit, "Units_Sold"] = ["%d" % v for v in new[hit]]
    tr2.to_csv(dst / "train.csv", index=False, lineterminator="\n")

    lg = pd.read_csv(src / "inventory_stockouts.csv", dtype=str, keep_default_na=False)
    lmonth = clean.map_month(lg.Date)
    lat = (lmonth.gt(o) | lmonth.eq("")).to_numpy()
    lg2 = lg.copy()
    for c in STOCK:
        v = clean.num(lg[c]).to_numpy()
        f = rng.uniform(0.3, 3.0, len(lg))
        m = lat & np.isfinite(v)
        lg2.loc[m, c] = [str(int(x)) for x in np.rint(v[m] * f[m])]
    lg2.to_csv(dst / "inventory_stockouts.csv", index=False, lineterminator="\n")
    print(f"perturbed {int(hit.sum()):,} train rows and {int(lat.sum()):,} ledger rows after {o}")


if __name__ == "__main__":
    main()
