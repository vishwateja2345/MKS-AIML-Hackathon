"""Fable structural model at forecast origins, one member of the stacked recipe (vendored solution 'Fable', see ../README.md).

    python external/fable/run_origins.py --raw data/raw --out outputs/backtest/ext_fable.parquet \
        --origins 2021-03 2021-09 ... --final

Output columns: Origin, Date, h, SKU_ID, Region, Structural (continuous units). A forecast at origin o reads demand up to o only
(structure.fit_structure(pn, T0) with T0 = o + 1 month); macro paths, the events calendar and lifecycle dates of the forecast window
are inputs, exactly as in the real forecast. '--final' adds the forecast at the last history month for the test window.
"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable_celeris import config as C  # noqa: E402
from fable_celeris import panel as PN  # noqa: E402
from fable_celeris import pipeline as PL  # noqa: E402
from fable_celeris import structure as ST  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="directory with the seven raw CSVs")
    ap.add_argument("--out", type=Path, required=True, help="parquet file to write")
    ap.add_argument("--origins", nargs="*", default=[], help="history end months, YYYY-MM")
    ap.add_argument("--final", action="store_true", help="also forecast from the last history month")
    args = ap.parse_args()

    t0 = time.time()
    cl = PL.stage_clean(args.raw, log=lambda *a, **k: None)
    pn = PN.build_panel(cl["train"], cl["test"], cl["master"], cl["stock"], cl["macro"], cl["events"])
    k = pn.keys
    sku, reg = k["SKU_ID"].values, k["Region"].values
    todo = [(o, C.ym_to_t(o) + 1) for o in args.origins]
    if args.final:
        todo.append((C.t_to_ym(C.T_HIST - 1), C.T_HIST))
    frames = []
    for o, T0 in todo:
        fit = ST.fit_structure(pn, T0)
        Fs = ST.forecast(pn, fit, C.H_FC)
        s, h = np.meshgrid(np.arange(pn.S), np.arange(C.H_FC), indexing="ij")
        d = pd.DataFrame({"Origin": o, "Date": [C.t_to_ym(T0 + j) for j in h.ravel()], "h": h.ravel() + 1,
                          "SKU_ID": sku[s.ravel()], "Region": reg[s.ravel()], "Structural": Fs.ravel()})
        frames.append(d[d.Structural.notna()])
        print(f"fable origin {o}: {len(frames[-1]):,} rows", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(args.out, index=False)
    print(f"fable done in {time.time() - t0:.0f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
