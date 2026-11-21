"""One command for the whole pipeline:

    python run_pipeline.py              clean -> anomalies -> drivers -> forecast -> web data -> tests
    python run_pipeline.py --fresh      recompute every backtest (otherwise cached predictions are reused)
    python run_pipeline.py --no-tests   skip the test suite
    python run_pipeline.py --from forecast   start at a stage (clean | demand | drivers | forecast | web)

Raw files are read from data/raw/ (override with CELERIS_RAW_DIR); outputs go to outputs/
(override with CELERIS_OUT_DIR). Then start the dashboard with:

    python -m celeris.web
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTHONPATH", str(ROOT))

STAGES = ["clean", "demand", "drivers", "forecast", "web"]


def main(argv: list[str]) -> int:
    args = set(argv)
    start = STAGES[0]
    if "--from" in argv:
        start = argv[argv.index("--from") + 1]
        assert start in STAGES, f"--from must be one of {STAGES}"
    from celeris import config as C
    from celeris.data import clear_caches
    C.ensure_dirs()
    t0 = time.time()
    todo = STAGES[STAGES.index(start):]
    for name in todo:
        t = time.time()
        print(f"\n=== stage: {name} ===", flush=True)
        clear_caches()
        if name == "clean":
            from celeris import cleaning
            cleaning.run(verbose=False)
        elif name == "demand":
            from celeris import demand
            demand.run(verbose=False)
        elif name == "drivers":
            try:
                from celeris import drivers
            except ImportError as e:            # the drivers stage is optional for the forecast
                print(f"drivers stage unavailable: {e}")
            else:
                drivers.run()
        elif name == "forecast":
            from celeris import forecast
            forecast.run(fresh="--fresh" in args)
        elif name == "web":
            from celeris import webdata
            webdata.export()
        print(f"--- {name} done in {time.time() - t:.0f}s", flush=True)
    if "--no-tests" not in args:
        print("\n=== tests ===", flush=True)
        r = subprocess.run([sys.executable, "-m", "pytest", str(ROOT / "tests"), "-q", "-p", "no:cacheprovider"],
                           cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)})
        if r.returncode:
            print("tests failed")
            return r.returncode
    print(f"\nPipeline finished in {time.time() - t0:.0f}s.")
    print(f"Submission: {C.SUBMISSION_PATH}")
    print("Dashboard:  python -m celeris.web")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
