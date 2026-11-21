"""Web control tower tests: the data pack reconciles with the pipeline outputs, the offline build is self-contained and,
when Chrome and Playwright are available, every view renders under several filter states without console errors.

Run:  python -m pytest tests/test_web.py -q
"""
from __future__ import annotations

import json
import re
import socketserver
import threading

import numpy as np
import pandas as pd
import pytest

from celeris import config as C
from celeris import web, webdata

needs = pytest.mark.skipif(not (C.FORECAST_DIR / "forecast_detail.parquet").exists(), reason="run the pipeline first")
dist = pytest.mark.skipif(not (web.DIST / "index.html").exists(), reason="web/dist is not built")


@pytest.fixture(scope="module")
def pack():
    data, blob, _ = webdata.build()
    return data, blob


def arr(pack, name):
    data, blob = pack
    d = data["arrays"][name]
    return blob[d["off"]:d["off"] + int(np.prod(d["shape"]))].reshape(d["shape"])


@needs
def test_forecast_total_matches_the_summary(pack):
    s = json.loads((C.FORECAST_DIR / "forecast_summary.json").read_text(encoding="utf-8"))
    assert int(round(float(arr(pack, "f_p50").sum()))) == s["forecast_total_units_p50"]
    assert np.isclose(float(arr(pack, "f_rev50").sum()), s["forecast_total_revenue_p50_usd"], rtol=1e-5)


@needs
def test_history_adds_up(pack):
    h = pd.read_parquet(C.CLEAN_DIR / "demand_history.parquet", columns=["Demand_Unconstrained", "Units_Sold", "Lost_Units"])
    assert np.isclose(float(np.nansum(arr(pack, "h_dem"))), h.Demand_Unconstrained.sum(), rtol=1e-5)
    assert np.isclose(float(np.nansum(arr(pack, "h_ship"))), h.Units_Sold.sum(), rtol=1e-5)
    assert np.isclose(float(np.nansum(arr(pack, "h_lost"))), h.Lost_Units.sum(), rtol=1e-5)


@needs
def test_backtest_wape_matches_the_metrics_file(pack):
    m = pd.read_csv(C.BACKTEST_DIR / "backtest_metrics.csv")
    a, f, n = arr(pack, "b_act"), arr(pack, "b_final"), arr(pack, "b_naive")
    ok = ~np.isnan(a) & ~np.isnan(f)
    for name, x in (("final", f), ("naive_seasonal", n)):
        ref = float(m[(m.Level == "Overall") & (m.Method == name)].WAPE.iloc[0])
        assert abs(np.abs(a[ok] - x[ok]).sum() / a[ok].sum() - ref) < 1e-6, name


@needs
def test_ranges_are_ordered_and_calibrated_bands_bracket_the_median(pack):
    p10, p50, p90 = arr(pack, "f_p10"), arr(pack, "f_p50"), arr(pack, "f_p90")
    assert (p10 <= p50).all() and (p50 <= p90).all()
    for level in pack[0]["bands"].values():
        for lo, hi in level.values():
            assert all(x <= 1 + 1e-9 for x in lo) and all(x >= 1 - 1e-9 for x in hi)


@needs
def test_tables_match_their_sources(pack):
    d = pack[0]
    n = d["series"]["n"]
    assert all(len(v) == n for k, v in d["series"].items() if isinstance(v, list))
    assert d["anomalies"]["n"] == len(pd.read_csv(C.ANOMALY_DIR / "anomaly_register.csv"))
    assert d["dq"]["n"] == len(pd.read_csv(C.DQ_DIR / "dq_issues.csv"))
    assert d["exceptions"]["n"] == len(pd.read_csv(C.FORECAST_DIR / "exceptions.csv"))
    assert len(d["meta"]["months"]) == d["meta"]["nHist"] + d["meta"]["nFc"] == 113
    for k in ("family", "region", "sku"):
        assert max(d["series"][k]) < len(d["dims"][k])


@needs
@dist
def test_offline_build_is_self_contained(tmp_path):
    out = web.build_offline(tmp_path / "control_tower.html")
    html = out.read_text(encoding="utf-8")
    assert 'id="celeris-pack"' in html and "<style>" in html and '<script type="module">' in html
    assert not re.search(r'(?:src|href)=["\']https?://', html)
    assert 'src="./assets' not in html and 'href="./assets' not in html


BAD_TEXT = re.compile(r"(?<!\()undefined|Infinity|\bNaN\b")


def _chrome(p):
    for kw in ({"channel": "chrome"}, {"channel": "msedge"}, {}):
        try:
            return p.chromium.launch(**kw)
        except Exception:
            continue
    return None


@needs
@dist
def test_every_view_renders_without_errors():
    sync = pytest.importorskip("playwright.sync_api")
    web.ensure_pack(verbose=False)
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), web.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}/"
    views = ["overview", "health", "demand", "anomalies", "stockouts", "macro", "forecast", "whatif", "procurement", "lifecycle", "exceptions", "download"]
    states = ["", "?family=Hydraulic%20Systems", "?sku=ELA-008&region=North%20America"]
    try:
        with sync.sync_playwright() as p:
            b = _chrome(p)
            if b is None:
                pytest.skip("no Chrome or Chromium available")
            pg = b.new_page(viewport={"width": 1440, "height": 900})
            errors: list[str] = []
            pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            pg.on("pageerror", lambda e: errors.append(str(e)))
            pg.goto(base, wait_until="networkidle")
            pg.wait_for_selector(".stats", timeout=60000)
            assert "2.75M" in pg.locator(".stats").inner_text()
            for st in states:
                for v in views:
                    pg.evaluate("(h) => { window.location.hash = h }", f"#/{v}{st}")
                    pg.wait_for_selector("main.page h1", timeout=20000)
                    pg.wait_for_timeout(250)
                    text = pg.locator("main.page").inner_text()
                    bad = BAD_TEXT.search(text)   # the data-quality wording "blank (undefined)" is real text, a bare undefined is a bug
                    assert not bad, f"{v}{st}: {bad.group(0)}"
            b.close()
            assert not errors, errors[:5]
    finally:
        srv.shutdown()
