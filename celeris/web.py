"""Serves the control tower (web/dist) with the data pack built from outputs/.

    python -m celeris.web                  export the data pack if it is missing or stale, serve on localhost, open the browser
    python -m celeris.web --port 8800 --no-open
    python -m celeris.web --offline FILE   write one self-contained HTML file (data inlined) that opens without a server
"""
from __future__ import annotations

import argparse
import base64
import gzip
import http.server
import json
import posixpath
import re
import socketserver
import threading
import urllib.parse
import webbrowser
from pathlib import Path

from . import config as C
from . import webdata

DIST = C.ROOT / "web" / "dist"
INPUTS = [C.FORECAST_DIR / "forecast_detail.parquet", C.CLEAN_DIR / "demand_history.parquet", C.BACKTEST_DIR / "backtest_predictions.parquet",
          C.ANOMALY_DIR / "anomaly_register.csv", C.DQ_DIR / "dq_issues.csv", C.DRIVERS_DIR / "macro_leadlag.csv",
          C.FORECAST_DIR / "forecast_summary.json", Path(webdata.__file__)]


def pack_is_current() -> bool:
    j = webdata.WEB_DIR / "data.json"
    if not j.exists() or not (webdata.WEB_DIR / "arrays.bin").exists():
        return False
    return all(not p.exists() or p.stat().st_mtime <= j.stat().st_mtime for p in INPUTS)


def ensure_pack(verbose: bool = True) -> None:
    if not pack_is_current():
        missing = [p.name for p in INPUTS[:-1] if not p.exists()]
        if missing:
            raise SystemExit("The pipeline outputs are missing (" + ", ".join(missing) + "). Run once: python run_pipeline.py")
        webdata.export(verbose=verbose)


class Handler(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path: str) -> str:
        rel = posixpath.normpath(urllib.parse.unquote(urllib.parse.urlparse(path).path)).lstrip("/")
        base, data = (webdata.WEB_DIR, True) if rel.startswith("data/") else (DIST, False)
        if data:
            rel = rel[len("data/"):]
        full = (base / rel).resolve()
        root = base.resolve()
        if full != root and root not in full.parents:
            return str(DIST / "index.html")
        if full.is_dir():
            full = full / "index.html"
        if not full.exists() and not data:
            full = DIST / "index.html"
        return str(full)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args) -> None:        # quiet
        pass


def serve(port: int = 8765, open_browser: bool = True) -> None:
    if not (DIST / "index.html").exists():
        raise SystemExit("web/dist is missing. Build it once with: cd web && npm install && npm run build")
    ensure_pack()
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("127.0.0.1", port), Handler) as srv:
        url = f"http://127.0.0.1:{port}/"
        print(f"Celeris Control Tower: {url}  (Ctrl+C to stop)", flush=True)
        if open_browser:
            threading.Timer(0.6, lambda: webbrowser.open(url)).start()
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            print("stopped")


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")


def build_offline(out: Path) -> Path:
    """One HTML file: scripts, styles, fonts and the data pack inlined, so it opens by double-click."""
    ensure_pack(verbose=False)
    html = (DIST / "index.html").read_text(encoding="utf-8")

    def css(m: re.Match) -> str:
        text = (DIST / m.group(1).lstrip("./")).read_text(encoding="utf-8")
        text = re.sub(r',\s*url\([^)]*\.woff\)\s*format\("woff"\)', "", text)          # woff2 is enough for every current browser

        def font(f: re.Match) -> str:
            p = DIST / "assets" / f.group(1).split("/")[-1]
            return f"url(data:font/woff2;base64,{_b64(p.read_bytes())})"
        return "<style>" + re.sub(r"url\(([^)]*\.woff2)\)", font, text) + "</style>"

    html = re.sub(r'<link rel="stylesheet"[^>]*href="([^"]+\.css)"[^>]*>', css, html)

    def js(m: re.Match) -> str:
        return '<script type="module">' + (DIST / m.group(1).lstrip("./")).read_text(encoding="utf-8").replace("</script", "<\\/script") + "</script>"

    html = re.sub(r'<script type="module"[^>]*src="([^"]+\.js)"[^>]*></script>', js, html)
    pack = json.dumps({"gz": True, "json": _b64(gzip.compress((webdata.WEB_DIR / "data.json").read_bytes(), 9)),
                       "bin": _b64(gzip.compress((webdata.WEB_DIR / "arrays.bin").read_bytes(), 9))})
    html = html.replace("</body>", f'<script id="celeris-pack" type="application/json">{pack}</script></body>', 1)
    # the pack must exist before the module runs; modules are deferred, so it is enough that it is in the document
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--export", action="store_true", help="only (re)build the data pack")
    ap.add_argument("--offline", metavar="FILE", help="write a single-file offline build and exit")
    a = ap.parse_args()
    if a.export:
        webdata.export()
    elif a.offline:
        p = build_offline(Path(a.offline))
        print(f"wrote {p} ({p.stat().st_size / 1e6:.1f} MB)")
    else:
        serve(a.port, not a.no_open)


if __name__ == "__main__":
    main()
