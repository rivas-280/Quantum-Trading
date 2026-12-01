#!/usr/bin/env python3
"""ETF Signal Scanner web dashboard: the scanner's status, last scan, 4h bearish
setups with their trade plans, your positions and account value, in a browser.

    pythonw web_dashboard.py            (the installer adds an "ETF Scanner (web)" shortcut)
    python web_dashboard.py --port 8765 --no-browser

It starts a small web server on this PC only (127.0.0.1, not reachable from
other machines) and opens the page in your browser. Like the desktop window
(dashboard.py) it only reads the scanner's files in state/ and writes
control.json for Pause / Resume / Scan now: the scanning and Slack posts stay
with the background scanner, and closing the page doesn't stop it. Starting it
again while it is already running just opens the page.

No credentials, tokens or account ids are ever sent to the page.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import socket
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from zoneinfo import ZoneInfo

SKILL_DIR = Path(__file__).resolve().parent.parent
STATE = SKILL_DIR / "state"
PAGE_FILE = SKILL_DIR / "web" / "index.html"
DASHBOARD_FILE = STATE / "dashboard.json"
CONTROL_FILE = STATE / "control.json"
POSITIONS_FILE = STATE / "positions.json"
ACCOUNT_FILE = STATE / "account.json"
FEED_FILE = STATE / "alert_feed.jsonl"
ET = ZoneInfo("America/New_York")
DEFAULT_PORT = 8765
FEED_SHOWN = 40
LOCAL_HOSTS = {"127.0.0.1", "localhost"}


# ---------------------------------------------------------------- files
def read_json(path: Path) -> dict:
    for _ in range(3):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except FileNotFoundError:
            return {}
        except (OSError, json.JSONDecodeError):
            time.sleep(0.05)                   # being replaced this instant
    return {}


def write_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2))
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:                # Windows: the scanner has it open this instant
            time.sleep(0.05)
    tmp.unlink(missing_ok=True)
    raise OSError(f"Couldn't write {path.name}")


def read_feed(limit: int = FEED_SHOWN) -> list[dict]:
    """Newest first; only the fields the page shows."""
    try:
        lines = FEED_FILE.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for line in reversed(lines):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        out.append({k: e.get(k) for k in ("at", "kind", "ticker", "headline", "text", "posted")})
        if len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------- the page's data (pure, tested)
def _time(s) -> dt.datetime | None:
    try:
        t = dt.datetime.fromisoformat(s) if s else None
    except (TypeError, ValueError):
        return None
    if t is not None and t.tzinfo is None:
        t = t.replace(tzinfo=ET)
    return t


def scanner_status(d: dict, control: dict, now: dt.datetime) -> dict:
    """running / paused / scanning / stopped, the same rules as the desktop window."""
    hb = _time(d.get("heartbeat"))
    limit = 20 * 60 if d.get("state") == "scanning" else 120
    alive = bool(hb) and d.get("state") != "stopped" and (now - hb).total_seconds() < limit
    want_paused = bool(control.get("paused"))
    if not alive:
        state = "stopped"
    elif d.get("paused") or want_paused:
        state = "paused"
    elif d.get("state") == "scanning":
        state = "scanning"
    else:
        state = "running"
    return {"state": state, "alive": alive, "heartbeat": d.get("heartbeat"), "next_check": d.get("next_check"),
            "last_check": d.get("last_check"), "last_result": d.get("last_result"), "message": d.get("message"),
            "interval_minutes": d.get("interval_minutes"), "hours": d.get("hours"),
            "pause_requested": want_paused and not d.get("paused"),
            "scan_requested": bool(control.get("scan_now")) and control.get("scan_now") != d.get("scan_now_handled")}


def position_rows(saved: list[dict], priced: list[dict]) -> list[dict]:
    """positions.json with the scanner's latest prices (dashboard.json) where it has them."""
    by_id = {r.get("id"): r for r in priced or [] if isinstance(r, dict)}
    out = []
    for p in saved:
        if not isinstance(p, dict) or not p.get("ticker"):
            continue
        r = by_id.get(p.get("id"), {})
        row = {k: p.get(k) for k in ("id", "ticker", "entry", "shares", "opened", "source")}
        row.update({k: r.get(k) for k in ("price", "change_pct", "pnl", "held", "alerted", "lean", "error")})
        try:
            shares, entry = float(p.get("shares") or 0), float(p.get("entry") or 0)
        except (TypeError, ValueError):
            shares = entry = 0.0
        price = row["price"] if isinstance(row["price"], (int, float)) else None
        row["cost_value"] = round(shares * entry, 2) if shares and entry else None
        row["market_value"] = round(shares * price, 2) if shares and price is not None else None
        out.append(row)
    return out


def kpis(scan: dict, positions: list[dict], account: dict) -> dict:
    rows = scan.get("rows") or []
    pnl = [p["pnl"] for p in positions if isinstance(p.get("pnl"), (int, float))]
    invested = [p["market_value"] for p in positions if isinstance(p.get("market_value"), (int, float))]
    history = [h for h in (account.get("history") or []) if isinstance(h, list) and len(h) == 2]
    value = account.get("account_value")
    day_change = None
    if isinstance(value, (int, float)) and history:
        today = dt.datetime.now(tz=ET).date()
        before = [v for t, v in history if (_time(t) or dt.datetime.max.replace(tzinfo=ET)).date() < today]
        if before and before[-1]:
            day_change = (value / before[-1] - 1) * 100
    return {"account_value": value if isinstance(value, (int, float)) else None,
            "cash": account.get("cash") if isinstance(account.get("cash"), (int, float)) else None,
            "day_change_pct": day_change,
            "open_pnl": round(sum(pnl), 2) if pnl else None,
            "invested": round(sum(invested), 2) if invested else None,
            "positions": len(positions),
            "setups": len(scan.get("setups") or []),
            "signals": scan.get("signal_count") or 0,
            "watches": max(0, (scan.get("alert_count") or 0) - (scan.get("signal_count") or 0)),
            "tickers": scan.get("tickers_scanned") or len(rows)}


def build_state(now: dt.datetime | None = None) -> dict:
    now = now or dt.datetime.now(tz=ET)
    d, control = read_json(DASHBOARD_FILE), read_json(CONTROL_FILE)
    scan = d.get("last_scan") or {}
    account = read_json(ACCOUNT_FILE)
    saved = [p for p in (read_json(POSITIONS_FILE).get("positions") or []) if isinstance(p, dict)]
    positions = position_rows(saved, d.get("positions") or [])
    acct = {k: account.get(k) for k in ("synced_at", "account_value", "cash", "positions", "error")}
    acct["history"] = [h for h in (account.get("history") or []) if isinstance(h, list) and len(h) == 2][-500:]
    return {
        "now": now.isoformat(timespec="seconds"),
        "status": scanner_status(d, control, now),
        "kpis": kpis(scan, positions, account),
        "scan": {k: scan.get(k) for k in ("scanned_at", "forced", "timeframes", "session", "source",
                                          "source_error", "error_count", "posted")},
        "rows": scan.get("rows") or [],
        "setups": scan.get("setups") or [],
        "lost": d.get("recent_lost") or [],
        "positions": positions,
        "positions_checked": d.get("positions_checked"),
        "account": acct,
        "outlook": d.get("outlook"),
        "feed": read_feed(),
    }


def apply_action(action: str, control: dict, now: dt.datetime) -> dict:
    """control.json after a button press. Raises ValueError for anything else."""
    stamp = now.isoformat(timespec="seconds")
    if action == "pause":
        return {**control, "paused": True}
    if action == "resume":
        return {**control, "paused": False}
    if action == "scan_now":
        return {**control, "paused": False, "scan_now": stamp}
    raise ValueError(f"unknown action {action!r}")


# ---------------------------------------------------------------- server
class Handler(BaseHTTPRequestHandler):
    server_version = "ETFScanner"

    def log_message(self, fmt, *args):         # quiet: pythonw has no console
        pass

    def _local(self) -> bool:
        """Only this PC, by its local name: blocks other sites reaching it through DNS tricks."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
        return host in LOCAL_HOSTS

    def _send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
                         "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, data) -> None:
        self._send(code, json.dumps(data, default=str).encode(), "application/json")

    def do_GET(self):
        if not self._local():
            return self._send(403, b"Forbidden", "text/plain")
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            try:
                return self._send(200, PAGE_FILE.read_bytes(), "text/html; charset=utf-8")
            except OSError:
                return self._send(500, b"web/index.html is missing", "text/plain")
        if path == "/api/state":
            return self._json(200, build_state())
        if path == "/api/ping":
            return self._json(200, {"app": "etf-scanner-web"})
        self._send(404, b"Not found", "text/plain")

    def do_POST(self):
        # the custom header can't be sent cross-site without a preflight, which this server never allows
        if not self._local() or self.headers.get("X-ETF-Scanner") != "1":
            return self._send(403, b"Forbidden", "text/plain")
        if self.path != "/api/control":
            return self._send(404, b"Not found", "text/plain")
        try:
            length = min(int(self.headers.get("Content-Length") or 0), 4096)
            action = json.loads(self.rfile.read(length) or b"{}").get("action")
            write_atomic(CONTROL_FILE, apply_action(action, read_json(CONTROL_FILE), dt.datetime.now(tz=ET)))
        except (ValueError, AttributeError) as exc:
            return self._json(400, {"error": str(exc)})
        except OSError as exc:
            return self._json(500, {"error": str(exc)})
        self._json(200, {"ok": True})


def already_running(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1) as s:
            s.sendall(b"GET /api/ping HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n")
            return b"etf-scanner-web" in s.recv(4096)
    except OSError:
        return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=int(os.environ.get("ETF_SCANNER_WEB_PORT", DEFAULT_PORT)))
    ap.add_argument("--no-browser", action="store_true", help="don't open the page")
    args = ap.parse_args(argv)
    if sys.stderr is None:                     # pythonw: no console
        sys.stderr = open(os.devnull, "w")
    url = f"http://127.0.0.1:{args.port}/"
    if already_running(args.port):
        if not args.no_browser:
            webbrowser.open(url)
        return 0
    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError as exc:
        print(f"Can't start on port {args.port}: {exc}. Try --port 8766.", file=sys.stderr)
        return 1
    print(f"ETF Scanner web dashboard: {url}  (Ctrl-C to stop)", file=sys.stderr, flush=True)
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
