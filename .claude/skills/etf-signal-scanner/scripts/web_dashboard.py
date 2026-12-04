#!/usr/bin/env python3
"""ETF Signal Scanner web dashboard: the scanner's status, last scan, 4h bearish
setups with their trade plans, your positions and account value, and your
position history with P&L per fund (state/trade_journal.json), in a browser.

    pythonw web_dashboard.py            (the installer adds an "ETF Scanner (web)" shortcut)
    python web_dashboard.py --port 8765 --no-browser

It starts a small web server on this PC only (127.0.0.1, not reachable from
other machines) and opens the page in your browser. It has the desktop window's
(dashboard.py) options too: Start / Pause / Restart / Scan now, ETFs to scan,
Settings, My positions, Check before buying, signals that ended today, 20 MA
moves, the back-test scorecard and Health. Like the desktop window it only
reads the scanner's files in state/ and writes control.json, settings.json and
positions.json: the scanning and Slack posts stay with the background scanner,
and closing the page doesn't stop it. Starting it again while it is already
running just opens the page.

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

import dashboard_core as core
import trade_journal

SKILL_DIR = Path(__file__).resolve().parent.parent
STATE = SKILL_DIR / "state"
PAGE_FILE = SKILL_DIR / "web" / "index.html"
DASHBOARD_FILE = STATE / "dashboard.json"
CONTROL_FILE = STATE / "control.json"
POSITIONS_FILE = STATE / "positions.json"
ACCOUNT_FILE = STATE / "account.json"
FEED_FILE = STATE / "alert_feed.jsonl"
SETTINGS_FILE = STATE / "settings.json"
FED_FILE = STATE / "fed_liquidity.json"
CONFIG_FILE = SKILL_DIR / "config.yaml"
ET = ZoneInfo("America/New_York")
DEFAULT_PORT = 8765
FEED_SHOWN = 40
LOCAL_HOSTS = {"127.0.0.1", "localhost"}


# ---------------------------------------------------------------- files
read_json = core.read_json
write_atomic = core.write_atomic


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


_universe: list[dict] | None = None
_task = {"at": 0.0, "state": None}


def cached_universe() -> list[dict]:
    """config.yaml's ETF list, for when the scanner hasn't handed it over yet (slow: loaded once)."""
    global _universe
    if _universe is None:
        _universe = core.load_universe(CONFIG_FILE)
    return _universe


def task_state() -> str | None:
    """The scheduled task's state, asked of Windows at most once a minute."""
    if time.time() - _task["at"] > 60:
        _task.update(at=time.time(), state=core.task_state())
    return _task["state"]


def health(d: dict, scan: dict, now: dt.datetime) -> dict:
    """The Health tab: data source, Slack, code freshness, errors (never a secret, only yes/no)."""
    started, changed = core.parse_time(d.get("started_at")), core.code_changed_at(CONFIG_FILE)
    alive = core.scanner_alive(d, now)
    edges = read_json(core.EDGES_FILE)
    return {"pid": d.get("pid"), "host": d.get("host"), "started_at": d.get("started_at"),
            "task": task_state(), "stale_code": bool(alive and started and changed and changed > started),
            "code_changed_at": changed.isoformat(timespec="seconds") if changed else None,
            "source": scan.get("source"), "requested_source": scan.get("requested_source"),
            "source_error": scan.get("source_error"),
            "slack_webhook": bool(d.get("slack_webhook")), "slack_bot": bool(d.get("slack_bot")),
            "charts": bool(d.get("charts")), "heartbeat_channel": d.get("heartbeat_channel"),
            "heartbeat_every": d.get("heartbeat_every"), "heartbeat_webhook": bool(d.get("heartbeat_webhook")),
            "heartbeat_posted": d.get("heartbeat_posted"), "heartbeat_error": d.get("heartbeat_error"),
            "errors": scan.get("errors") or [], "edges_built": edges.get("built")}


def moves(limit: int = 150) -> dict:
    """20 MA moves: how far price came back to the 20 MA after each SIGNAL."""
    import ma_moves
    store = ma_moves.load()
    a = ma_moves.summarize(store["closed"])["all"]
    rows = sorted(store["open"] + store["closed"], key=lambda m: m.get("alerted_at") or m.get("signal_bar") or "",
                  reverse=True)[:limit]
    keys = ("ticker", "direction", "timeframe", "alerted_at", "signal_bar", "entry", "ma_at_signal", "distance_pct",
            "result", "best_pct", "bars_to_hit", "bars_watched", "against_pct")
    return {"summary": a, "open": len(store["open"]), "rows": [{k: m.get(k) for k in keys} for m in rows]}


def _price_paid(text) -> float | None:
    s = str(text if text is not None else "").strip().lstrip("$").replace(",", "")
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        v = 0.0
    if not (v > 0 and v < 1e7):
        raise ValueError("Enter the price you sold at, e.g. 47.10 (or leave it empty for the latest price).")
    return v


def change_positions(body: dict, now: dt.datetime) -> dict:
    """Add, close (sold: recorded in the trade journal) or remove (a mistake: not recorded) a manual
    position. Webull ones come back at the next sync, so they can't be closed or removed here."""
    saved = [p for p in (read_json(POSITIONS_FILE).get("positions") or []) if isinstance(p, dict)]
    priced = {r.get("id"): r for r in (read_json(DASHBOARD_FILE).get("positions") or []) if isinstance(r, dict)}
    prices = {r.get("ticker"): r.get("price") for r in priced.values() if r.get("ticker")}
    if body.get("add"):
        a = body["add"]
        pos, err = core.parse_position(a.get("ticker", ""), a.get("price", ""), a.get("shares", ""), now)
        if err:
            raise ValueError(err)
        saved.append(pos)
        write_atomic(POSITIONS_FILE, {"positions": saved})
        trade_journal.record(saved, prices, now)
        return {"ok": True}
    target_id = body.get("close") or body.get("remove")
    if not target_id:
        raise ValueError("nothing to change")
    target = next((p for p in saved if p.get("id") == target_id), None)
    if target is None:
        raise ValueError("That position is no longer in the list.")
    if target.get("source") == "webull":
        raise ValueError("This one comes from your Webull account; sell or close it there.")
    saved = [p for p in saved if p is not target]
    if body.get("close"):
        exit_px = _price_paid(body.get("price"))
        write_atomic(POSITIONS_FILE, {"positions": saved})
        ticker = str(target.get("ticker") or "").upper()
        trade_journal.record(saved, prices, now, exit_prices={ticker: exit_px} if exit_px else None)
        return {"ok": True, "estimated": exit_px is None}
    write_atomic(POSITIONS_FILE, {"positions": saved})
    trade_journal.forget(str(target_id), saved)
    return {"ok": True}


def change_settings(body: dict) -> dict:
    if body.get("reset"):
        SETTINGS_FILE.unlink(missing_ok=True)
    else:
        core.save_settings({**core.current_settings(SETTINGS_FILE, CONFIG_FILE), **core.clean_settings(body.get("values"))},
                           SETTINGS_FILE, CONFIG_FILE)
    return {"ok": True, "settings": core.current_settings(SETTINGS_FILE, CONFIG_FILE)}


def start_scanner() -> tuple[bool, str]:
    ok, out = core.run_task()
    _task["at"] = 0.0
    if ok and "currently running" in out.lower():
        return False, ("Windows says the scanner task is already running but it isn't responding. "
                       "Check the log, or run windows\\install.ps1 again as Administrator.")
    return ok, "Starting the scanner… it takes about 10-20 seconds to come up." if ok else (
        f"Couldn't start the scheduled task '{core.TASK_NAME}': {out.rstrip('.')}. If it isn't installed, "
        "run windows\\install.ps1 as Administrator.")


def restart_later(asked: float) -> None:
    """After a Restart request: wait for the scanner to stop, then start the task again (like the desktop window)."""
    while time.time() - asked < 20 * 60:
        time.sleep(1)
        d = read_json(DASHBOARD_FILE)
        if (d.get("state") == "stopped" or not core.scanner_alive(d)) and core.task_state() != "Running":
            start_scanner()
            return
        if time.time() - asked > 120 and d.get("state") != "scanning":
            return                               # it didn't stop: Health shows it still running


def fed_summary(fed: dict) -> dict | None:
    """What the page shows of the Fed liquidity tracker (state/fed_liquidity.json), without the raw series."""
    if not fed:
        return None
    keep = ("checked_at", "ok_at", "errors", "latest", "net_liquidity", "regime", "next_fomc", "blackout")
    out = {k: fed.get(k) for k in keep}
    out["events"] = [{k: e.get(k) for k in ("at", "title", "detail", "impact", "kind", "source", "link")}
                     for e in (fed.get("events") or [])[:15]]
    return out


def build_state(now: dt.datetime | None = None) -> dict:
    now = now or dt.datetime.now(tz=ET)
    d, control = read_json(DASHBOARD_FILE), read_json(CONTROL_FILE)
    scan = d.get("last_scan") or {}
    universe = d.get("universe") or cached_universe()
    account = read_json(ACCOUNT_FILE)
    saved = [p for p in (read_json(POSITIONS_FILE).get("positions") or []) if isinstance(p, dict)]
    positions = position_rows(saved, d.get("positions") or [])
    acct = {k: account.get(k) for k in ("synced_at", "account_value", "cash", "positions", "error", "label")}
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
        "pnl": trade_journal.summarize(trade_journal.load()["fills"], positions, now),
        "account": acct,
        "outlook": d.get("outlook"),
        "fed": fed_summary(read_json(FED_FILE)),
        "feed": read_feed(),
        "universe": universe,
        "selection": core.chosen_tickers(control, universe),
        "settings": core.current_settings(SETTINGS_FILE, CONFIG_FILE),
        "health": health(d, scan, now),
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
    if action == "restart":
        return {**control, "restart": stamp}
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
        if path == "/api/scorecard":
            mode = core.current_settings(SETTINGS_FILE, CONFIG_FILE).get("rules.rsi.require", "lead")
            rows, built = core.scorecard_rows(mode)
            return self._json(200, {"rows": rows, "built": built})
        if path == "/api/moves":
            return self._json(200, moves())
        if path == "/api/log":
            return self._json(200, {"lines": core.log_tail(80)})
        if path == "/api/chart":
            from urllib.parse import parse_qs
            q = parse_qs(self.path.split("?", 1)[1] if "?" in self.path else "")
            ticker = (q.get("ticker") or [""])[0].strip().upper()
            tf = (q.get("tf") or ["1h"])[0].strip().lower()
            if not ticker or len(ticker) > 10 or not all(c.isalnum() or c in ".-" for c in ticker):
                return self._json(400, {"error": "Enter a ticker, e.g. SOXX."})
            try:
                return self._json(200, core.load_chart(ticker, tf, CONFIG_FILE))
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            except Exception as exc:                  # data source down, unknown ticker, ...
                return self._json(502, {"error": f"Couldn't load {ticker} {tf}: {type(exc).__name__}: {exc}"[:300]})
        if path == "/api/ping":
            return self._json(200, {"app": "etf-scanner-web"})
        self._send(404, b"Not found", "text/plain")

    def do_POST(self):
        # the custom header can't be sent cross-site without a preflight, which this server never allows
        if not self._local() or self.headers.get("X-ETF-Scanner") != "1":
            return self._send(403, b"Forbidden", "text/plain")
        try:
            length = min(int(self.headers.get("Content-Length") or 0), 16384)
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("expected a JSON object")
            now = dt.datetime.now(tz=ET)
            if self.path == "/api/control":
                return self._json(200, control(body, now))
            if self.path == "/api/settings":
                return self._json(200, change_settings(body))
            if self.path == "/api/positions":
                return self._json(200, change_positions(body, now))
            if self.path == "/api/check":
                ticker = str(body.get("ticker") or "").strip().upper()
                if not ticker or len(ticker) > 10 or not all(c.isalnum() or c in ".-" for c in ticker):
                    raise ValueError("Enter a ticker, e.g. SOXL.")
                result, lines = core.run_check(ticker, CONFIG_FILE)
                verdict = (result or {}).get("verdict")
                return self._json(200, {"ticker": ticker, "verdict": verdict, "lines": lines})
        except (ValueError, AttributeError, TypeError) as exc:
            return self._json(400, {"error": str(exc)})
        except OSError as exc:
            return self._json(500, {"error": str(exc)})
        self._send(404, b"Not found", "text/plain")


def control(body: dict, now: dt.datetime) -> dict:
    """Start / Pause / Resume / Scan now / Restart / ETFs to scan."""
    action = body.get("action")
    d, ctl = read_json(DASHBOARD_FILE), read_json(CONTROL_FILE)
    alive = core.scanner_alive(d, now)
    if action == "tickers":
        universe = d.get("universe") or cached_universe()
        picked = body.get("tickers")               # None = all of them
        if picked is not None:
            if not isinstance(picked, list):
                raise ValueError("tickers must be a list")
            known = {u["ticker"] for u in universe}
            picked = [t for t in (str(x).strip().upper() for x in picked) if t and (t in known or not known)]
            if not picked:
                raise ValueError("Tick at least one ETF.")
        write_atomic(CONTROL_FILE, {**ctl, "tickers": picked or None})
        return {"ok": True, "message": "Saved. The scanner uses this list within a few seconds."}
    if action == "start":
        write_atomic(CONTROL_FILE, {**ctl, "paused": False})
        if alive:
            return {"ok": True, "message": "Starting… the scanner resumes within a few seconds."}
        ok, msg = start_scanner()
        return {"ok": ok, "message": msg}
    if action == "restart" and not alive:
        return control({"action": "start"}, now)
    write_atomic(CONTROL_FILE, apply_action(action, ctl, now))
    if action == "restart":
        threading.Thread(target=restart_later, args=(time.time(),), daemon=True).start()
        return {"ok": True, "message": "Restarting… the scanner stops after its current step, then starts again."}
    return {"ok": True}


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
