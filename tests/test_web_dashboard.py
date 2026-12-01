import datetime as dt
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pandas as pd
import pytest

SKILL = Path(__file__).resolve().parents[1] / ".claude" / "skills" / "etf-signal-scanner"
sys.path.insert(0, str(SKILL / "scripts"))
import scan  # noqa: E402
import web_dashboard as web  # noqa: E402

ET = web.ET
NOW = dt.datetime(2026, 12, 1, 11, 0, tzinfo=ET)


@pytest.fixture
def state(tmp_path, monkeypatch):
    for name, f in [("DASHBOARD_FILE", "dashboard.json"), ("CONTROL_FILE", "control.json"),
                    ("POSITIONS_FILE", "positions.json"), ("ACCOUNT_FILE", "account.json"),
                    ("FEED_FILE", "alert_feed.jsonl")]:
        monkeypatch.setattr(web, name, tmp_path / f)
    return tmp_path


def write(path: Path, data) -> None:
    path.write_text(json.dumps(data))


def test_scanner_status():
    fresh = (NOW - dt.timedelta(seconds=30)).isoformat()
    assert web.scanner_status({"heartbeat": fresh, "state": "idle"}, {}, NOW)["state"] == "running"
    assert web.scanner_status({"heartbeat": fresh, "state": "scanning"}, {}, NOW)["state"] == "scanning"
    assert web.scanner_status({"heartbeat": fresh, "paused": True}, {}, NOW)["state"] == "paused"
    s = web.scanner_status({"heartbeat": fresh}, {"paused": True}, NOW)
    assert s["state"] == "paused" and s["pause_requested"]
    old = (NOW - dt.timedelta(minutes=5)).isoformat()
    assert web.scanner_status({"heartbeat": old, "state": "idle"}, {}, NOW)["state"] == "stopped"
    assert web.scanner_status({"heartbeat": old, "state": "scanning"}, {}, NOW)["state"] == "scanning"
    assert web.scanner_status({}, {}, NOW)["state"] == "stopped"
    s = web.scanner_status({"heartbeat": fresh, "scan_now_handled": "a"}, {"scan_now": "b"}, NOW)
    assert s["scan_requested"]


def test_position_rows_and_kpis():
    saved = [{"id": "webull-SOXL", "ticker": "SOXL", "entry": 30.0, "shares": 100, "source": "webull"},
             {"id": "m1", "ticker": "UGL", "entry": 40.0, "shares": None},
             {"junk": True}]
    priced = [{"id": "webull-SOXL", "price": 33.0, "change_pct": 10.0, "pnl": 300.0, "lean": "with"}]
    rows = web.position_rows(saved, priced)
    assert [r["ticker"] for r in rows] == ["SOXL", "UGL"]
    assert rows[0]["market_value"] == 3300.0 and rows[0]["cost_value"] == 3000.0 and rows[0]["lean"] == "with"
    assert rows[1]["price"] is None and rows[1]["market_value"] is None
    k = web.kpis({"setups": [{}], "signal_count": 1, "alert_count": 3, "tickers_scanned": 20}, rows,
                 {"account_value": 50000.0, "cash": 1000.0})
    assert k["open_pnl"] == 300.0 and k["invested"] == 3300.0 and k["positions"] == 2
    assert (k["setups"], k["signals"], k["watches"], k["tickers"]) == (1, 1, 2, 20)
    assert k["account_value"] == 50000.0 and k["day_change_pct"] is None


def test_apply_action():
    assert web.apply_action("pause", {"tickers": ["SPY"]}, NOW) == {"tickers": ["SPY"], "paused": True}
    assert web.apply_action("resume", {"paused": True}, NOW) == {"paused": False}
    got = web.apply_action("scan_now", {"paused": True}, NOW)
    assert got["paused"] is False and got["scan_now"] == NOW.isoformat(timespec="seconds")
    with pytest.raises(ValueError):
        web.apply_action("buy", {}, NOW)


def test_build_state_never_sends_account_id(state):
    write(state / "dashboard.json", {"heartbeat": NOW.isoformat(), "state": "idle",
                                     "last_scan": {"rows": [{"ticker": "SPY"}], "setups": [], "timeframes": ["1h"]}})
    write(state / "account.json", {"account_value": 1000.0, "account": "...1234", "history": [["2026-11-30T10:00:00-05:00", 990.0], "bad"]})
    (state / "alert_feed.jsonl").write_text(json.dumps({"at": "x", "kind": "Signal", "headline": "h", "image": "C:/a.png"}) + "\nnot json\n")
    got = web.build_state(NOW)
    assert got["status"]["state"] == "running" and got["rows"] == [{"ticker": "SPY"}]
    assert "1234" not in json.dumps(got)
    assert got["account"]["history"] == [["2026-11-30T10:00:00-05:00", 990.0]]
    assert got["kpis"]["day_change_pct"] == pytest.approx(1000 / 990 * 100 - 100)
    assert got["feed"] == [{"at": "x", "kind": "Signal", "ticker": None, "headline": "h", "text": None, "posted": None}]


def test_build_state_with_no_files(state):
    got = web.build_state(NOW)
    assert got["status"]["state"] == "stopped" and got["rows"] == [] and got["positions"] == []


@pytest.fixture
def server(state, monkeypatch):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), web.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def _req(url, data=None, headers=None):
    req = urllib.request.Request(url, data=data, headers=headers or {}, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_server_pages_and_control(server, state):
    code, body = _req(server + "/")
    assert code == 200 and b"ETF Scanner" in body
    code, body = _req(server + "/api/state")
    assert code == 200 and "status" in json.loads(body)
    assert _req(server + "/api/state", headers={"Host": "evil.example"})[0] == 403
    payload = json.dumps({"action": "pause"}).encode()
    assert _req(server + "/api/control", payload)[0] == 403              # no custom header: refused
    assert _req(server + "/api/control", payload, {"X-ETF-Scanner": "1"})[0] == 200
    assert json.loads((state / "control.json").read_text())["paused"] is True
    bad = json.dumps({"action": "sell"}).encode()
    assert _req(server + "/api/control", bad, {"X-ETF-Scanner": "1"})[0] == 400


def test_spark_series_prefers_1h():
    idx = pd.date_range("2026-11-30 09:30", periods=150, freq="h", tz=ET)
    f1 = pd.DataFrame({"close": [float(i) for i in range(150)]}, index=idx)
    f4 = pd.DataFrame({"close": [1.0, 2.0, 3.0]}, index=idx[:3])
    got = scan.spark_series({("SPY", "4h"): f4, ("SPY", "1h"): f1, ("QQQ", "4h"): f4,
                             ("IWM", "1h"): f1.iloc[:1]}, ["1h", "4h"])
    assert got["SPY"]["tf"] == "1h" and len(got["SPY"]["c"]) == scan.SPARK_BARS and got["SPY"]["c"][-1] == 149.0
    assert got["SPY"]["t"][-1] == int(idx[-1].timestamp())
    assert got["QQQ"] == {"tf": "4h", "t": [int(t.timestamp()) for t in idx[:3]], "c": [1.0, 2.0, 3.0]}
    assert "IWM" not in got                    # one bar is not a chart


def test_scan_summary_carries_sparks_and_setups():
    res = {"bull": {"level": None, "met": 1, "enabled": 4}, "bear": {"level": None, "met": 2, "enabled": 4}}
    sc = {"scanned_at": NOW.isoformat(), "timeframes": ["1h"], "tickers_scanned": 1, "errors": [], "alerts": [],
          "results": [{"ticker": "XLE", "name": "Energy", "price": 90.0, "timeframes": {"1h": res}}],
          "sparks": {"XLE": {"tf": "1h", "t": [1, 2], "c": [1.0, 2.0]}},
          "setups": [{"ticker": "XLE", "name": "Energy", "new": True,
                      "setup": {"bar": "b", "met": 3, "confirmations": ["red_candle"]}, "plan": {"entry": 90.0}}]}
    out = scan.scan_summary(sc)
    assert out["rows"][0]["spark"] == {"tf": "1h", "t": [1, 2], "c": [1.0, 2.0]}
    assert out["setups"] == [{"ticker": "XLE", "name": "Energy", "new": True, "bar": "b", "met": 3,
                              "confirmations": ["red_candle"], "plan": {"entry": 90.0}}]
