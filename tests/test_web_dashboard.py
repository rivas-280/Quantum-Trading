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
                    ("FEED_FILE", "alert_feed.jsonl"), ("SETTINGS_FILE", "settings.json")]:
        monkeypatch.setattr(web, name, tmp_path / f)
    monkeypatch.setattr(web, "_universe", [{"ticker": "SPY", "name": "S&P 500"}, {"ticker": "XLE", "name": "Energy"},
                                           {"ticker": "QQQ", "name": "Nasdaq"}])
    monkeypatch.setattr(web.core, "task_state", lambda: None)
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
    assert web.apply_action("restart", {}, NOW) == {"restart": NOW.isoformat(timespec="seconds")}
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


def _post(server, path, body):
    return _req(server + path, json.dumps(body).encode(), {"X-ETF-Scanner": "1"})


def test_tickers_choice(server, state):
    code, body = _post(server, "/api/control", {"action": "tickers", "tickers": ["xle", "spy", "NOPE"]})
    assert code == 200
    assert json.loads((state / "control.json").read_text())["tickers"] == ["XLE", "SPY"]
    got = web.build_state(NOW)
    assert got["selection"] == ["SPY", "XLE"] and len(got["universe"]) == 3       # config order
    assert _post(server, "/api/control", {"action": "tickers", "tickers": ["NOPE"]})[0] == 400
    assert _post(server, "/api/control", {"action": "tickers", "tickers": None})[0] == 200
    assert json.loads((state / "control.json").read_text())["tickers"] is None
    assert web.build_state(NOW)["selection"] is None


def test_start_and_restart_when_stopped_runs_the_task(server, state, monkeypatch):
    runs = []
    monkeypatch.setattr(web.core, "run_task", lambda: runs.append(1) or (True, "SUCCESS"))
    code, body = _post(server, "/api/control", {"action": "start"})
    assert code == 200 and "Starting" in json.loads(body)["message"] and runs == [1]
    code, body = _post(server, "/api/control", {"action": "restart"})            # not running: same as Start
    assert code == 200 and runs == [1, 1]
    assert json.loads((state / "control.json").read_text())["paused"] is False


def test_restart_when_running_asks_the_scanner(server, state, monkeypatch):
    write(state / "dashboard.json", {"heartbeat": web.core.now_et().isoformat(), "state": "idle"})
    monkeypatch.setattr(web, "restart_later", lambda asked: None)
    assert _post(server, "/api/control", {"action": "restart"})[0] == 200
    assert json.loads((state / "control.json").read_text())["restart"]


def test_settings_save_clean_and_reset(server, state):
    code, body = _post(server, "/api/settings", {"values": {"pattern_alerts.no_edge": True, "slack.alert_timeframes": ["4h", "9m"],
                                                           "rules.rsi.require": "bogus", "slack.webhook": "x"}})
    assert code == 200
    saved = json.loads((state / "settings.json").read_text())
    assert saved["pattern_alerts.no_edge"] is True and saved["slack.alert_timeframes"] == ["4h"]
    assert "slack.webhook" not in saved and "rules.rsi.require" not in saved
    assert web.build_state(NOW)["settings"]["pattern_alerts.no_edge"] is True
    assert _post(server, "/api/settings", {"reset": True})[0] == 200
    assert not (state / "settings.json").exists()


def test_positions_add_and_remove(server, state):
    write(state / "positions.json", {"positions": [{"id": "webull-SOXL", "ticker": "SOXL", "entry": 30, "source": "webull"}]})
    assert _post(server, "/api/positions", {"add": {"ticker": "tqqq", "price": "$71.50", "shares": "10"}})[0] == 200
    code, body = _post(server, "/api/positions", {"add": {"ticker": "tqqq", "price": "abc"}})
    assert code == 400 and "price" in json.loads(body)["error"]
    saved = json.loads((state / "positions.json").read_text())["positions"]
    added = saved[-1]
    assert (added["ticker"], added["entry"], added["shares"]) == ("TQQQ", 71.5, 10)
    assert _post(server, "/api/positions", {"remove": "webull-SOXL"})[0] == 400       # comes from Webull
    assert _post(server, "/api/positions", {"remove": added["id"]})[0] == 200
    assert [p["ticker"] for p in json.loads((state / "positions.json").read_text())["positions"]] == ["SOXL"]


def test_check_before_buying(server, monkeypatch):
    monkeypatch.setattr(web.core, "run_check", lambda t, cfg=None: ({"verdict": "with"}, [f"{t} leans up"]))
    code, body = _post(server, "/api/check", {"ticker": "soxl"})
    assert code == 200 and json.loads(body) == {"ticker": "SOXL", "verdict": "with", "lines": ["SOXL leans up"]}
    assert _post(server, "/api/check", {"ticker": "<script>"})[0] == 400


def test_scorecard_moves_and_log(server, monkeypatch, tmp_path):
    import ma_moves
    monkeypatch.setattr(ma_moves, "STORE_FILE", tmp_path / "ma_moves.json")
    code, body = _req(server + "/api/scorecard")
    assert code == 200 and "rows" in json.loads(body)
    code, body = _req(server + "/api/moves")
    assert code == 200 and json.loads(body)["rows"] == []
    log = tmp_path / "scanner.log"
    log.write_text("one\ntwo\n")
    monkeypatch.setattr(web.core, "LOG_FILE", log)
    assert web.core.log_tail(1, log) == ["two"]
    assert _req(server + "/api/log")[0] == 200


def test_health_never_has_secrets(state):
    write(state / "dashboard.json", {"heartbeat": NOW.isoformat(), "slack_webhook": True, "heartbeat_channel": "#hb",
                                     "last_scan": {"source_error": "Webull 429", "errors": [{"ticker": "SPY", "error": "x"}]}})
    h = web.build_state(NOW)["health"]
    assert h["slack_webhook"] is True and h["source_error"] == "Webull 429" and h["errors"][0]["ticker"] == "SPY"
    assert all(not isinstance(v, str) or "hooks.slack.com" not in v for v in h.values())


def _bars(n=400, freq="h"):
    import numpy as np
    rng = np.random.default_rng(7)
    c = 100 * np.exp(np.cumsum(np.r_[np.full(n // 2, 0.002), np.full(n - n // 2, -0.002)] + rng.normal(0, 0.005, n)))
    o = np.r_[c[0], c[:-1]]
    idx = pd.date_range("2026-09-01 09:30", periods=n, freq=freq, tz=ET)
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.002, "low": np.minimum(o, c) * 0.998, "close": c,
                         "volume": rng.integers(1000, 9000, n)}, index=idx)


def test_chart_payload_has_candles_indicators_and_drawings():
    cfg = scan.load_config(SKILL / "config.yaml")
    bars = _bars()
    got = web.core.chart_payload("XLE", "1h", bars, cfg, source="webull", show=150)
    n = len(got["c"])
    assert n == 150 and got["t"][-1] == int(bars.index[-1].timestamp()) and got["c"][-1] == pytest.approx(bars["close"].iloc[-1], abs=1e-3)
    for series in (got["o"], got["h"], got["l"], got["v"], got["bb"]["u"], got["bb"]["m"], got["bb"]["l"],
                   got["stoch"]["k"], got["stoch"]["d"], got["macd"]["m"], got["macd"]["s"], got["macd"]["h"]):
        assert len(series) == n
    assert set(got["rsi"]) == {str(k) for k in cfg["indicators"]["rsi"]["lengths"]}
    assert got["verdict"]["enabled"] >= 3 and 0 <= got["verdict"]["bear_met"] <= 4
    d = got["drawings"]
    assert set(d) == {"lines", "hlines", "zones", "markers"}
    for ln in d["lines"]:                                   # clipped to the window
        assert 0 <= ln["x0"] <= ln["x1"] < n
    for m in d["markers"]:
        assert 0 <= m["i"] < n and m["dir"] in ("bull", "bear")
    json.dumps(got)                                          # NaN-free, so the browser can parse it
    assert "NaN" not in json.dumps(got)


def test_chart_endpoint(server, monkeypatch):
    cfg = scan.load_config(SKILL / "config.yaml")
    monkeypatch.setattr(web.core, "load_chart", lambda t, tf, c=None: web.core.chart_payload(t, tf, _bars(), cfg))
    code, body = _req(server + "/api/chart?ticker=xle&tf=4h")
    assert code == 200 and json.loads(body)["ticker"] == "XLE"
    assert _req(server + "/api/chart?ticker=%3Cb%3E")[0] == 400

    def down(t, tf, c=None):
        raise RuntimeError("Webull 503")
    monkeypatch.setattr(web.core, "load_chart", down)
    code, body = _req(server + "/api/chart?ticker=XLE&tf=1h")
    assert code == 502 and "Webull 503" in json.loads(body)["error"]


def test_load_chart_rejects_unknown_timeframe():
    with pytest.raises(ValueError):
        web.core.load_chart("XLE", "3h")
