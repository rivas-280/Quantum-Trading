import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SKILL = Path(__file__).resolve().parents[1] / ".claude" / "skills" / "etf-signal-scanner"
sys.path.insert(0, str(SKILL / "scripts"))
import scan  # noqa: E402

ET = scan.ET


@pytest.fixture
def cfg():
    return scan.load_config(SKILL / "config.yaml")


# ---------------------------------------------------------------- indicators

def test_rsi_extremes():
    up = pd.Series(np.arange(1, 60, dtype=float))
    assert scan.rsi(up, 14).iloc[-1] == 100.0
    down = pd.Series(np.arange(60, 1, -1, dtype=float))
    assert scan.rsi(down, 14).iloc[-1] == 0.0
    flat = pd.Series(np.full(40, 5.0))
    assert scan.rsi(flat, 14).iloc[-1] == 50.0
    assert scan.rsi(up, 14).iloc[:14].isna().all()  # warm-up


def test_bollinger_constant_series_has_zero_width():
    lo, mid, up = scan.bollinger(pd.Series(np.full(30, 10.0)), 20, 2)
    assert lo.iloc[-1] == mid.iloc[-1] == up.iloc[-1] == 10.0


# ---------------------------------------------------------------- MACD cross logic

RULES = {"converging_bars": 2, "lookahead_bars": 2, "max_bars_since_cross": 1}


def hist(*vals):
    return pd.Series(vals, dtype=float)


def test_macd_bull_approaching():
    st = scan.macd_cross_state(hist(-0.9, -0.6, -0.3, -0.1), "bull", RULES)
    assert st["met"] and st["state"] == "approaching" and st["bars_to_cross"] == 0.5


def test_macd_bull_approaching_too_slowly():
    st = scan.macd_cross_state(hist(-1.0, -0.95, -0.9, -0.85), "bull", RULES)
    assert st["state"] == "approaching" and not st["met"]


def test_macd_bull_just_crossed_and_too_old():
    assert scan.macd_cross_state(hist(-0.5, -0.4, -0.2, 0.1), "bull", RULES)["state"] == "crossed"
    assert scan.macd_cross_state(hist(-0.5, -0.4, -0.2, 0.1, 0.2), "bull", RULES)["met"]
    old = scan.macd_cross_state(hist(-0.5, -0.4, -0.2, 0.1, 0.2, 0.3), "bull", RULES)
    assert not old["met"] and old["state"] == "already_crossed"


def test_macd_bull_diverging():
    st = scan.macd_cross_state(hist(0.0, -0.1, -0.2, -0.3), "bull", RULES)
    assert not st["met"] and st["state"] == "diverging"


def test_macd_bear_is_mirror():
    st = scan.macd_cross_state(hist(0.9, 0.6, 0.3, 0.1), "bear", RULES)
    assert st["met"] and st["state"] == "approaching"
    assert not scan.macd_cross_state(hist(0.9, 0.6, 0.3, 0.1), "bull", RULES)["met"]


# ---------------------------------------------------------------- rule evaluation

def frame(n=10, **cols):
    base = {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
            "rsi7": 50.0, "rsi14": 50.0, "stoch_k": 50.0, "stoch_d": 50.0,
            "macd_hist": 0.5, "bb_lower": 95.0, "bb_upper": 105.0}
    df = pd.DataFrame({k: np.full(n, v, dtype=float) for k, v in base.items()})
    for k, v in cols.items():
        df.loc[df.index[-len(v):], k] = v
    return df


def test_full_bull_signal(cfg):
    df = frame(rsi7=[25, 28], rsi14=[29, 29.5], stoch_k=[5, 12], stoch_d=[10, 15],
               macd_hist=[-0.9, -0.6, -0.3, -0.1], low=[99.0, 94.0])
    ev = scan.evaluate_direction(df, "bull", cfg)
    assert ev["level"] == "SIGNAL" and ev["met"] == 4
    assert scan.evaluate_direction(df, "bear", cfg)["level"] is None


def test_watch_when_band_not_pierced(cfg):
    df = frame(rsi7=[25], rsi14=[29], stoch_k=[5], stoch_d=[10],
               macd_hist=[-0.9, -0.6, -0.3, -0.1])
    ev = scan.evaluate_direction(df, "bull", cfg)
    assert ev["level"] == "WATCH" and ev["conditions"]["bollinger"] is False


def test_rsi_require_all_vs_any(cfg):
    df = frame(rsi7=[20], rsi14=[40])
    assert scan.evaluate_direction(df, "bull", cfg)["conditions"]["rsi"] is False
    cfg["rules"]["rsi"]["require"] = "any"
    assert scan.evaluate_direction(df, "bull", cfg)["conditions"]["rsi"] is True


def test_window_bars_limits_lookback(cfg):
    df = frame(rsi7=[20, 50, 50, 50], rsi14=[20, 50, 50, 50])  # extreme 4 bars ago
    assert scan.evaluate_direction(df, "bull", cfg)["conditions"]["rsi"] is False
    cfg["rules"]["window_bars"] = 4
    assert scan.evaluate_direction(df, "bull", cfg)["conditions"]["rsi"] is True


def test_full_bear_signal_and_band_modes(cfg):
    df = frame(rsi7=[80], rsi14=[75], stoch_k=[95], stoch_d=[90],
               macd_hist=[0.9, 0.6, 0.3, 0.1], high=[106.0])
    assert scan.evaluate_direction(df, "bear", cfg)["level"] == "SIGNAL"
    cfg["rules"]["bollinger"]["mode"] = "close"   # high pierced but close inside
    assert scan.evaluate_direction(df, "bear", cfg)["conditions"]["bollinger"] is False


def test_disabled_condition_lowers_requirement(cfg):
    cfg["rules"]["bollinger"]["enabled"] = False
    df = frame(rsi7=[25], rsi14=[29], stoch_k=[5], stoch_d=[10],
               macd_hist=[-0.9, -0.6, -0.3, -0.1])
    ev = scan.evaluate_direction(df, "bull", cfg)
    assert ev["enabled"] == 3 and ev["level"] == "SIGNAL"


# ---------------------------------------------------------------- bars / timeframes

def ts(h, m, day=5):
    return pd.Timestamp(dt.datetime(2026, 11, day, h, m, tzinfo=ET))


def test_bar_end_and_forming_bar():
    assert scan.bar_end(ts(10, 30), "1h") == ts(11, 30)
    assert scan.bar_end(ts(15, 30), "1h") == ts(16, 0)       # last 1h bar is 30 min
    assert scan.bar_end(ts(13, 30), "4h") == ts(16, 0)
    assert scan.bar_end(ts(9, 30), "1d") == ts(16, 0)
    df = pd.DataFrame({"close": [1.0, 2.0]}, index=pd.DatetimeIndex([ts(10, 0), ts(10, 15)]))
    assert len(scan.drop_forming_bar(df, "15m", ts(10, 20).to_pydatetime())) == 1
    assert len(scan.drop_forming_bar(df, "15m", ts(10, 30).to_pydatetime())) == 2


def hourly_day(day=5):
    idx = pd.DatetimeIndex([ts(h, 30, day) for h in range(9, 16)])   # 09:30 ... 15:30
    vals = np.arange(1, 8, dtype=float)
    return pd.DataFrame({"open": vals, "high": vals + 0.5, "low": vals - 0.5,
                         "close": vals + 0.25, "volume": 10.0}, index=idx)


def test_resample_session_anchors_to_open():
    h = hourly_day()
    two = scan.resample_session(h, 120)
    assert [t.strftime("%H:%M") for t in two.index] == ["09:30", "11:30", "13:30", "15:30"]
    four = scan.resample_session(h, 240)
    assert [t.strftime("%H:%M") for t in four.index] == ["09:30", "13:30"]
    first = four.iloc[0]
    assert (first.open, first.high, first.low, first.close, first.volume) == (1.0, 4.5, 0.5, 4.25, 40.0)
    day = scan.resample_session(pd.concat([h, hourly_day(6)]), 1440)
    assert len(day) == 2 and day.iloc[0].close == 7.25


def test_configured_timeframes(cfg):
    assert scan.configured_timeframes(cfg["data"]) == ["1h", "2h", "4h", "1d"]
    assert scan.configured_timeframes({"timeframes": "1h, 1d"}) == ["1h", "1d"]
    with pytest.raises(SystemExit):
        scan.configured_timeframes({"timeframes": ["7h"]})


# ---------------------------------------------------------------- universe

def test_leveraged_and_inverse_labels(cfg):
    t = {x["ticker"]: x for x in scan.build_targets(cfg, None)}
    assert t["SOXX"]["trade_bull"] == [{"ticker": "SOXL", "leverage": 3.0, "type": "leveraged"}]
    assert t["SOXX"]["trade_bear"] == [{"ticker": "SOXS", "leverage": -3.0, "type": "inverse leveraged"}]
    assert [scan.describe_etf(e) for e in t["SPY"]["trade_bear"]] == [
        "SPXS (3x inverse leveraged)", "SPXU (3x inverse leveraged)", "SDS (2x inverse leveraged)"]
    assert scan.describe_etf(t["XLE"]["trade_bull"][0]) == "ERX (2x leveraged)"
    assert "SOXL" not in t
    # every fund in the universe has a leverage multiple
    assert all(e["leverage"] for x in t.values() for e in x["trade_bull"] + x["trade_bear"])


def test_leveraged_scan_mode_and_list_form(cfg):
    cfg["scan_targets"] = "both"
    t = {x["ticker"]: x for x in scan.build_targets(cfg, None)}
    # bearish read on a bull fund -> inverse funds; bullish read on an inverse fund -> itself
    assert [e["ticker"] for e in t["SOXL"]["trade_bear"]] == ["SOXS"]
    assert [e["ticker"] for e in t["SOXS"]["trade_bull"]] == ["SOXS"]
    assert scan._etfs(["ABC"], True) == [{"ticker": "ABC", "leverage": None, "type": "inverse leveraged"}]
    only = scan.build_targets(cfg, {"QQQ", "ZZZZ"})
    assert {x["ticker"] for x in only} == {"QQQ", "ZZZZ"}


def test_market_hours():
    assert scan.market_is_open(dt.datetime(2026, 11, 5, 10, 0, tzinfo=ET))      # Thu
    assert not scan.market_is_open(dt.datetime(2026, 11, 5, 8, 0, tzinfo=ET))
    assert not scan.market_is_open(dt.datetime(2026, 11, 7, 11, 0, tzinfo=ET))  # Sat


def test_loop_aligns_to_interval():
    now = dt.datetime(2026, 11, 5, 10, 7, 0, tzinfo=ET)
    assert scan.seconds_until_next_run(now, 15, True, 20) == 8 * 60 + 20
    just_after = dt.datetime(2026, 11, 5, 10, 15, 5, tzinfo=ET)
    assert scan.seconds_until_next_run(just_after, 15, True, 20) == 15


# ---------------------------------------------------------------- alerts, state, Slack

def tf_result(level=None, met=0):
    ev = {"level": level, "met": met, "enabled": 4,
          "conditions": {"rsi": met > 0, "stochrsi": met > 1, "macd": met > 2, "bollinger": met > 3},
          "details": {"macd": {"met": met > 2, "state": "approaching", "bars_to_cross": 1.2}}}
    none = {"level": None, "met": 0, "enabled": 4, "details": {},
            "conditions": {"rsi": False, "stochrsi": False, "macd": False, "bollinger": False}}
    return {"last_bar": "2026-11-05T13:30:00-05:00", "live": True, "price": 212.34,
            "indicators": {"rsi7": 22.1, "rsi14": 27.5, "stoch_k": 8.2, "stoch_d": 11.0,
                           "bb_lower": 211.8, "bb_upper": 220.0},
            "bull": ev, "bear": none}


def scan_with(levels: dict, ticker="SOXX"):
    res = {"ticker": ticker, "name": "Semiconductors", "price": 212.34,
           "trade_bull": [{"ticker": "SOXL", "leverage": 3.0, "type": "leveraged"}],
           "trade_bear": [{"ticker": "SOXS", "leverage": -3.0, "type": "inverse leveraged"}],
           "timeframes": {tf: tf_result(*lv) for tf, lv in levels.items()}}
    return {"timeframes": list(levels), "results": [res]}


def run_state(cfg, levels, minute):
    s = scan_with(levels)
    scan.apply_state(s, cfg, True, dt.datetime(2026, 11, 5, 10, minute, tzinfo=ET))
    return s


def test_state_new_ongoing_upgrade_and_cooldown(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(scan, "STATE_FILE", tmp_path / "state.json")
    quiet, watch, sig = (None, 0), ("WATCH", 3), ("SIGNAL", 4)
    s = run_state(cfg, {"1h": sig, "2h": quiet, "4h": watch, "1d": quiet}, 0)
    a = s["alerts"][0]
    assert a["level"] == "SIGNAL" and a["new"] and sorted(a["new_triggers"]) == ["1h", "4h"]
    assert set(a["timeframes"]) == {"1h", "2h", "4h", "1d"}           # all timeframes shown
    s = run_state(cfg, {"1h": sig, "2h": quiet, "4h": watch, "1d": quiet}, 15)
    assert not s["alerts"][0]["new"]                                     # ongoing
    s = run_state(cfg, {"1h": sig, "2h": quiet, "4h": sig, "1d": quiet}, 30)
    assert s["alerts"][0]["new_triggers"] == ["4h"]                      # WATCH -> SIGNAL upgrade
    s = run_state(cfg, {"1h": quiet, "2h": quiet, "4h": sig, "1d": quiet}, 45)
    assert s["cleared"] == []                                            # 1h cooling down
    s = run_state(cfg, {"1h": sig, "2h": quiet, "4h": sig, "1d": quiet}, 50)
    assert not s["alerts"][0]["new"]                                     # flicker, not new
    run_state(cfg, {"1h": quiet, "2h": quiet, "4h": quiet, "1d": quiet}, 51)
    s = scan_with({"1h": quiet, "2h": quiet, "4h": quiet, "1d": quiet})
    scan.apply_state(s, cfg, True, dt.datetime(2026, 11, 5, 12, 0, tzinfo=ET))
    assert s["cleared"] == ["SOXX:bull:1h", "SOXX:bull:4h"]


def test_notification_shows_all_timeframes_and_labels(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(scan, "STATE_FILE", tmp_path / "state.json")
    s = run_state(cfg, {"1h": ("WATCH", 3), "2h": (None, 1), "4h": (None, 0), "1d": (None, 0)}, 0)
    assert scan.build_notification(s, cfg) is None                       # WATCH not in levels
    s = run_state(cfg, {"1h": ("WATCH", 3), "2h": ("SIGNAL", 4), "4h": (None, 0), "1d": (None, 0)}, 15)
    note = scan.build_notification(s, cfg)
    assert note["channel_id"] == "C0CF5LJJTTP" and note["count"] == 1
    msg = note["messages"][0]
    assert "BULLISH SIGNAL: SOXX" in msg and "triggered on 1h, 2h (new)" in msg
    assert "Leveraged: **SOXL (3x leveraged)**" in msg
    for tf in ("| 1h ★ |", "| 2h ★ |", "| 4h |", "| 1d |", "▲ upside"):
        assert tf in msg
    assert "13:30 live" in msg
    s = run_state(cfg, {"1h": ("WATCH", 3), "2h": ("SIGNAL", 4), "4h": (None, 0), "1d": (None, 0)}, 30)
    assert scan.build_notification(s, cfg) is None                       # already posted
    cfg["slack"]["enabled"] = False
    assert scan.build_notification(s, cfg) is None


# ---------------------------------------------------------------- end to end (offline)

def test_end_to_end_csv(tmp_path, cfg, monkeypatch, capsys):
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2026-06-01", periods=110)
    idx = pd.DatetimeIndex([pd.Timestamp(f"{d.date()} 09:30", tz=ET) + pd.Timedelta(minutes=15 * k)
                            for d in days for k in range(26)])
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.003, len(idx))))
    df = pd.DataFrame({"datetime": idx, "open": close, "high": close * 1.002,
                       "low": close * 0.998, "close": close, "volume": 1000})
    df.to_csv(tmp_path / "SPY.csv", index=False)

    cfg["data"].update(source="csv", csv_dir=str(tmp_path))
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(json.dumps(cfg))  # JSON is valid YAML
    monkeypatch.setattr(scan, "STATE_FILE", tmp_path / "state.json")

    assert scan.main(["--config", str(cfg_path), "--tickers", "SPY", "--force", "--json", "--all"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["tickers_scanned"] == 1 and not out["errors"]
    res = out["results"][0]
    assert list(res["timeframes"]) == ["1h", "2h", "4h", "1d"]
    assert res["timeframes"]["4h"]["bars"] == 2 * 110 and res["timeframes"]["1d"]["bars"] == 110
    assert [e["ticker"] for e in res["trade_bull"]] == ["SPXL", "UPRO", "SSO"]
    assert all(0 <= r["indicators"]["rsi7"] <= 100 for r in res["timeframes"].values())
    assert res["setup"]["timeframe"] == "4h" and res["setup"]["bar"].endswith(("13:30:00-04:00", "13:30:00-05:00",
                                                                             "09:30:00-04:00", "09:30:00-05:00"))

    assert scan.main(["--config", str(cfg_path), "--tickers", "SPY", "--force", "--all"]) == 0
    assert "ETF Signal Scan" in capsys.readouterr().out


def test_unadjusted_split_is_rejected():
    idx = pd.date_range("2026-10-01", periods=30, freq="D", tz=ET)
    close = np.r_[np.full(27, 150.0), [450.0, 455.0, 150.0]]
    bars = pd.DataFrame({"close": close}, index=idx)
    with pytest.raises(RuntimeError, match="unadjusted split"):
        scan.check_price_jumps(bars, 0.4)
    scan.check_price_jumps(bars.iloc[:27], 0.4)        # clean data passes
    scan.check_price_jumps(bars, 0)                    # disabled


def test_current_candle_only_by_default(cfg):
    assert cfg["rules"]["window_bars"] == 1
    # oversold and pierced the band one candle ago, but not on the current candle
    df = frame(rsi7=[25, 45], rsi14=[29, 50], stoch_k=[5, 40], stoch_d=[10, 40],
               macd_hist=[-0.9, -0.6, -0.3, -0.1], low=[94.0, 99.0])
    ev = scan.evaluate_direction(df, "bull", cfg)
    assert ev["conditions"] == {"rsi": False, "stochrsi": False, "macd": True, "bollinger": False}
    assert ev["level"] is None


def test_low_readings_lean_upside_high_readings_lean_downside(cfg):
    low = frame(rsi7=[20], rsi14=[25], stoch_k=[5], stoch_d=[8], low=[94.0])
    high = frame(rsi7=[80], rsi14=[75], stoch_k=[95], stoch_d=[92], high=[106.0])
    for df, side in ((low, "upside"), (high, "downside")):
        res = {"bull": scan.evaluate_direction(df, "bull", cfg),
               "bear": scan.evaluate_direction(df, "bear", cfg)}
        assert scan.lean(res)["side"] == side
    assert scan._lean_text({"lean": {"side": "upside", "bull_met": 3, "bear_met": 0, "enabled": 4}}) == "▲ upside 3/4"


# ---------------------------------------------------------------- extended hours

def test_extended_hours_session_and_gate(cfg):
    assert scan.market_is_open(dt.datetime(2026, 11, 5, 6, 0, tzinfo=ET), extended=True)
    assert scan.market_is_open(dt.datetime(2026, 11, 5, 19, 30, tzinfo=ET), extended=True)
    assert not scan.market_is_open(dt.datetime(2026, 11, 5, 19, 30, tzinfo=ET))
    assert not scan.market_is_open(dt.datetime(2026, 11, 5, 21, 0, tzinfo=ET), extended=True)
    cfg["data"]["include_prepost"] = True
    assert scan.session_hours(cfg["data"]) == (scan.EXT_OPEN, scan.EXT_CLOSE)
    assert scan.timeframe_plan("4h", cfg["data"]) == ("15m", 240, True)
    assert scan.timeframe_plan("1h", cfg["data"]) == ("15m", 60, True)
    assert scan.timeframe_plan("1d", cfg["data"]) == ("1d", 1440, False)
    cfg["data"]["include_prepost"] = False
    assert scan.timeframe_plan("1h", cfg["data"]) == ("60m", 60, False)


def test_extended_hours_candles_align_to_4am():
    idx = pd.date_range("2026-11-05 04:00", "2026-11-05 19:45", freq="15min", tz=ET)
    v = np.arange(len(idx), dtype=float)
    df = pd.DataFrame({"open": v, "high": v + 1, "low": v - 1, "close": v + 0.5, "volume": 1.0}, index=idx)
    four = scan.resample_session(df, 240, scan.EXT_OPEN)
    assert [t.strftime("%H:%M") for t in four.index] == ["04:00", "08:00", "12:00", "16:00"]
    one = scan.resample_session(df, 60, scan.EXT_OPEN)
    assert one.index[5].strftime("%H:%M") == "09:00" and one.iloc[5].volume == 4  # 09:00-10:00 incl. the open
    assert scan.bar_end(ts(16, 0), "4h", scan.EXT_CLOSE) == ts(20, 0)
    assert scan.bar_end(ts(9, 30), "1d", scan.EXT_CLOSE) == ts(16, 0)          # daily stays regular-session
    assert scan._bar_label({"timeframe": "1h", "last_bar": "2026-11-05T17:00:00-05:00"}) == "17:00 after-hrs"
    assert scan._bar_label({"timeframe": "1h", "last_bar": "2026-11-05T07:00:00-05:00", "live": True}) == "07:00 pre-mkt live"
    assert scan._bar_label({"timeframe": "4h", "last_bar": "2026-11-05T08:00:00-05:00"}) == "08:00"


# ---------------------------------------------------------------- running status / stop messages

def test_next_session_start():
    thu_night = dt.datetime(2026, 11, 5, 20, 10, tzinfo=ET)
    assert scan.next_session_start(thu_night, True) == dt.datetime(2026, 11, 6, 4, 0, tzinfo=ET)
    fri_night = dt.datetime(2026, 11, 6, 20, 10, tzinfo=ET)
    assert scan.next_session_start(fri_night, True) == dt.datetime(2026, 11, 9, 4, 0, tzinfo=ET)
    early = dt.datetime(2026, 11, 5, 3, 0, tzinfo=ET)
    assert scan.next_session_start(early, False) == dt.datetime(2026, 11, 5, 9, 30, tzinfo=ET)
    wed_before_thanksgiving = dt.datetime(2026, 11, 25, 20, 10, tzinfo=ET)
    assert scan.next_session_start(wed_before_thanksgiving, True) == dt.datetime(2026, 11, 27, 4, 0, tzinfo=ET)


@pytest.mark.parametrize("year, expected", [
    # NYSE's published schedules
    (2026, ["01-01", "01-19", "02-16", "04-03", "05-25", "06-19", "07-03", "09-07", "11-26", "12-25"]),
    (2027, ["01-01", "01-18", "02-15", "03-26", "05-31", "06-18", "07-05", "09-06", "11-25", "12-24"]),
    (2028, ["01-17", "02-21", "04-14", "05-29", "06-19", "07-04", "09-04", "11-23", "12-25"]),  # Sat Jan 1 not moved
])
def test_market_holidays(year, expected):
    assert sorted(d.strftime("%m-%d") for d in scan.market_holidays(year)) == expected


def test_market_closed_on_holidays():
    thanksgiving = dt.datetime(2026, 11, 26, 11, 0, tzinfo=ET)
    assert not scan.market_is_open(thanksgiving)
    assert not scan.market_is_open(thanksgiving, extended=True)
    assert scan.market_is_open(dt.datetime(2026, 11, 27, 11, 0, tzinfo=ET))


def test_state_file_with_unknown_level(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(scan, "STATE_FILE", tmp_path / "last_scan.json")
    (tmp_path / "last_scan.json").write_text(json.dumps(
        {"active": {"SOXX:bull:1h": {"level": "OLD", "last_seen": "2026-11-05T10:00:00-05:00"}}}))
    res = {"bull": {"level": "SIGNAL", "met": 4, "enabled": 4, "conditions": {}, "details": {}},
           "bear": {"level": None, "met": 0, "enabled": 4, "conditions": {}, "details": {}},
           "indicators": {}, "last_bar": "2026-11-05T10:00:00-05:00"}
    s = {"results": [{"ticker": "SOXX", "name": "Semis", "price": 1.0, "trade_bull": [], "trade_bear": [],
                      "timeframes": {"1h": res}}]}
    scan.apply_state(s, cfg, True, dt.datetime(2026, 11, 5, 10, 15, tzinfo=ET))
    assert s["alerts"][0]["new"] is True


def fake_scan(scanned, failed):
    return {"scanned_at": "2026-11-05T19:46:00-05:00", "tickers_scanned": scanned,
            "errors": [{"ticker": f"T{i}", "error": "HTTPError: 429"} for i in range(failed)]
                      + [{"ticker": "SOXX", "timeframe": "1d", "error": "split"}]}


def test_status_stop_outage_and_recovery(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(scan, "STATUS_FILE", tmp_path / "status.json")
    def t(h, m):
        return dt.datetime(2026, 11, 6, h, m, tzinfo=ET)   # Friday

    assert scan.update_status(t(19, 46), cfg, fake_scan(30, 0)) == []          # running, healthy
    out = scan.update_status(t(19, 46), cfg, fake_scan(5, 25))
    assert len(out) == 1 and "isn't getting market data" in out[0] and "25 of 30" in out[0]
    assert scan.update_status(t(19, 46), cfg, fake_scan(5, 25)) == []          # outage posted once
    back = scan.update_status(t(19, 46), cfg, fake_scan(30, 0))
    assert len(back) == 1 and "data is back" in back[0]
    stop = scan.update_status(t(20, 16), cfg, None)
    assert len(stop) == 1 and "stopped for the day" in stop[0]
    assert "Last scan 19:46 ET" in stop[0] and "Mon Nov 09 04:00" in stop[0]
    assert scan.update_status(t(20, 31), cfg, None) == []                      # only the first skip
    cfg["slack"]["status_messages"] = False
    scan.update_status(t(20, 46), cfg, fake_scan(30, 0))
    assert scan.update_status(t(21, 1), cfg, None) == []                       # disabled
    assert json.loads((tmp_path / "status.json").read_text())["running"] is False


def test_closed_scan_returns_stop_notice(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(scan, "STATUS_FILE", tmp_path / "status.json")
    (tmp_path / "status.json").write_text(json.dumps({"running": True, "last_scan": "2026-11-05T19:46:00-05:00"}))
    monkeypatch.setattr(scan, "market_is_open", lambda now, extended=False: False)
    args = type("A", (), {"force": False, "no_state": False, "tickers": None})()
    out = scan.scan_once(cfg, args)
    assert out["status"] == "market_closed"
    assert out["notify"]["channel_id"] == "C0CF5LJJTTP" and out["notify"]["status_count"] == 1
    assert scan.scan_once(cfg, args)["notify"] is None                          # already announced
    args.force = True                                                           # forced runs don't track
    (tmp_path / "status.json").write_text(json.dumps({"running": True}))
    monkeypatch.setattr(scan, "run_scan", lambda c, o, n: {"scanned_at": "x", "tickers_scanned": 0,
                                                           "errors": [], "results": [], "timeframes": []})
    monkeypatch.setattr(scan, "STATE_FILE", tmp_path / "state.json")
    scan.scan_once(cfg, args)
    assert json.loads((tmp_path / "status.json").read_text()) == {"running": True}


# ---------------------------------------------------------------- direct Slack posting (standalone / Windows)

def test_to_slack_mrkdwn_converts_bold_and_tables():
    md = "**New BULLISH SIGNAL: XLK** · $1\nLeveraged: **TECL (3x leveraged)**\n\n| TF | Status |\n|---|---|\n| 1h ★ | SIGNAL 4/4 |\n| 1d | - 2/4 |\n\n_note_"
    out = scan.to_slack_mrkdwn(md)
    assert out.startswith("*New BULLISH SIGNAL: XLK* · $1\nLeveraged: *TECL (3x leveraged)*")
    assert "```\nTF    Status\n1h ★  SIGNAL 4/4\n1d    - 2/4\n```" in out
    assert "**" not in out and "|" not in out and out.endswith("_note_")


class FakeResp:
    def __init__(self, code=200, text="ok"):
        self.status_code, self.text = code, text


def test_post_to_slack_and_deliver(monkeypatch, tmp_path, capsys):
    import requests
    sent = []
    monkeypatch.setattr(requests, "post", lambda url, json, timeout: sent.append((url, json["text"])) or FakeResp())
    assert scan.post_to_slack(["**hi**", "two"], "https://hooks.slack.com/x") == []
    assert sent == [("https://hooks.slack.com/x", "*hi*"), ("https://hooks.slack.com/x", "two")]
    monkeypatch.setattr(requests, "post", lambda url, json, timeout: FakeResp(404, "no_service"))
    assert scan.post_to_slack(["x"], "u") == ["HTTP 404: no_service"]

    # deliver: needs --post-slack and a URL; reads the git-ignored file or env var
    monkeypatch.setattr(scan, "WEBHOOK_FILE", tmp_path / "hook.txt")
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    s = {"notify": {"messages": ["m1"]}}
    args = type("A", (), {"post_slack": True})()
    scan.deliver(s, args)
    assert "no webhook URL" in capsys.readouterr().err and "posted" not in s
    (tmp_path / "hook.txt").write_text("https://hooks.slack.com/file\n")
    sent.clear()
    monkeypatch.setattr(requests, "post", lambda url, json, timeout: sent.append(url) or FakeResp())
    scan.deliver(s, args)
    assert sent == ["https://hooks.slack.com/file"] and s["posted"] == 1
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://hooks.slack.com/env")
    assert scan.webhook_url() == "https://hooks.slack.com/env"
    args.post_slack = False
    sent.clear()
    scan.deliver(s, args)
    assert sent == []


def test_lifecycle_and_announce(cfg, monkeypatch, tmp_path, capsys):
    import requests
    start = scan.lifecycle_message(cfg, "start", 15)
    assert "ETF scanner started" in start and "every 15 min" in start and "04:00-20:00 ET" in start
    assert "ETF scanner stopped" in scan.lifecycle_message(cfg, "stop", 15)
    cfg["slack"]["status_messages"] = False
    assert scan.lifecycle_message(cfg, "start", 15) is None
    sent = []
    monkeypatch.setattr(requests, "post", lambda url, json, timeout: sent.append(json["text"]) or FakeResp())
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://hooks.slack.com/env")
    assert scan.main(["--announce", "stop"]) == 0 and "*ETF scanner stopped*" in sent[0]
    assert scan.main(["--test-slack"]) == 0 and "ETF scanner test" in sent[1]
    monkeypatch.delenv("SLACK_WEBHOOK_URL")
    monkeypatch.setattr(scan, "WEBHOOK_FILE", tmp_path / "none.txt")
    assert scan.main(["--test-slack"]) == 2


# ---------------------------------------------------------------- backtested bearish setup

def bear_frame(**overrides):
    """30 bars with RSI/StochRSI overbought, MACD rolling over, last bar wicking above the band."""
    cols = dict(rsi7=[80.0], rsi14=[75.0], stoch_k=[95.0], stoch_d=[90.0],
                macd_hist=[0.9, 0.6, 0.3, 0.1], high=[106.0], open=[104.0], close=[103.0])
    cols.update(overrides)
    return frame(n=30, **cols)


def patched_setup(monkeypatch, df):
    monkeypatch.setattr(scan, "compute_indicators", lambda bars, ind_cfg: df)
    df.index = pd.date_range("2026-11-02 09:30", periods=len(df), freq="4h", tz=ET)


def test_setup_needs_three_conditions_and_a_confirmation(cfg, monkeypatch):
    scfg = scan.setup_config(cfg)
    df = bear_frame()
    patched_setup(monkeypatch, df)
    st = scan.evaluate_setup(df, cfg, scfg)
    assert st["triggered"] and st["met"] == 4 and st["confirmations"] == ["red_candle", "band_rejection"]

    df = bear_frame(open=[102.0], close=[103.0], high=[103.5])        # green, no band touch
    patched_setup(monkeypatch, df)
    assert not scan.evaluate_setup(df, cfg, scfg)["triggered"]

    df = bear_frame(stoch_k=[50.0], stoch_d=[50.0])                    # 3/4 + confirmation
    patched_setup(monkeypatch, df)
    st = scan.evaluate_setup(df, cfg, scfg)
    assert st["triggered"] and st["met"] == 3

    df = bear_frame(stoch_k=[50.0], stoch_d=[50.0], rsi7=[50.0], rsi14=[50.0])   # only 2/4
    patched_setup(monkeypatch, df)
    assert not scan.evaluate_setup(df, cfg, scfg)["triggered"]


def test_trade_plan_math(cfg):
    scfg = scan.setup_config(cfg)
    funds = [{"ticker": "SDS", "leverage": -2.0}, {"ticker": "SPXS", "leverage": -3.0}]
    plan = scan.trade_plan("XLE", {"close": 100.0}, funds, scfg, {"risk_per_trade_pct": 1.0, "max_position_pct": 25,
                                                                   "account_value": 50_000})
    assert plan["stop"] == 103.0 and plan["target"] == 98.4 and plan["weak"] is False
    lead = plan["legs"][0]
    assert lead["ticker"] == "SPXS"                                    # highest leverage first
    assert lead["stop_loss_pct"] == pytest.approx(0.09) and lead["target_gain_pct"] == pytest.approx(0.048)
    assert lead["position_pct"] == pytest.approx(0.01 / 0.09) and lead["position_usd"] == pytest.approx(5555.56)
    assert plan["legs"][1]["position_pct"] == pytest.approx(0.01 / 0.06)
    tiny_stop = dict(scfg, stop_pct=0.5)
    assert scan.trade_plan("XLE", {"close": 100.0}, funds, tiny_stop, {})["legs"][0]["position_pct"] == 0.25  # capped
    assert scan.trade_plan("QQQ", {"close": 1.0}, [], scfg, {})["weak"] is True


def setup_scan(bar="2026-11-05T13:30:00-05:00", triggered=True, bear_level=None):
    s = scan_with({"4h": (None, 0)}, ticker="XLE")
    res = s["results"][0]
    res["name"] = "Energy"
    res["trade_bear"] = [{"ticker": "ERY", "leverage": -2.0, "type": "inverse leveraged"}]
    if bear_level:
        res["timeframes"]["4h"]["bear"] = dict(res["timeframes"]["4h"]["bull"], level=bear_level)
        res["timeframes"]["4h"]["bull"] = dict(res["timeframes"]["4h"]["bull"], level=None, met=0)
    res["setup"] = {"triggered": triggered, "timeframe": "4h", "bar": bar, "met": 3, "enabled": 4,
                    "conditions": {"rsi": True, "stochrsi": True, "macd": False, "bollinger": True},
                    "confirmations": ["red_candle"], "close": 92.10, "high": 92.6,
                    "indicators": {"rsi7": 74.0, "rsi14": 71.0, "stoch_k": 88.0, "stoch_d": 85.0, "bb_upper": 92.5}}
    return s


def test_setup_alert_is_actionable_and_posted_once_per_bar(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(scan, "STATE_FILE", tmp_path / "state.json")
    s = setup_scan()
    scan.apply_state(s, cfg, True, dt.datetime(2026, 11, 5, 16, 0, tzinfo=ET))
    note = scan.build_notification(s, cfg)
    assert note["count"] == 1
    msg = note["messages"][0]
    for text in ("BEARISH 4h setup: XLE", "$92.10 at the Thu 13:30 bar close", "ERY (2x inverse)",
                 "near $92.10", "above $94.86 (+3.0%)", "-6.0% on ERY", "$90.63 (-1.6%)", "+3.2% on ERY",
                 "after 2 trading days", "ERY ≈ 17% of the account", "62% of these setups", "random: 51%",
                 "3/4 bearish conditions (RSI, StochRSI, upper band)", "closed red"):
        assert text in msg, text
    assert "Weak ticker" not in msg

    s = setup_scan()                                                    # same bar again: not re-posted
    scan.apply_state(s, cfg, True, dt.datetime(2026, 11, 5, 16, 15, tzinfo=ET))
    assert scan.build_notification(s, cfg) is None
    s = setup_scan(bar="2026-11-06T09:30:00-05:00")                     # next bar triggers: new
    scan.apply_state(s, cfg, True, dt.datetime(2026, 11, 6, 13, 30, tzinfo=ET))
    assert scan.build_notification(s, cfg)["count"] == 1


def test_bearish_signals_are_not_posted_unless_enabled(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(scan, "STATE_FILE", tmp_path / "state.json")
    s = setup_scan(triggered=False, bear_level="SIGNAL")
    scan.apply_state(s, cfg, True, dt.datetime(2026, 11, 5, 16, 0, tzinfo=ET))
    assert s["alerts"][0]["direction"] == "bear" and s["setups"] == []
    assert scan.build_notification(s, cfg) is None
    cfg["slack"]["post_bearish_signals"] = True
    monkeypatch.setattr(scan, "STATE_FILE", tmp_path / "state2.json")
    s = setup_scan(triggered=False, bear_level="SIGNAL")
    scan.apply_state(s, cfg, True, dt.datetime(2026, 11, 5, 16, 0, tzinfo=ET))
    assert "BEARISH SIGNAL: XLE" in scan.build_notification(s, cfg)["messages"][0]


def test_weak_ticker_warning(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(scan, "STATE_FILE", tmp_path / "state.json")
    s = setup_scan()
    s["results"][0]["ticker"] = "QQQ"
    scan.apply_state(s, cfg, True, dt.datetime(2026, 11, 5, 16, 0, tzinfo=ET))
    assert "Weak ticker" in scan.setup_message(s["setups"][0], cfg)
    s.update(scanned_at="2026-11-05T16:00:00-05:00", tickers_scanned=1, errors=[])
    assert "QQQ" in scan.format_text(s, cfg, False) and "(weak ticker)" in scan.format_text(s, cfg, False)
