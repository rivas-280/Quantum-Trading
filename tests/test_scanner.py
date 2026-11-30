import argparse
import datetime as dt
import json
import time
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


@pytest.fixture(autouse=True)
def offline_vix(monkeypatch):
    """The quick-short alert reads VIX; tests never hit the network for it."""
    monkeypatch.setattr(scan, "latest_vix", lambda: 15.0)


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
    cfg["slack"].update(levels=["SIGNAL"], long_requires_4h_lean=False)      # this test is about the format
    monkeypatch.setattr(scan, "STATE_FILE", tmp_path / "state.json")
    s = run_state(cfg, {"1h": ("WATCH", 3), "2h": (None, 1), "4h": (None, 0), "1d": (None, 0)}, 0)
    assert scan.build_notification(s, cfg) is None                       # WATCH not in levels
    s = run_state(cfg, {"1h": ("WATCH", 3), "2h": ("SIGNAL", 4), "4h": (None, 0), "1d": (None, 0)}, 15)
    note = scan.build_notification(s, cfg)
    assert note["channel_id"] == "C0CF5LJJTTP" and note["count"] == 1
    msg = note["messages"][0]
    lines = msg.split("\n")
    # the answer comes first: what, which chart, which fund
    assert lines[0] == ":large_green_circle: **SOXX · potential upside** · Semiconductors · $212.34"
    assert lines[1] == "**Signal on the 2h chart** (4 of 4 conditions)"
    assert lines[2] == "Fund to look at: **SOXL** (3x leveraged)"
    # then one line per timeframe, the triggered one first, closest setups next
    rows = [ln for ln in lines if ln.startswith("• ")]
    assert [ln.split("**")[1] for ln in rows] == ["2h", "1h", "4h", "1d"]
    ok, no = ":white_check_mark:", ":white_large_square:"
    assert rows[0] == (f"• **2h** {ok * 4} **SIGNAL** · RSI 28 · StochRSI 8 · "
                       "MACD about to cross up · pierced lower band")
    assert rows[1] == (f"• **1h** {ok * 3}{no} watch · RSI 28 · StochRSI 8 · "
                       "MACD about to cross up · hasn't pierced lower band")
    assert rows[2].startswith(f"• **4h** {no * 4} · RSI 28 · StochRSI 8")
    assert "|" not in msg and "```" not in scan.to_slack_mrkdwn(msg)       # no tables
    assert scan.to_slack_mrkdwn(msg).startswith(":large_green_circle: *SOXX · potential upside*")
    s = run_state(cfg, {"1h": ("WATCH", 3), "2h": ("SIGNAL", 4), "4h": (None, 0), "1d": (None, 0)}, 30)
    assert scan.build_notification(s, cfg) is None                       # already posted
    cfg["slack"]["enabled"] = False
    assert scan.build_notification(s, cfg) is None


def test_alert_message_bearish_watch_and_missing_conditions(cfg):
    def tf(level, met, cond, macd_state, macd_met):
        return {"level": level, "met": met, "enabled": 4, "conditions": cond,
                "macd": {"state": macd_state, "met": macd_met, "bars_to_cross": 1.0, "bars_since_cross": 0},
                "indicators": {"rsi7": 81.2, "rsi14": 74.6, "stoch_k": 96.4}}
    all_met = {"rsi": True, "stochrsi": True, "macd": True, "bollinger": True}
    a = {"ticker": "QQQ", "name": "Nasdaq-100", "direction": "bear", "level": "WATCH", "price": 650.0,
         "triggers": {"1h": "WATCH", "4h": "WATCH"}, "new_triggers": ["1h", "4h"],
         "trade": [{"ticker": "SQQQ", "leverage": -3.0, "type": "inverse leveraged"},
                   {"ticker": "QID", "leverage": -2.0, "type": "inverse leveraged"}],
         "timeframes": {"1h": tf("WATCH", 3, {**all_met, "rsi": False}, "crossed", True),
                        "4h": tf("WATCH", 3, {**all_met, "macd": False}, "diverging", False),
                        "1d": tf(None, 1, {"rsi": False, "stochrsi": True, "macd": False, "bollinger": False},
                                 "already_crossed", False)}}
    msg = scan.alert_message(a, cfg, ["1h", "2h", "4h", "1d"])
    assert ":red_circle: **QQQ · potential downside** · Nasdaq-100 · $650.00" in msg
    assert "**Watch on the 1h and 4h charts** (3 of 4 conditions)" in msg
    assert "Funds to look at: **SQQQ** (3x inverse leveraged), **QID** (2x inverse leveraged)" in msg
    assert "watch · RSI 75 · StochRSI 96 · MACD just crossed down · pierced upper band · RSI not high enough" in msg
    assert "watch · RSI 75 · StochRSI 96 · pierced upper band · MACD not turning yet" in msg
    assert msg.split("\n")[-4].endswith("· RSI 75 · StochRSI 96 · MACD crossed earlier")   # 1d: short, no level
    assert msg.split("\n")[-3] == "• 2h: no data this scan"                                 # said, not dropped
    a["trade"] = []
    assert "No inverse leveraged fund mapped for QQQ" in scan.alert_message(a, cfg, ["1h", "4h", "1d"])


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


def fake_scan(scanned, failed):
    return {"scanned_at": "2026-11-05T19:46:00-05:00", "tickers_scanned": scanned,
            "errors": [{"ticker": f"T{i}", "error": "HTTPError: 429"} for i in range(failed)]
                      + [{"ticker": "SOXX", "timeframe": "1d", "error": "split"}]}


def test_status_stop_outage_and_recovery(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(scan, "STATUS_FILE", tmp_path / "status.json")
    t = lambda h, m: dt.datetime(2026, 11, 6, h, m, tzinfo=ET)   # Friday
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
    sent.clear(); scan.deliver(s, args); assert sent == []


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


# ---------------------------------------------------------------- dashboard link (--loop <-> dashboard.py)

def summary_scan(cfg):
    s = scan_with({"1h": ("SIGNAL", 4), "2h": (None, 0), "4h": ("WATCH", 3), "1d": (None, 0)})
    s.update(scanned_at="2026-11-05T10:00:20-05:00", tickers_scanned=1,
             errors=[{"ticker": "XLE", "error": "HTTPError: 429"}])
    scan.apply_state(s, cfg, False, dt.datetime(2026, 11, 5, 10, 0, tzinfo=ET))
    return s


def test_scan_summary_for_dashboard(cfg):
    s = scan.scan_summary(summary_scan(cfg), forced=True)
    assert s["forced"] and s["tickers_scanned"] == 1 and s["signal_count"] == 1 and s["error_count"] == 1
    row = s["rows"][0]
    assert row["ticker"] == "SOXX" and row["trade_bull"] == ["SOXL (3x leveraged)"]
    assert row["timeframes"]["1h"]["bull"] == "SIGNAL" and row["timeframes"]["4h"]["bull_met"] == 3
    assert row["timeframes"]["2h"]["lean"] == "neutral"
    a = row["alerts"][0]
    assert a["direction"] == "bull" and a["level"] == "SIGNAL" and a["funds"] == ["SOXL (3x leveraged)"]
    json.dumps(s)                                                    # serialisable as-is


def test_control_and_atomic_write(tmp_path, monkeypatch):
    monkeypatch.setattr(scan, "CONTROL_FILE", tmp_path / "state" / "control.json")
    assert scan.read_control() == {"paused": False, "scan_now": None, "tickers": None}   # no file = running, all ETFs
    scan.write_json_atomic(scan.CONTROL_FILE, {"paused": True, "scan_now": "t1", "tickers": ["soxx", " SPY ", "SPY"]})
    assert scan.read_control() == {"paused": True, "scan_now": "t1", "tickers": ["SOXX", "SPY"]}
    assert [p.name for p in scan.CONTROL_FILE.parent.iterdir()] == ["control.json"]   # no temp left


def test_pause_resume_messages(cfg):
    assert "paused" in scan.lifecycle_message(cfg, "pause", 15)
    assert "resumed" in scan.lifecycle_message(cfg, "resume", 15) and "every 15 min" in scan.lifecycle_message(cfg, "resume", 15)
    assert "started, but paused" in scan.lifecycle_message(cfg, "start", 15, paused=True)


def loop_harness(cfg, tmp_path, monkeypatch, steps, paused_at_start=False, seen_tickers=None, start_control=None,
                 post_fails=False):
    """Run run_loop with fake scans; each time.sleep runs the next step, then Ctrl-C."""
    for name in ("CONTROL_FILE", "DASHBOARD_FILE", "STATUS_FILE", "STATE_FILE"):
        monkeypatch.setattr(scan, name, tmp_path / f"{name.lower()}.json")
    if paused_at_start:
        start_control = {"paused": True}
    if start_control:
        scan.write_json_atomic(scan.CONTROL_FILE, start_control)
    calls, posted = [], []
    def fake_scan_once(c, a):
        calls.append(a.force)
        if seen_tickers is not None:
            seen_tickers.append(getattr(a, "tickers", None))
        return summary_scan(cfg)
    monkeypatch.setattr(scan, "scan_once", fake_scan_once)
    monkeypatch.setattr(scan, "emit", lambda s, c, a: None)
    monkeypatch.setattr(scan, "webhook_url", lambda: "https://hooks.slack.com/x")
    monkeypatch.setattr(scan, "post_to_slack",
                        lambda msgs, url: posted.extend(msgs) or (["HTTP 500"] if post_fails else []))
    monkeypatch.setattr(scan, "seconds_until_next_run", lambda *a: 900)
    pending = list(steps)
    def fake_sleep(_):
        if not pending:
            raise KeyboardInterrupt
        pending.pop(0)()
    monkeypatch.setattr(scan.time, "sleep", fake_sleep)
    args = argparse.Namespace(interval=None, post_slack=True, force=False, tickers=None)
    assert scan.run_loop(cfg, args) == 0
    return calls, posted, json.loads(scan.DASHBOARD_FILE.read_text())


def test_loop_pause_scan_now_resume(cfg, tmp_path, monkeypatch):
    ctl = lambda **kw: (lambda: scan.write_json_atomic(scan.CONTROL_FILE, {**scan.read_control(), **kw}))
    calls, posted, d = loop_harness(cfg, tmp_path, monkeypatch, [
        ctl(paused=True), ctl(scan_now="t1"), ctl(paused=False)])
    assert calls == [False, True, False]        # scheduled scan, Scan now (forced), scan on resume
    kinds = [m.split("**")[1] for m in posted]
    assert kinds == ["ETF scanner started", "ETF scanner paused", "ETF scanner resumed", "ETF scanner stopped"]
    assert d["state"] == "stopped" and d["paused"] is False and d["scan_now_handled"] == "t1"
    assert d["last_result"] == "scanned" and d["last_scan"]["signal_count"] == 1
    assert d["heartbeat"] and d["next_check"] and d["slack_webhook"] is True


def test_selected_tickers(cfg):
    total = len(scan.universe_tickers(cfg))
    assert total == len(cfg["universe"]) and scan.universe_tickers(cfg)[0] == {"ticker": "SPY", "name": "S&P 500"}
    assert scan.selected_tickers(cfg, None) is None and scan.selected_tickers(cfg, []) is None
    assert scan.selected_tickers(cfg, ["soxx", "SPY", "NOPE"]) == ["SPY", "SOXX"]      # config order, unknown dropped
    assert scan.selected_tickers(cfg, ["NOPE"]) is None                                 # nothing valid -> all
    assert scan.selected_tickers(cfg, [u["ticker"] for u in scan.universe_tickers(cfg)]) is None   # everything -> all
    msg = scan.selection_message(cfg, ["SPY", "SOXX"])
    assert f"now watching 2 of {total} ETFs" in msg and "SPY, SOXX" in msg
    assert f"now watching all {total} ETFs" in scan.selection_message(cfg, None)
    cfg["slack"]["status_messages"] = False
    assert scan.selection_message(cfg, ["SPY"]) is None


def test_loop_scans_only_tickers_chosen_in_dashboard(cfg, tmp_path, monkeypatch):
    ctl = lambda **kw: (lambda: scan.write_json_atomic(scan.CONTROL_FILE, {**scan.read_control(), **kw}))
    seen = []
    calls, posted, d = loop_harness(cfg, tmp_path, monkeypatch, [
        ctl(tickers=["SOXX", "SPY"]), ctl(scan_now="t1"), ctl(tickers=None)], seen_tickers=seen)
    # scheduled scan (all) -> rescans at once with the choice -> Scan now keeps it -> back to all
    assert seen == [None, "SPY,SOXX", "SPY,SOXX", None]
    assert calls == [False, False, True, False]
    kinds = [m.split("**")[1] for m in posted]
    assert kinds == ["ETF scanner started", f"ETF scanner now watching 2 of {len(cfg['universe'])} ETFs",
                     f"ETF scanner now watching all {len(cfg['universe'])} ETFs", "ETF scanner stopped"]
    assert d["tickers"] is None and d["universe"][0]["ticker"] == "SPY"


def test_loop_starts_with_saved_choice(cfg, tmp_path, monkeypatch):
    seen = []
    calls, posted, d = loop_harness(cfg, tmp_path, monkeypatch, [], seen_tickers=seen,
                                    start_control={"tickers": ["QQQ"]})
    assert seen == ["QQQ"] and d["tickers"] == ["QQQ"]
    assert [m.split("**")[1] for m in posted] == ["ETF scanner started", "ETF scanner stopped"]   # no change, no notice


def test_loop_starts_paused_and_skips_scans(cfg, tmp_path, monkeypatch):
    calls, posted, d = loop_harness(cfg, tmp_path, monkeypatch, [], paused_at_start=True)
    assert calls == [] and "started, but paused" in posted[0]
    assert d["paused"] is True and d["last_result"] == "paused"


def test_dashboard_helpers(tmp_path, monkeypatch):
    pytest.importorskip("tkinter")
    import dashboard
    monkeypatch.setattr(dashboard, "CONTROL_FILE", tmp_path / "control.json")
    dashboard.write_control(paused=True)
    dashboard.write_control(scan_now="t1")
    assert dashboard.read_json(dashboard.CONTROL_FILE) == {"paused": True, "scan_now": "t1"}
    now = dashboard.now_et()
    assert dashboard.scanner_alive({"heartbeat": now.isoformat(), "state": "idle"})
    assert not dashboard.scanner_alive({"heartbeat": (now - dt.timedelta(minutes=5)).isoformat(), "state": "idle"})
    assert dashboard.scanner_alive({"heartbeat": (now - dt.timedelta(minutes=5)).isoformat(), "state": "scanning"})
    assert not dashboard.scanner_alive({"heartbeat": now.isoformat(), "state": "stopped"})
    assert not dashboard.scanner_alive({})
    t = {"bull": "SIGNAL", "bull_met": 4, "bear": None, "bear_met": 0, "enabled": 4, "lean": "upside"}
    assert dashboard.tf_cell(t) == "▲ SIGNAL 4/4"
    assert dashboard.tf_cell({**t, "bull": None, "bull_met": 2}) == "↑ 2/4"
    assert dashboard.tf_cell(None) == "no data"
    row = {"alerts": [{"direction": "bear", "level": "SIGNAL", "funds": ["SOXS (3x inverse leveraged)"]}]}
    assert dashboard.row_tag(row) == "bear_signal" and dashboard.look_at(row) == "Bear: SOXS (3x inverse leveraged)"


def test_dashboard_ticker_choice_helpers():
    pytest.importorskip("tkinter")
    import dashboard
    uni = [{"ticker": t, "name": t} for t in ("SPY", "QQQ", "SOXX")]
    assert dashboard.chosen_tickers({}, uni) is None
    assert dashboard.chosen_tickers({"tickers": ["soxx", "SPY", "GONE"]}, uni) == ["SPY", "SOXX"]
    assert dashboard.chosen_tickers({"tickers": ["SPY", "QQQ", "SOXX"]}, uni) is None      # everything = all
    assert dashboard.chosen_tickers({"tickers": ["QQQ"]}, []) == ["QQQ"]                   # list not known yet
    assert dashboard.pick_label(None, 30) == "ETFs to scan: all 30  ▾"
    assert dashboard.pick_label(["SPY", "QQQ"], 30) == "ETFs to scan: 2 of 30  ▾"
    assert dashboard.pick_label(None, 0) == "ETFs to scan  ▾"


def test_dashboard_ticker_picker_window(cfg, tmp_path, monkeypatch):
    tk = pytest.importorskip("tkinter")
    import dashboard
    for name in ("CONTROL_FILE", "DASHBOARD_FILE"):
        monkeypatch.setattr(dashboard, name, tmp_path / f"{name.lower()}.json")
    monkeypatch.setattr(dashboard, "task_state", lambda: None)
    uni = scan.universe_tickers(cfg)
    rows = [{"ticker": u["ticker"], "name": u["name"], "price": 100.0, "timeframes": {}, "alerts": []} for u in uni]
    scan.write_json_atomic(dashboard.DASHBOARD_FILE, {
        "heartbeat": dashboard.now_et().isoformat(), "state": "idle", "universe": uni,
        "last_scan": {"scanned_at": "2026-11-05T10:00:20-05:00", "timeframes": ["1h"], "rows": rows}})
    try:
        app = dashboard.Dashboard()
    except tk.TclError:
        pytest.skip("no display")
    try:
        app.update()
        assert app.btn_pick.cget("text") == f"ETFs to scan: all {len(uni)}  ▾"
        assert len(app.all.get_children()) == len(uni)
        app.choose_tickers()
        pick = app.picker
        assert all(v.get() for v in pick.vars.values())             # opens with the current choice (all)
        pick._set_all(False)
        assert "disabled" in pick.btn_apply.state()                 # can't apply an empty list
        for t in ("SOXX", "SPY"):
            pick.vars[t].set(True)
        pick._count()
        assert pick.count_lbl.cget("text") == f"2 of {len(uni)} selected"
        pick._apply()
        assert dashboard.read_json(dashboard.CONTROL_FILE)["tickers"] == ["SPY", "SOXX"]   # config order
        app.refresh_once()
        assert app.btn_pick.cget("text") == f"ETFs to scan: 2 of {len(uni)}  ▾"
        assert [app.all.item(i, "values")[0] for i in app.all.get_children()] == ["SOXX", "SPY"]  # table filtered at once
        app.choose_tickers()                                        # reopens showing the saved choice
        assert sorted(t for t, v in app.picker.vars.items() if v.get()) == ["SOXX", "SPY"]
        app.picker._set_all(True)
        app.picker._apply()                                         # everything ticked = back to all
        assert dashboard.read_json(dashboard.CONTROL_FILE)["tickers"] is None
        app.refresh_once()
        assert len(app.all.get_children()) == len(uni)
    finally:
        app.destroy()


# ---------------------------------------------------------------- chart window

def test_chart_axis_and_view_math():
    pytest.importorskip("tkinter")
    import chart
    assert chart.nice_ticks(0, 100, 5) == [0, 20, 40, 60, 80, 100]
    assert chart.nice_ticks(131.2, 136.9, 4) == [132, 134, 136]
    assert chart.nice_ticks(5, 5) == []
    assert chart.visible_window(500, 100, 0) == (400, 500, 100, 0)          # latest bars
    assert chart.visible_window(500, 100, 450) == (0, 100, 100, 400)        # can't pan past the start
    assert chart.visible_window(30, 100, 5) == (0, 30, 30, 0)               # fewer bars than the view
    count, offset = chart.zoom_window(500, 100, 0, 0.5, 1.0)                # zoom in at the right edge
    assert (count, offset) == (50, 0)
    count, offset = chart.zoom_window(500, 100, 0, 0.5, 0.0)                # zoom in at the left edge
    assert count == 50 and chart.visible_window(500, count, offset)[0] == 400
    assert list(chart.segments([(0, 1), (1, 2), (2, None), (3, 4), (4, 5), (5, 6)])) == [[0, 1, 1, 2], [3, 4, 4, 5, 5, 6]]
    assert chart.fmt_volume(6_760_000) == "6.76M" and chart.fmt_price(163.836) == "163.84"


def test_chart_window_draws_from_bars(cfg, monkeypatch):
    tk = pytest.importorskip("tkinter")
    import chart
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    root.withdraw()
    idx = pd.date_range("2026-10-01 09:30", periods=300, freq="h", tz=ET)
    close = pd.Series(100 + np.cumsum(np.sin(np.arange(300) / 7)), index=idx)
    bars = pd.DataFrame({"open": close.shift().fillna(100), "high": close + 1, "low": close - 1,
                         "close": close, "volume": 1000.0}, index=idx)
    data = {"ticker": "TEST", "tf": "1h", "df": scan.compute_indicators(bars, cfg["indicators"]),
            "verdict": scan.analyze(bars, cfg), "cfg": cfg, "rsi_lengths": [7, 14], "loaded": 0}
    monkeypatch.setattr(chart, "load_chart", lambda t, tf: data)
    win = chart.ChartWindow(root, "TEST", "Test ETF", tf="1h")
    win.geometry("1200x800")
    for _ in range(50):                                   # wait for the loader thread
        root.update()
        if win.data:
            break
        root.after(50)
    assert win.data is data and "Bullish" in win.verdict_lbl.cget("text")
    win.redraw()
    items = len(win.canvas.find_all())
    assert items > 500                                    # candles, bands, 3 indicator panels, axes
    win.hover = (600, 300)
    win.draw_crosshair()
    assert win.canvas.find_withtag("cross") and win.canvas.find_withtag("legend")
    win._zoom(0.5, 600)
    assert win.count == 60
    before = win.offset                                   # zooming mid-chart keeps that bar in place
    win._pan(20)
    assert win.offset == before + 20
    root.destroy()


# ---------------------------------------------------------------- Webull data source

def test_webull_response_layouts_and_times():
    import webull_source as wb
    bar = lambda t, c: {"time": t, "open": str(c), "high": str(c + 1), "low": str(c - 1), "close": str(c), "volume": "1000"}
    layouts = [
        [{"symbol": "SPY", "result": [bar("2026-11-05T15:00:00.000+0000", 10), bar("2026-11-05T14:00:00.000+0000", 9)]},
         {"symbol": "QQQ", "result": [bar(1793890800000, 20)]}],                       # epoch ms
        {"data": [{"symbol": "SPY", "bars": [bar("2026-11-05T14:00:00Z", 9), bar("2026-11-05T15:00:00Z", 10)]},
                  {"symbol": "QQQ", "bars": [bar("1793890800", 20)]}]},                 # epoch s as string
        {"SPY": [bar("2026-11-05T14:00:00Z", 9), bar("2026-11-05T15:00:00Z", 10)], "QQQ": [bar(1793890800000, 20)]},
    ]
    for body in layouts:
        got = wb.parse_bars_response(body, ["SPY", "QQQ"], daily=False)
        assert set(got) == {"SPY", "QQQ"}
        spy = got["SPY"]
        assert list(spy["close"]) == [9.0, 10.0]                            # sorted, numeric
        assert spy.index[0] == pd.Timestamp("2026-11-05 09:00", tz=ET)       # 14:00 UTC = 09:00 ET
        assert got["QQQ"].index[0] == pd.Timestamp("2026-11-05 10:00", tz=ET)
    single = wb.parse_bars_response([bar("2026-11-05T14:00:00Z", 9)], ["SPY"], daily=False)   # bare list
    assert list(single) == ["SPY"]
    daily = wb.parse_bars_response([bar("2026-11-05T00:00:00Z", 9), bar("2026-11-06T05:00:00Z", 10)], ["SPY"], daily=True)
    assert [d.date() for d in daily["SPY"].index] == [dt.date(2026, 11, 5), dt.date(2026, 11, 6)]   # calendar dates kept


def test_webull_errors_are_short_and_secret_free():
    import webull_source as wb
    class E(Exception):
        error_code, error_msg = "MARKET_DATA_NOT_SUBSCRIBED", "Insufficient permission, please subscribe to STOCK QUOTES."
    assert "subscription" in wb.describe_error(E()) and "STOCK QUOTES" in wb.describe_error(E())
    leaky = Exception("boom x-access-token: 0123456789abcdef0123456789abcdef Request:{headers...}")
    text = wb.describe_error(leaky)
    assert "0123456789abcdef" not in text and "headers" not in text
    assert "Connect Webull" in wb.describe_error(Exception("init_token status not verified error. status:PENDING"))


def test_webull_credentials(tmp_path, monkeypatch):
    import webull_source as wb
    monkeypatch.setattr(wb, "CREDENTIALS_FILE", tmp_path / "creds.yaml")
    assert not wb.configured()
    (tmp_path / "creds.yaml").write_text('app_key: ""\napp_secret: ""\nregion: us\n')
    with pytest.raises(wb.WebullError, match="missing"):
        wb.load_credentials()
    (tmp_path / "creds.yaml").write_text('app_key: "k"\napp_secret: "s"\n')
    assert wb.load_credentials() == {"app_key": "k", "app_secret": "s", "region": "us", "endpoint": "api.webull.com"}


def webull_cfg(cfg):
    cfg["data"].update(source="webull", fallback_source="csv", timeframes=["1h", "1d"])
    return cfg


def test_scan_uses_webull_candles(cfg, monkeypatch):
    cfg["multi_timeframe_short"]["enabled"] = False          # not what this test is about
    import webull_source as wb
    idx = pd.date_range("2026-10-01 09:30", periods=300, freq="h", tz=ET)
    close = pd.Series(100 + np.sin(np.arange(300) / 5), index=idx)
    bars = pd.DataFrame({"open": close, "high": close + 1, "low": close - 1, "close": close, "volume": 1.0}, index=idx)
    asked = []
    def fake_fetch(symbols, tf, count=600, prepost=False, token_wait=20):
        asked.append((tuple(symbols), tf, count, prepost))
        return {s: bars for s in symbols}
    monkeypatch.setattr(wb, "fetch_bars", fake_fetch)
    out = scan.run_scan(webull_cfg(cfg), {"SPY", "QQQ"}, dt.datetime(2026, 11, 5, 12, tzinfo=ET))
    assert out["source"] == "webull" and out["source_error"] is None and out["tickers_scanned"] == 2
    assert sorted(a[1] for a in asked) == ["1d", "1h"] and all(len(a[0]) == 2 for a in asked)   # one batch per timeframe
    assert all(a[3] is True for a in asked)                                                   # extended hours requested


def test_scan_falls_back_when_webull_fails(cfg, monkeypatch, tmp_path, capsys):
    import webull_source as wb
    def boom(*a, **k):
        raise wb.WebullError("MARKET_DATA_NOT_SUBSCRIBED: please subscribe")
    monkeypatch.setattr(wb, "fetch_bars", boom)
    seen = []
    monkeypatch.setattr(scan, "load_bars", lambda t, tfs, dc, s, pre=None: seen.append(dc["source"]) or (_ for _ in ()).throw(RuntimeError("csv missing")))
    out = scan.run_scan(webull_cfg(cfg), {"SPY"}, dt.datetime(2026, 11, 5, 12, tzinfo=ET))
    assert out["source"] == "csv" and out["requested_source"] == "webull" and "SUBSCRIBED" in out["source_error"]
    assert seen == ["csv"] and "Webull data unavailable" in capsys.readouterr().err
    cfg["data"].pop("fallback_source")
    with pytest.raises(RuntimeError, match="Webull data unavailable"):
        scan.run_scan(cfg, {"SPY"}, dt.datetime(2026, 11, 5, 12, tzinfo=ET))


def test_webull_outage_and_recovery_posted_once(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(scan, "STATUS_FILE", tmp_path / "status.json")
    t = dt.datetime(2026, 11, 6, 10, 0, tzinfo=ET)
    down = {**fake_scan(30, 0), "requested_source": "webull", "source": "yfinance", "source_error": "NOT_SUBSCRIBED"}
    up = {**fake_scan(30, 0), "requested_source": "webull", "source": "webull", "source_error": None}
    first = scan.update_status(t, cfg, down)
    assert len(first) == 1 and "Webull data unavailable" in first[0] and "yfinance" in first[0]
    assert scan.update_status(t, cfg, down) == []                     # only once
    back = scan.update_status(t, cfg, up)
    assert len(back) == 1 and "Webull data is back" in back[0]
    assert scan.update_status(t, cfg, up) == []


# ---------------------------------------------------------------- 4h-lean check before buying

def fourh_bars(last_start="2026-11-06 13:30", fall=True, n=160):
    """Regular-hours 4h candles (09:30 and 13:30 each weekday) ending in a sharp
    drop (oversold -> leans up) or a sharp rally (overbought -> leans down)."""
    days = pd.bdate_range(end=pd.Timestamp(last_start).normalize(), periods=n // 2 + 1)
    idx = pd.DatetimeIndex([pd.Timestamp(f"{d.date()} {h}", tz=ET) for d in days for h in ("09:30", "13:30")])
    idx = idx[idx <= pd.Timestamp(last_start, tz=ET)][-n:]
    rng = np.random.default_rng(1)
    close = 100 + np.cumsum(rng.normal(0, 0.4, len(idx)))
    close[-8:] += np.linspace(0, -12 if fall else 12, 8)
    return pd.DataFrame({"open": close, "high": close + 0.3, "low": close - (2.5 if fall else 0.3),
                         "close": close, "volume": 1.0}, index=idx)


def test_resolve_fund(cfg):
    soxl, soxs = scan.resolve_fund(cfg, "soxl"), scan.resolve_fund(cfg, "SOXS")
    assert (soxl["underlying"], soxl["direction"], soxl["label"]) == ("SOXX", "bull", "3x leveraged")
    assert (soxs["underlying"], soxs["direction"], soxs["label"]) == ("SOXX", "bear", "3x inverse leveraged")
    assert scan.resolve_fund(cfg, "SPY")["direction"] == "bull" and scan.resolve_fund(cfg, "SPY")["known"]
    other = scan.resolve_fund(cfg, "mrvl")
    assert other["underlying"] == "MRVL" and other["direction"] == "bull" and not other["known"]


def test_entry_check_with_and_against(cfg):
    now = dt.datetime(2026, 11, 6, 17, 0, tzinfo=ET)          # after the close: last candle is complete
    bars = fourh_bars(fall=True)
    up, down = scan.entry_check(cfg, "SOXL", now, bars), scan.entry_check(cfg, "SOXS", now, bars)
    assert up["verdict"] == "with" and down["verdict"] == "against"
    assert up["met_with"] > up["met_against"] and up["met_with"] == down["met_against"]
    assert up["forming"] is None and up["candle_start"].startswith("2026-11-06T13:30")
    assert scan.entry_check(cfg, "SOXS", now, fourh_bars(fall=False))["verdict"] == "with"
    text = scan.entry_check_text(up)
    assert text[0] == "✅ SOXL (3x leveraged, a bet that SOXX goes up): the 4h chart leans your way"
    assert text[1].startswith("Last completed 4h candle of SOXX (Fri Nov 06 13:30-16:00 ET): upside")
    assert scan.entry_check_text(down)[0].startswith("⚠️ SOXS (3x inverse leveraged, a bet that SOXX goes down)")


def test_entry_check_ignores_the_forming_candle(cfg):
    bars = fourh_bars(fall=True)
    rally = bars.iloc[[-1]].copy()                              # a new candle that is still forming
    rally.index = pd.DatetimeIndex([pd.Timestamp("2026-11-09 09:30", tz=ET)])
    rally[["open", "high", "low", "close"]] = bars.close.iloc[-1] + 25
    now = dt.datetime(2026, 11, 9, 11, 0, tzinfo=ET)
    c = scan.entry_check(cfg, "SOXL", now, pd.concat([bars, rally]))
    assert c["candle_start"].startswith("2026-11-06T13:30")    # judged on the last completed candle
    assert c["verdict"] == "with" and c["forming"]["verdict"] != "with"
    assert "it can still change before it closes" in scan.entry_check_text(c)[-1]


def test_check_cli(cfg, monkeypatch, capsys):
    monkeypatch.setattr(scan, "_check_bars", lambda c, u: (fourh_bars(fall=True), "yfinance", None))
    monkeypatch.setattr(scan, "drop_forming_bar", lambda df, tf, now, *a: df)
    assert scan.main(["--check", "SOXL,soxs"]) == 0
    out = capsys.readouterr().out
    assert "✅ SOXL" in out and "⚠️ SOXS" in out
    assert scan.main(["--check", "SOXL", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["verdict"] == "with"
    monkeypatch.setattr(scan, "_check_bars", lambda c, u: (_ for _ in ()).throw(RuntimeError("no data")))
    assert scan.main(["--check", "SOXL"]) == 1 and "check failed: RuntimeError: no data" in capsys.readouterr().out


def test_dashboard_check_box(cfg, tmp_path, monkeypatch):
    tk = pytest.importorskip("tkinter")
    import dashboard
    for name in ("CONTROL_FILE", "DASHBOARD_FILE"):
        monkeypatch.setattr(dashboard, name, tmp_path / f"{name.lower()}.json")
    monkeypatch.setattr(dashboard, "task_state", lambda: None)
    now = dt.datetime(2026, 11, 6, 17, 0, tzinfo=ET)
    monkeypatch.setattr(scan, "_check_bars", lambda c, u: (fourh_bars(fall=True), "yfinance", None))
    real = scan.entry_check
    monkeypatch.setattr(scan, "entry_check", lambda c, t, *a, **k: real(c, t, now))
    try:
        app = dashboard.Dashboard()
    except tk.TclError:
        pytest.skip("no display")
    try:
        def check(t):
            app.check_var.set(t)
            app.check_fund()
            for _ in range(200):
                app.update()
                if not app.checking:
                    break
                time.sleep(0.02)
            return app.check_head.cget("text"), str(app.check_head.cget("foreground"))
        head, color = check("soxl")
        assert head.startswith("✅ SOXL") and color == dashboard.GREEN
        assert "Last completed 4h candle of SOXX" in app.check_body.cget("text")
        head, color = check("SOXS")
        assert head.startswith("⚠️ SOXS") and color == dashboard.RED
        monkeypatch.setattr(scan, "entry_check", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Webull down")))
        head, color = check("SPXL")
        assert head == "Couldn't check SPXL: Webull down" and color == dashboard.RED
    finally:
        app.destroy()


# ---------------------------------------------------------------- position loss alerts

def test_alert_levels():
    assert scan.alert_levels(-9.9, 10, 10) == []
    assert scan.alert_levels(-10, 10, 10) == [10]
    assert scan.alert_levels(-23, 10, 10) == [10, 20]
    assert scan.alert_levels(-56, 10, 10) == [10, 20, 30, 40, 50]
    assert scan.alert_levels(-56, 10, 0) == [10]                       # repeat off
    assert scan.alert_levels(5, 10, 10) == []
    assert scan.alert_levels((80 / 100 - 1) * 100, 10, 10) == [10, 20]      # float noise at exactly -20%


def position_env(cfg, tmp_path, monkeypatch, prices):
    monkeypatch.setattr(scan, "POSITIONS_FILE", tmp_path / "positions.json")
    monkeypatch.setattr(scan, "POSITION_ALERTS_FILE", tmp_path / "position_alerts.json")
    monkeypatch.setattr(scan, "latest_price", lambda c, t: (prices[t], "2026-11-06T19:45:00-05:00", "yfinance"))
    check = {"underlying": "SOXX", "direction": "bull", "verdict": "against", "met_with": 0, "met_against": 2,
             "enabled": 4, "rsi14": 61.0, "stoch_k": 88.0}
    monkeypatch.setattr(scan, "entry_check", lambda c, t, now=None: check)


def test_position_alerts_fire_once_per_level(cfg, tmp_path, monkeypatch):
    prices = {"SOXL": 95.0, "SPXS": 50.0}
    position_env(cfg, tmp_path, monkeypatch, prices)
    sent = []
    monkeypatch.setattr(scan, "post_to_slack", lambda msgs, url: sent.extend(msgs) or [])
    now = dt.datetime(2026, 11, 6, 19, 46, tzinfo=ET)
    scan.write_json_atomic(scan.POSITIONS_FILE, {"positions": [
        {"id": "a", "ticker": "soxl", "entry": 100.93, "shares": 28, "opened": "2026-10-29T05:08:47-04:00"},
        {"id": "b", "ticker": "SPXS", "entry": 48.0, "opened": "2026-11-06T10:00:00-05:00"},
        {"id": "bad", "ticker": "X", "entry": "oops"}]})
    rows, pending = scan.check_positions(cfg, now)
    assert [r["ticker"] for r in rows] == ["SOXL", "SPXS"] and pending == []      # -5.9%: no alert yet
    prices["SOXL"] = 90.43                                                         # -10.4%
    rows, pending = scan.check_positions(cfg, now)
    assert len(pending) == 1 and pending[0]["levels"] == [10] and rows[0]["lean"] == "against"
    lines = pending[0]["message"].split("\n")
    assert lines[0] == (":warning: **SOXL position down 10.4%** · passed -10% · paid $100.93, now $90.43 · "
                        "8 days 15 h held · about -$294")
    assert lines[1] == "SOXX 4h chart leans against you (upside 0/4 vs downside 2/4, RSI 61, StochRSI 88)"
    assert "Nothing is sold automatically" in lines[2]
    assert scan.deliver_position_alerts(pending, rows, "https://hooks.slack.com/x") == []
    assert len(sent) == 1 and rows[0]["alerted"] == 10
    assert scan.check_positions(cfg, now)[1] == []                                # no repeat once delivered
    prices["SOXL"] = 44.22                                                         # -56%: one message, levels 20-50
    rows, pending = scan.check_positions(cfg, now)
    assert len(pending) == 1 and "down 56.2%** · passed -50%" in pending[0]["message"]
    scan.deliver_position_alerts(pending, rows, "https://hooks.slack.com/x")
    assert rows[0]["alerted"] == 50 and json.loads(scan.POSITION_ALERTS_FILE.read_text())["a"]["levels"] == [10, 20, 30, 40, 50]
    assert rows[1]["change_pct"] > 0 and rows[1]["alerted"] is None and rows[1]["pnl"] is None
    scan.write_json_atomic(scan.POSITIONS_FILE, {"positions": [                    # sold SOXL, bought it again
        {"id": "c", "ticker": "SOXL", "entry": 45.84, "opened": "2026-11-06T14:29:15-05:00"}]})
    rows, pending = scan.check_positions(cfg, now)
    assert pending == [] and json.loads(scan.POSITION_ALERTS_FILE.read_text()) == {}  # old alerts forgotten


def alerts_on_file():
    f = scan.POSITION_ALERTS_FILE
    return json.loads(f.read_text()) if f.exists() else {}


def test_position_alert_not_recorded_unless_slack_accepts_it(cfg, tmp_path, monkeypatch, capsys):
    position_env(cfg, tmp_path, monkeypatch, {"SOXL": 85.0})
    scan.write_json_atomic(scan.POSITIONS_FILE, {"positions": [
        {"id": "a", "ticker": "SOXL", "entry": 100.0, "opened": "2026-11-06T10:00:00-05:00"}]})
    # dry run: --positions without --post-slack shows the alert but doesn't mark it sent
    assert scan.main(["--positions"]) == 0
    out = capsys.readouterr().out
    assert "SOXL position down 15.0%" in out and "Not posted and not marked as sent" in out
    assert scan.main(["--positions", "--json"]) == 0
    capsys.readouterr()
    assert alerts_on_file() == {}
    # Slack refuses: still not recorded, so the next check tries again
    monkeypatch.setattr(scan, "webhook_url", lambda: "https://hooks.slack.com/x")
    monkeypatch.setattr(scan, "post_to_slack", lambda msgs, url: ["HTTP 500: oops"])
    assert scan.main(["--positions", "--post-slack"]) == 0
    assert "Slack post failed" in capsys.readouterr().err
    assert alerts_on_file() == {}
    rows, pending = scan.check_positions(cfg)
    assert len(pending) == 1
    assert scan.deliver_position_alerts(pending, rows, None)[0].endswith("not sent (no Slack webhook)")
    # Slack accepts: recorded, and quiet afterwards
    monkeypatch.setattr(scan, "post_to_slack", lambda msgs, url: [])
    assert scan.main(["--positions", "--post-slack"]) == 0
    assert json.loads(scan.POSITION_ALERTS_FILE.read_text())["a"]["levels"] == [10]
    assert scan.check_positions(cfg)[1] == []


def test_loop_retries_position_alert_after_failed_post(cfg, tmp_path, monkeypatch):
    position_env(cfg, tmp_path, monkeypatch, {"SOXL": 80.0})
    add = lambda: scan.write_json_atomic(scan.POSITIONS_FILE, {"positions": [
        {"id": "a", "ticker": "SOXL", "entry": 100.0, "opened": "2026-11-06T10:00:00-05:00"}]})
    calls, posted, d = loop_harness(cfg, tmp_path, monkeypatch, [add])
    assert d["positions"][0]["alerted"] == 20
    # same again, but Slack fails: nothing recorded, the dashboard doesn't show it as alerted
    scan.POSITION_ALERTS_FILE.unlink()
    scan.POSITIONS_FILE.unlink()
    calls, posted, d = loop_harness(cfg, tmp_path, monkeypatch, [add], post_fails=True)
    assert d["positions"][0]["alerted"] is None and alerts_on_file() == {}
    assert any("SOXL position down 20.0%" in m for m in posted)              # it was attempted


def test_position_price_error_is_shown_not_fatal(cfg, tmp_path, monkeypatch):
    position_env(cfg, tmp_path, monkeypatch, {})
    monkeypatch.setattr(scan, "latest_price", lambda c, t: (_ for _ in ()).throw(RuntimeError("no data")))
    scan.write_json_atomic(scan.POSITIONS_FILE, {"positions": [{"id": "a", "ticker": "SOXL", "entry": 50}]})
    rows, msgs = scan.check_positions(cfg)
    assert msgs == [] and rows[0]["error"] == "RuntimeError: no data"


def test_loop_checks_positions_when_added(cfg, tmp_path, monkeypatch):
    position_env(cfg, tmp_path, monkeypatch, {"SOXL": 80.0})
    add = lambda: scan.write_json_atomic(scan.POSITIONS_FILE, {"positions": [
        {"id": "a", "ticker": "SOXL", "entry": 100.0, "opened": "2026-11-06T10:00:00-05:00"}]})
    calls, posted, d = loop_harness(cfg, tmp_path, monkeypatch, [add])
    assert [m.split("**")[1] for m in posted] == ["ETF scanner started", "SOXL position down 20.0%", "ETF scanner stopped"]
    assert d["positions"][0]["ticker"] == "SOXL" and d["positions"][0]["alerted"] == 20


def test_dashboard_positions(cfg, tmp_path, monkeypatch):
    tk = pytest.importorskip("tkinter")
    import dashboard
    assert dashboard.parse_position("soxl", "$45.84", "28")[0]["ticker"] == "SOXL"
    assert dashboard.parse_position("SOXL", "45.84", "")[0]["shares"] is None
    assert dashboard.parse_position("", "45", "")[1].startswith("Enter the fund's ticker")
    assert dashboard.parse_position("SOXL", "abc", "")[1].startswith("Enter the price you paid")
    assert dashboard.parse_position("SOXL", "45", "-3")[1].startswith("Shares must be")
    for name in ("CONTROL_FILE", "DASHBOARD_FILE", "POSITIONS_FILE"):
        monkeypatch.setattr(dashboard, name, tmp_path / f"{name.lower()}.json")
    monkeypatch.setattr(dashboard, "task_state", lambda: None)
    monkeypatch.setattr(dashboard.messagebox, "askyesno", lambda *a, **k: True)
    try:
        app = dashboard.Dashboard()
    except tk.TclError:
        pytest.skip("no display")
    try:
        app.update()
        assert app.pos.get_children() == ("__empty__",)
        for k, v in (("ticker", "soxl"), ("price", "100.93"), ("shares", "28")):
            app.pos_vars[k].set(v)
        app.add_position()
        saved = dashboard.read_positions()
        assert [(p["ticker"], p["entry"], p["shares"]) for p in saved] == [("SOXL", 100.93, 28)]
        assert app.pos_vars["ticker"].get() == ""                         # form cleared
        pid = saved[0]["id"]
        assert app.pos.item(pid, "values")[2] == "next scan…"
        scan.write_json_atomic(dashboard.DASHBOARD_FILE, {"positions": [   # the scanner priced it
            {"id": pid, "price": 90.43, "change_pct": -10.4, "pnl": -294.0, "held": "8 days 15 h",
             "alerted": 10, "lean": "against", "error": None}]})
        app.refresh_once()
        assert app.pos.item(pid, "values") == ("SOXL", "$100.93", "$90.43", "-10.4%", "−$294", "8 days 15 h",
                                                "against you", "alerted at −10%")
        assert app.pos.item(pid, "tags") == ("bear_signal",)
        app.pos.selection_set(pid)
        app.remove_positions()
        assert dashboard.read_positions() == []
        app.pos_vars["price"].set("12")
        app.add_position()                                                  # no ticker: nothing saved
        assert dashboard.read_positions() == [] and "ticker" in app.notice_lbl.cget("text")
    finally:
        app.destroy()



# ---------------------------------------------------------------- review fixes (Webull, dashboard, scan)

def test_webull_mixed_timezones_in_one_response():
    import webull_source as wb
    rows = [{"time": 1793889000000, "open": 1, "high": 2, "low": 0.5, "close": 1.5, "volume": 10},       # epoch ms (UTC)
            {"time": "2026-11-05T11:30:00-05:00", "open": 1, "high": 2, "low": 0.5, "close": 1.6, "volume": 10}]
    df = wb.bars_frame(rows, daily=False)
    assert len(df) == 2 and str(df.index.tz) == "America/New_York"
    assert df.index[1] == pd.Timestamp("2026-11-05 11:30", tz=ET)


class FakeMarket:
    def __init__(self, fail_on=None):
        self.calls, self.fail_on = [], fail_on

    def get_batch_history_bar(self, chunk, category, span, count, trading_sessions):
        self.calls.append(category)
        if category == self.fail_on:
            raise RuntimeError("HTTP 429 too many requests")
        body = [{"symbol": s, "result": [{"time": 1793889000000, "open": 1, "high": 2, "low": 0.5, "close": 1.5,
                                          "volume": 5}]} for s in chunk if s != "MRVL" or category == "US_STOCK"]
        return type("R", (), {"status_code": 200, "json": lambda self: body, "text": ""})()


def test_webull_keeps_partial_results_and_skips_empty_requests(monkeypatch):
    import webull_source as wb
    market = FakeMarket(fail_on="US_STOCK")
    monkeypatch.setattr(wb, "client", lambda token_wait=0: type("C", (), {"market_data": market})())
    monkeypatch.setattr(wb, "parse_bars_response", lambda body, chunk, daily: {
        r["symbol"]: wb.bars_frame(r["result"], daily) for r in body})
    got = wb.fetch_bars(["SOXX", "SPY", "MRVL"], "1h")       # ETFs arrive, the stock retry fails
    assert sorted(got) == ["SOXX", "SPY"] and market.calls == ["US_ETF", "US_STOCK"]
    market2 = FakeMarket(fail_on="US_ETF")                   # nothing fetched at all: still an error
    monkeypatch.setattr(wb, "client", lambda token_wait=0: type("C", (), {"market_data": market2})())
    with pytest.raises(wb.WebullError):
        wb.fetch_bars(["SOXX"], "1h")
    monkeypatch.setattr(wb, "client", lambda token_wait=0: pytest.fail("logged in for nothing"))
    assert wb.fetch_bars([], "1h") == {} and wb.fetch_bars(["", " "], "1h") == {}


def test_webull_client_login_is_serialised(monkeypatch):
    import threading as th
    import webull_source as wb
    made = []
    def slow_make(token_wait):
        if wb._client is None:
            time.sleep(0.05)
            made.append(1)
            wb._client = object()
        return wb._client
    monkeypatch.setattr(wb, "_make_client", slow_make)
    wb.reset_client()
    threads = [th.Thread(target=wb.client) for _ in range(5)]
    for x in threads:
        x.start()
    for x in threads:
        x.join()
    assert made == [1]                                       # one login, not five
    wb.reset_client()


def test_dashboard_review_fixes():
    pytest.importorskip("tkinter")
    import dashboard
    for bad in ("nan", "inf", "-inf", "NaN"):
        assert dashboard.parse_position("SOXL", bad, "")[0] is None
        assert dashboard.parse_position("SOXL", "45", bad)[0] is None
    a, b = dashboard.parse_position("SOXL", "45", "")[0], dashboard.parse_position("SOXL", "45", "")[0]
    assert a["id"] != b["id"]                                    # same fund, same second: still unique
    row = {"ticker": "SOXL", "entry": 45.0, "price": 44.0, "change_pct": None}
    assert dashboard.position_values(row)[:4] == ("SOXL", "$45.00", "$44.00", "")


def test_scan_review_fixes(cfg):
    assert scan.resolve_fund(cfg, "SOXS")["label"] == "3x inverse leveraged"
    cfg["universe"] = [{"underlying": "ABC", "name": "Test", "bull": ["ABCU"], "bear": []}]    # no leverage given
    assert scan.resolve_fund(cfg, "ABCU")["label"] == "leveraged"
    now = dt.datetime(2026, 11, 6, 12, 0, tzinfo=ET)
    assert scan._held("2026-11-06T12:30:00-05:00", now) == "0 h"                  # clock skew: not negative
    assert scan._held("2026-10-29T05:08:47-04:00", dt.datetime(2026, 11, 6, 19, 46, tzinfo=ET)) == "8 days 15 h"  # across DST
    naive = dt.datetime(2026, 11, 6, 17, 0)                                        # taken as ET, not this PC's zone
    assert scan._as_et(naive) == dt.datetime(2026, 11, 6, 17, 0, tzinfo=ET)


def test_entry_check_with_naive_now_and_forming_note(cfg):
    bars = fourh_bars(fall=True)
    c = scan.entry_check(cfg, "SOXL", dt.datetime(2026, 11, 6, 17, 0), bars)      # naive = 17:00 ET: complete
    assert c["candle_start"].startswith("2026-11-06T13:30") and c["forming"] is None
    c["forming"] = {"start": "2026-11-09T09:30:00-05:00", "end": "2026-11-09T13:30:00-05:00", "verdict": c["verdict"]}
    assert scan.entry_check_text(c)[-1].endswith("too, though that can still change before it closes.")


def test_alert_headline_with_different_scores_per_timeframe(cfg):
    def tf(level, met):
        return {"level": level, "met": met, "enabled": 4, "conditions": {"rsi": True, "stochrsi": True,
                "macd": met > 3, "bollinger": met > 2}, "macd": {"state": "diverging", "met": False},
                "indicators": {"rsi14": 20.0, "stoch_k": 5.0}}
    a = {"ticker": "SPY", "name": "S&P 500", "direction": "bull", "level": "SIGNAL", "price": 700.0,
         "triggers": {"1h": "SIGNAL", "2h": "SIGNAL"}, "new_triggers": ["1h", "2h"],
         "trade": [{"ticker": "SPXL", "leverage": 3.0, "type": "leveraged"}],
         "timeframes": {"1h": tf("SIGNAL", 4), "2h": tf("SIGNAL", 3)}}
    cfg["indicators"]["rsi"]["lengths"] = []                                     # no RSI lengths: falls back to 14
    msg = scan.alert_message(a, cfg, ["1h", "2h"])
    assert "**Signal on the 1h and 2h charts** (1h 4 of 4, 2h 3 of 4)" in msg


# ---------------------------------------------------------------- backtest

def test_backtest_simulate_entry_exit_and_stop():
    import backtest
    idx = pd.date_range("2026-11-02 09:30", periods=30, freq="h", tz=ET)
    fund = pd.DataFrame({"open": 100.0, "close": 100.0}, index=idx)
    fund.loc[idx[5:], "close"] = 95.0
    fund.loc[idx[8:], "close"] = 89.0                 # -11% on the 9th candle after entry
    sim = backtest.simulate(fund, idx[1] - pd.Timedelta(minutes=1), {"4 h": 4, "1 day": 7}, 21)
    assert sim["entry_time"] == idx[1] and sim["entry"] == 100.0      # next candle's open, never the signal candle
    assert sim["ret 4 h"] == 0.0 and sim["ret 1 day"] == pytest.approx(-0.05)
    assert sim["ret stop/3d"] == pytest.approx(-0.11) and sim["exit"] == "stop -10%"
    calm = fund.assign(close=101.0)
    s2 = backtest.simulate(calm, idx[0], {"4 h": 4}, 21)
    assert s2["exit"] == "3 days" and s2["ret stop/3d"] == pytest.approx(0.01)
    assert backtest.simulate(fund, idx[-1] + pd.Timedelta(hours=2), {"4 h": 4}, 21) is None   # no later candle
    assert np.isnan(backtest.simulate(fund, idx[-3], {"4 h": 4}, 21)["ret 4 h"])              # not enough candles left
    gap = fund.copy()                                  # overnight gap: closes jump from -2% straight to -30%
    gap.loc[idx[1:4], "close"] = 98.0
    gap.loc[idx[4:], "close"] = 70.0
    g = backtest.simulate(gap, idx[0], {"4 h": 4}, 21)
    assert g["exit"] == "stop -10%" and g["ret stop/3d"] == pytest.approx(-0.30)   # full gap loss, not -10%
    assert g["exit_time stop/3d"] == idx[4]
    c = backtest.simulate(calm, idx[0], {"4 h": 4}, 21, cost=0.001)               # 10 bps round trip
    assert c["ret 4 h"] == pytest.approx(0.01 - 0.001) and c["ret stop/3d"] == pytest.approx(0.01 - 0.001)


def test_backtest_baseline_matches_simulate_basis():
    import backtest
    idx = pd.date_range("2026-11-02 09:30", periods=12, freq="h", tz=ET)
    fund = pd.DataFrame({"open": np.arange(100, 112.0), "close": np.arange(100.5, 112.5)}, index=idx)
    base = backtest.baseline(fund, {"4 h": 4}, idx[0], cost=0.001)["ret 4 h"]
    for i in range(len(base)):                         # every baseline value == a trade entered at that candle
        sim = backtest.simulate(fund, idx[i], {"4 h": 4}, 4, cost=0.001)
        assert base.iloc[i] == pytest.approx(sim["ret 4 h"])


def test_backtest_one_at_a_time():
    import backtest
    t0 = pd.Timestamp("2026-11-02 09:30", tz=ET)
    h = pd.Timedelta(hours=1)
    trades = pd.DataFrame({"fund": ["SOXL", "SOXL", "SOXL", "SPXL"],
                           "entry_time": [t0, t0 + h, t0 + 5 * h, t0 + h],
                           "exit_time 4 h": [t0 + 3 * h, t0 + 4 * h, t0 + 8 * h, t0 + 4 * h],
                           "ret 4 h": [0.01, 0.02, -0.01, 0.03]})
    kept = backtest.non_overlapping(trades, "ret 4 h")
    assert sorted(kept.index) == [0, 2, 3]             # the 2nd SOXL signal came while the 1st was open
    s = backtest.summarise(trades, ["ret 4 h"])
    assert list(s["counted"]) == ["all signals", "one at a time"] and list(s["trades"]) == [4, 3]
    assert backtest.non_overlapping(trades.iloc[0:0], "ret 4 h").empty


def test_backtest_with_no_signals_does_not_crash(cfg, tmp_path, monkeypatch, capsys):
    import backtest
    monkeypatch.setattr(backtest, "OUT_DIR", tmp_path)
    idx = pd.date_range("2024-01-02 09:30", periods=400, freq="h", tz=ET)
    flat = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1.0}, index=idx)
    monkeypatch.setattr(backtest, "candles", lambda u, y, r: {"1h": flat, "2h": flat, "4h": flat, "1d": flat})
    monkeypatch.setattr(backtest, "walk", lambda cfg, bars, tf, start: ([], pd.Series(dtype="int64")))
    assert backtest.main(["--tickers", "SPY", "--verify", "0"]) == 0
    assert "No trades" in capsys.readouterr().out


def test_backtest_walk_has_no_lookahead(cfg):
    import backtest
    rng = np.random.default_rng(3)
    idx = pd.date_range("2026-01-02 09:30", periods=400, freq="h", tz=ET)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))
    bars = pd.DataFrame({"open": close, "high": close * 1.004, "low": close * 0.996, "close": close, "volume": 1.0},
                        index=idx)
    triggers, lean = backtest.walk(cfg, bars, "1h", None)
    assert backtest.verify_no_lookahead(cfg, bars, "1h", 40, rng) == 40
    # changing the future must not change any earlier trigger
    cut = 300
    later = bars.copy()
    later.iloc[cut:, :4] *= 1.5
    early = [t for t in triggers if t["candle"] < idx[cut]]
    assert early == [t for t in backtest.walk(cfg, later, "1h", None)[0] if t["candle"] < idx[cut]]
    assert all(t["signal_time"] > t["candle"] for t in triggers)       # acted on at the candle's close


# ---------------------------------------------------------------- Bollinger as info, VIX gate for bearish setups

def test_bollinger_as_information_only(cfg):
    df = frame(rsi7=[25], rsi14=[29], stoch_k=[5], stoch_d=[10], macd_hist=[-0.9, -0.6, -0.3, -0.1], low=[94.0])
    assert scan.evaluate_direction(df, "bull", cfg)["met"] == 4
    cfg["rules"]["bollinger"]["counts"] = False
    cfg["rules"]["signal_min_conditions"], cfg["rules"]["watch_min_conditions"] = 3, 2
    ev = scan.evaluate_direction(df, "bull", cfg)
    assert ev["level"] == "SIGNAL" and (ev["met"], ev["enabled"]) == (3, 3)
    assert "bollinger" not in ev["conditions"] and ev["details"]["bollinger"] is True
    no_band = scan.evaluate_direction(frame(rsi7=[25], rsi14=[29], stoch_k=[5], stoch_d=[10],
                                            macd_hist=[-0.9, -0.6, -0.3, -0.1]), "bull", cfg)
    assert no_band["level"] == "SIGNAL" and no_band["details"]["bollinger"] is False   # band no longer needed
    two = scan.evaluate_direction(frame(rsi7=[25], rsi14=[29], stoch_k=[50], stoch_d=[50],
                                        macd_hist=[-0.9, -0.6, -0.3, -0.1]), "bull", cfg)
    assert two["level"] == "WATCH" and two["met"] == 2
    t = {"level": "SIGNAL", "met": 3, "enabled": 3, "conditions": ev["conditions"], "macd": ev["details"]["macd"],
         "band": True, "indicators": {"rsi14": 29.0, "stoch_k": 5.0}}
    assert scan._timeframe_line("1h", t, True, 14).endswith("pierced lower band (info)")


def test_vix_gate_for_bearish_setups(cfg, monkeypatch):
    assert scan.vix_gate(cfg) == (None, None)                          # off by default
    cfg["rules"]["bearish_vix"] = {"above": 16}
    monkeypatch.setattr(scan, "latest_vix", lambda: 18.4)
    assert scan.vix_gate(cfg) == (18.4, None)
    monkeypatch.setattr(scan, "latest_vix", lambda: 14.2)
    assert scan.vix_gate(cfg) == (14.2, "VIX 14.2 is not above 16")
    cfg["rules"]["bearish_vix"] = {"below": 16}
    assert scan.vix_gate(cfg) == (14.2, None)
    monkeypatch.setattr(scan, "latest_vix", lambda: (_ for _ in ()).throw(RuntimeError("down")))
    vix, why = scan.vix_gate(cfg)
    assert vix is None and "bearish setups are skipped" in why


def test_run_scan_blocks_bearish_setups_outside_vix_range(cfg, tmp_path, monkeypatch):
    cfg["multi_timeframe_short"]["enabled"] = False          # not what this test is about
    rng = np.random.default_rng(5)
    idx = pd.date_range("2026-06-01 09:30", periods=600, freq="h", tz=ET)
    close = 100 + np.cumsum(rng.normal(0, 0.5, len(idx)))
    close[-6:] += np.linspace(0, 12, 6)                                  # sharp rally -> overbought
    bars = pd.DataFrame({"open": close, "high": close + 2.5, "low": close - 0.3, "close": close, "volume": 1.0}, index=idx)
    monkeypatch.setattr(scan, "load_bars", lambda t, tfs, dc, s, p=None: {tf: bars for tf in tfs})
    cfg["data"].update(source="yfinance", timeframes=["1h"])
    cfg["data"].pop("fallback_source", None)
    now = dt.datetime(2026, 7, 1, 12, 0, tzinfo=ET)
    free = scan.run_scan(cfg, {"SPY"}, now)
    lvl = free["results"][0]["timeframes"]["1h"]["bear"]["level"]
    assert lvl is not None and free["vix"] is None                      # a bearish setup with no VIX rule
    cfg["rules"]["bearish_vix"] = {"above": 16}
    monkeypatch.setattr(scan, "latest_vix", lambda: 13.0)
    low = scan.run_scan(cfg, {"SPY"}, now)
    bear = low["results"][0]["timeframes"]["1h"]["bear"]
    assert bear["level"] is None and bear["details"]["vix_blocked"] == lvl and low["vix_block"] == "VIX 13.0 is not above 16"
    monkeypatch.setattr(scan, "latest_vix", lambda: 21.0)
    high = scan.run_scan(cfg, {"SPY"}, now)
    assert high["results"][0]["timeframes"]["1h"]["bear"]["level"] == lvl
    monkeypatch.setattr(scan, "STATE_FILE", tmp_path / "s.json")
    scan.apply_state(high, cfg, False, now)
    msg = scan.alert_message(next(a for a in high["alerts"] if a["direction"] == "bear"), cfg, ["1h"])
    assert "· VIX 21.0" in msg.split("\n")[2]


# ---------------------------------------------------------------- multi-timeframe quick-short alert

def rally_bars(n=600, rally=12.0, seed=5):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-03-02", periods=n // 7 + 2)
    idx = pd.DatetimeIndex([pd.Timestamp(f"{d.date()} {h}", tz=ET) for d in days
                            for h in ("09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30")])[:n]
    close = 100 + np.cumsum(rng.normal(0, 0.4, len(idx)))
    close[-14:] += np.linspace(0, rally, 14)
    return pd.DataFrame({"open": close, "high": close + 0.3, "low": close - 0.3, "close": close, "volume": 1.0}, index=idx)


def mtf_frames(h):
    return {"1h": h, "2h": scan.resample_session(h, 120), "3h": scan.resample_session(h, 180),
            "4h": scan.resample_session(h, 240), "1d": scan.resample_session(h, 1440)}


def test_mtf_short_tiers(cfg):
    cfg["multi_timeframe_short"] = {"enabled": True}
    h = rally_bars()
    now = h.index[-1] + pd.Timedelta(hours=2)                      # every candle complete
    st = scan.mtf_short_state(cfg, mtf_frames(h), now)
    assert set(st["charts"]) == {"1h", "2h", "3h"} and all(c["enabled"] == 3 for c in st["charts"].values())
    mets = [c["met"] for c in st["charts"].values()]
    expect = ("strong" if sum(m == 3 for m in mets) >= 2 else "short" if sum(m >= 2 for m in mets) >= 2 else None)
    assert st["tier"] == expect and st["tier"] is not None          # a sharp rally is overbought on 2+ charts
    calm = scan.mtf_short_state(cfg, mtf_frames(rally_bars(rally=0.0)), now)
    assert calm["tier"] is None
    assert scan.mtf_short_state(cfg, {"1h": h}, now)["tier"] is None   # missing charts: no call


def test_mtf_short_alert_flow(cfg, tmp_path, monkeypatch):
    cfg["multi_timeframe_short"] = {"enabled": True, "vix_max": 16}
    cfg["data"].update(source="yfinance", timeframes=["1h"])
    cfg["data"].pop("fallback_source", None)
    frames = mtf_frames(rally_bars())
    loaded = []
    monkeypatch.setattr(scan, "load_bars", lambda t, tfs, dc, s, p=None: loaded.append(list(tfs)) or {tf: frames[tf] for tf in tfs})
    monkeypatch.setattr(scan, "mtf_short_state", lambda c, per_tf, now: {
        "tier": "short", "charts": {tf: {"timeframe": tf, "met": m, "enabled": 3, "level": None,
                                         "conditions": {"rsi": m > 0, "stochrsi": m > 1, "macd": m > 2},
                                         "macd": {"state": "approaching", "met": m > 2, "bars_to_cross": 1.0},
                                         "band": None, "indicators": {"rsi14": 74.0, "stoch_k": 95.0}}
                                    for tf, m in (("1h", 3), ("2h", 2), ("3h", 1))}})
    monkeypatch.setattr(scan, "STATE_FILE", tmp_path / "state.json")
    now = dt.datetime(2026, 6, 1, 12, 0, tzinfo=ET)
    for vix, expect in ((14.8, 1), (21.0, 0)):
        monkeypatch.setattr(scan, "latest_vix", lambda v=vix: v)
        scan.STATE_FILE.unlink(missing_ok=True)
        s = scan.run_scan(cfg, {"QQQ"}, now)
        assert loaded[-1] == ["1h", "2h", "3h"] and s["vix"] == vix
        scan.apply_state(s, cfg, True, now)
        assert len(s["mtf_alerts"]) == expect
    monkeypatch.setattr(scan, "latest_vix", lambda: 14.8)
    scan.STATE_FILE.unlink()
    s = scan.run_scan(cfg, {"QQQ"}, now)
    scan.apply_state(s, cfg, True, now)
    msg = scan.build_notification(s, cfg)["messages"][-1]
    lines = msg.split("\n")
    assert lines[0] == ":small_red_triangle_down: **QQQ · quick short setup** (experimental) · Nasdaq-100 · $" + f"{s['results'][0]['price']:,.2f}"
    assert lines[1] == "**Overbought on 2 of 3 charts** (1h 3/3, 2h 2/3, 3h 1/3) · VIX 14.8"
    assert lines[2].startswith("Fund to look at: **SQQQ** (3x inverse leveraged), **QID** (2x inverse leveraged)")
    assert lines[4].startswith("• **1h** :white_check_mark::white_check_mark::white_check_mark: · RSI 74 · StochRSI 95")
    s2 = scan.run_scan(cfg, {"QQQ"}, now)                            # same setup next scan: not posted again
    scan.apply_state(s2, cfg, True, now)
    assert s2["mtf_alerts"][0]["new"] is False and scan.build_notification(s2, cfg) is None
    cfg["multi_timeframe_short"]["enabled"] = False                   # switched off: nothing extra loaded or posted
    s3 = scan.run_scan(cfg, {"QQQ"}, now)
    assert loaded[-1] == ["1h"] and "mtf_short" not in s3["results"][0]


def test_webull_3h_candles_are_built_from_1h(cfg, monkeypatch):
    import webull_source as wb
    h = rally_bars(n=70)
    asked = []
    monkeypatch.setattr(wb, "fetch_bars", lambda syms, tf, count=600, prepost=False, **k: asked.append(tf) or {"QQQ": h})
    pre, err = scan.prefetch_webull(["QQQ"], ["1h", "2h", "3h"], {"webull_bars": 600})
    assert err is None and asked == ["1h", "2h"] and set(pre) == {"1h", "2h"}      # no 3h request
    data_cfg = {"source": "webull", "include_prepost": False}
    got = scan.load_bars("QQQ", ["1h", "3h"], data_cfg, None, pre)
    assert len(got["1h"]) == 70 and [t.strftime("%H:%M") for t in got["3h"].index[:3]] == ["09:30", "12:30", "15:30"]



# ---------------------------------------------------------------- what goes to Slack: old rules long, new rules short

def test_posting_rules_long_old_short_new(cfg, tmp_path, monkeypatch):
    assert cfg["slack"]["directions"] == ["bull"] and cfg["slack"]["long_requires_4h_lean"] is True
    assert set(cfg["slack"]["levels"]) == {"SIGNAL", "WATCH"} and cfg["multi_timeframe_short"]["enabled"] is True
    assert cfg["rules"]["bollinger"].get("counts", True) is True          # long side keeps the 4-condition rules
    monkeypatch.setattr(scan, "STATE_FILE", tmp_path / "state.json")
    s = run_state(cfg, {"1h": ("WATCH", 3), "2h": (None, 1), "4h": (None, 0), "1d": (None, 0)}, 0)
    bear = {**s["alerts"][0], "direction": "bear", "trade": []}
    s["alerts"].append(bear)
    checked = []
    def fake_check(c, ticker, now=None):
        checked.append(ticker)
        return {"verdict": verdict, "met_with": 2, "met_against": 0, "enabled": 4, "candle_start": "x"}
    monkeypatch.setattr(scan, "entry_check", fake_check)
    verdict = "against"
    scan.add_4h_checks(s, cfg)
    assert checked == ["SOXX"] and scan.build_notification(s, cfg) is None   # long against the 4h; old short not posted
    for a in s["alerts"]:
        a.pop("check4h", None)
    verdict = "with"
    scan.add_4h_checks(s, cfg)
    note = scan.build_notification(s, cfg)
    assert note["count"] == 1 and "BULLISH" not in note["messages"][0]
    lines = note["messages"][0].split("\n")
    assert lines[3] == "4h chart (last completed candle) leans your way: upside 2/4 vs downside 0/4"
    for a in s["alerts"]:
        a.pop("check4h", None)
    monkeypatch.setattr(scan, "entry_check", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no data")))
    scan.add_4h_checks(s, cfg)                                               # check failed: posted, and says so
    msg = scan.build_notification(s, cfg)["messages"][0]
    assert "4h check unavailable this scan" in msg
    cfg["slack"]["directions"] = ["bull", "bear"]                            # the old short alerts can come back
    assert scan.build_notification(s, cfg)["count"] == 2


def test_4h_check_only_runs_for_alerts_that_would_post(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(scan, "STATE_FILE", tmp_path / "state.json")
    s = run_state(cfg, {"1h": ("WATCH", 3), "2h": (None, 1), "4h": (None, 0), "1d": (None, 0)}, 0)
    s = run_state(cfg, {"1h": ("WATCH", 3), "2h": (None, 1), "4h": (None, 0), "1d": (None, 0)}, 15)  # ongoing
    monkeypatch.setattr(scan, "entry_check", lambda *a, **k: pytest.fail("no download for an ongoing alert"))
    scan.add_4h_checks(s, cfg)
    assert "check4h" not in s["alerts"][0]


def test_macd_not_turning_blurbs(cfg):
    def tf(level, met, macd_met):
        return {"level": level, "met": met, "enabled": 4,
                "conditions": {"rsi": True, "stochrsi": True, "macd": macd_met, "bollinger": not macd_met},
                "macd": {"state": "approaching" if macd_met else "diverging", "met": macd_met, "bars_to_cross": 1.0},
                "indicators": {"rsi14": 28.0, "stoch_k": 9.0}}
    a = {"ticker": "SOXX", "name": "Semiconductors", "direction": "bull", "level": "WATCH", "price": 136.43,
         "triggers": {"4h": "WATCH"}, "new_triggers": ["4h"],
         "trade": [{"ticker": "SOXL", "leverage": 3.0, "type": "leveraged"}],
         "timeframes": {"4h": tf("WATCH", 3, False), "1h": tf(None, 1, True)}}
    msg = scan.alert_message(a, cfg, ["1h", "4h"])
    assert "⏳ _MACD hasn't turned up yet on the 4h chart, so the dip may keep falling" in msg
    a["timeframes"]["4h"] = tf("WATCH", 3, True)                     # MACD turning on the chart that triggered
    assert "⏳" not in scan.alert_message(a, cfg, ["1h", "4h"])
    charts = {t: {"timeframe": t, "met": 2, "enabled": 3, "level": None, "band": None,
                  "conditions": {"rsi": True, "stochrsi": True, "macd": False},
                  "macd": {"state": "diverging", "met": False}, "indicators": {"rsi14": 80.0, "stoch_k": 100.0}}
              for t in ("1h", "2h", "3h")}
    b = {"ticker": "SOXX", "name": "Semiconductors", "new": True, "price": 185.39, "vix": 14.6,
         "trade": [{"ticker": "SOXS", "leverage": -3.0, "type": "inverse leveraged"}],
         "mtf": {"tier": "short", "charts": charts}}
    assert "⏳ _MACD is still rising on every chart" in scan.mtf_short_message(b, cfg)
    charts["2h"]["conditions"]["macd"] = True                        # turning down on one chart: no warning
    assert "⏳" not in scan.mtf_short_message(b, cfg)
