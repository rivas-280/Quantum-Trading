"""Fast checks of the scanner's own logic (no network, no Slack).

    .venv/Scripts/python.exe -m pytest tests -q        (from the skill folder)
"""
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import edges                      # noqa: E402
import pattern_alerts as pa       # noqa: E402
import scan                       # noqa: E402

ET = scan.ET


def candles(closes, start="2026-11-02 09:30", freq="60min", opens=None):
    idx = pd.date_range(start, periods=len(closes), freq=freq, tz=ET)
    c = np.asarray(closes, dtype=float)
    o = np.asarray(opens, dtype=float) if opens is not None else np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.1, "low": np.minimum(o, c) - 0.1,
                         "close": c, "volume": 1000.0}, index=idx)


# ---------------------------------------------------------------- split adjustment
def test_split_3_for_1_rescales_earlier_candles():
    df = candles([450, 453, 447, 445, 147, 146, 144], opens=[449, 450, 453, 447, 150, 147, 146])
    out = scan.adjust_splits(df)
    assert out["close"].iloc[3] == pytest.approx(445 / 3)
    assert out["volume"].iloc[0] == pytest.approx(3000)
    assert out["close"].iloc[-1] == 144 and out["volume"].iloc[-1] == 1000        # after the split: untouched
    scan.check_price_jumps(out, 0.4)                                               # no jump left


def test_reverse_split_rescales_up():
    df = candles([10, 10.2, 40.5, 41], opens=[10, 10, 40.8, 40.5])
    out = scan.adjust_splits(df)
    assert out["close"].iloc[0] == pytest.approx(40)


def test_ordinary_moves_are_left_alone():
    df = candles([100, 104, 97, 110, 92])                                          # big, but no split-sized gap
    assert scan.adjust_splits(df).equals(df)


def test_non_split_crash_is_still_refused():
    df = candles([100, 101, 37, 38], opens=[100, 100, 37, 37])                    # -63%: not a whole ratio
    out = scan.adjust_splits(df)
    assert out.equals(df)
    with pytest.raises(RuntimeError):
        scan.check_price_jumps(out, 0.4)


# ---------------------------------------------------------------- the edge rules
def test_rate_move_needs_the_margin_in_both_halves():
    assert edges.rate_move(200, 0.50, 0.10, (0.30, 0.25)) == "edge"
    assert edges.rate_move(200, 0.50, 0.10, (0.60, 0.05)) == "none"                # one lucky half
    assert edges.rate_move(30, 0.50, 0.10, (0.30, 0.25)) == "few"
    assert edges.rate_move(200, -0.10, 0.10, (-0.2, -0.2)) == "worse"


def test_tighten_demotes_what_is_not_clear_of_luck():
    assert edges.tighten("edge", 2.4, events=40) == "edge"
    assert edges.tighten("edge", 1.8, events=40) == "weak"                         # under 2 standard errors
    assert edges.tighten("edge", 3.0, events=9) == "weak"                          # too few separate events
    assert edges.tighten("edge", None) == "weak"
    assert edges.tighten("edge", -2.5, sign=-1.0, events=40) == "edge"             # a "less likely" edge
    assert edges.tighten("worse", -1.0, events=40) == "none"
    assert edges.tighten("worse", -2.5, events=40) == "worse"
    assert edges.tighten("none", 5.0, events=40) == "none"


def test_zscore_counts_same_week_alerts_as_one_event():
    # 30 ETFs all up 1% in each of two weeks, flat in two others: 120 rows but only 4 events
    days = pd.to_datetime(["2026-01-05", "2026-01-12", "2026-01-19", "2026-01-26"], utc=True)
    when = np.repeat(days, 30)
    x = np.repeat([1.0, 0.0, 1.0, 0.0], 30)
    z_week, events = edges.zscore(x, when, "W")
    z_naive = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
    assert events == 4
    assert z_week < 2 < z_naive                                                    # looks certain only if you count rows


def test_weekly_groups_cover_a_close_below_a_rising_channel():
    assert edges.weekly_group(-0.1, "up", "", None) == ["below the channel (up channel)"]
    assert "broke below a rising wedge" in edges.weekly_group(0.5, "up", "rising_wedge", -0.2)


def test_edge_table_is_consistent():
    t = edges.load()
    if not t:
        pytest.skip("no backtest_edges.json")
    for sec in ("patterns", "setups", "gaps", "gap_targets", "weekly_rsi_gap", "weekly"):
        for key, v in t[sec].items():
            assert v["verdict"] in ("edge", "weak", "worse", "none", "few"), (sec, key)
            if v["verdict"] == "edge":
                assert abs(v["z"]) >= edges.Z_EDGE and v["events"] >= edges.MIN_EVENTS and v["n"] >= edges.MIN_N


# ---------------------------------------------------------------- alert timing and wording
def at(day, h, m):
    return dt.datetime(2026, 11, day, h, m, tzinfo=ET)


def test_latest_slot_follows_regular_hours_candles():
    assert pa.latest_slot(at(6, 13, 35), "4h").endswith("13:30:00-05:00")
    assert pa.latest_slot(at(6, 16, 5), "4h").endswith("16:00:00-05:00")           # the short second 4h candle
    assert pa.latest_slot(at(6, 11, 0), "1h").endswith("10:30:00-05:00")
    assert pa.latest_slot(at(8, 12, 0), "1d").startswith("2026-11-06T16:00")       # Sunday -> Friday's close
    assert pa.latest_slot(at(9, 9, 0), "1h").startswith("2026-11-06T16:00")        # before Monday's first candle


def row(tf, time, ticker="SPY"):
    return {"tf": tf, "family": "pattern", "group": "bull flag breakout", "direction": "bull", "ticker": ticker,
            "time": time, "price": 100.0, "size": None, "title": "bull flag breakout", "detail": "d", "tag": "NO EDGE",
            "bt": "bt", "extra": ""}


def test_1h_no_edge_lines_wait_for_the_close():
    o = {"hold_1h": True, "timeframes": ["1h", "4h", "1d"]}
    store = {}
    out, day = pa.release_held(store, [row("1h", "2026-11-06T11:30:00-05:00"), row("4h", "2026-11-06T13:30:00-05:00")],
                               o, at(6, 13, 35))
    assert [r["tf"] for r in out] == ["4h"] and not day and len(store["held"]) == 1
    out, day = pa.release_held(store, [row("1h", "2026-11-06T16:00:00-05:00")], o, at(6, 16, 5))
    assert len(out) == 2 and day and store["held"] == []


def test_held_1h_lines_from_an_earlier_day_are_not_lost():
    o = {"hold_1h": True, "timeframes": ["1h", "4h", "1d"]}
    store = {"held": [row("1h", "2026-11-06T11:30:00-05:00")]}
    out, day = pa.release_held(store, [], o, at(9, 10, 35))                        # Monday: Friday's are still held
    assert len(out) == 1 and day


def test_hourly_posting_can_be_switched_back_on():
    o = {"hold_1h": False, "timeframes": ["1h"]}
    out, day = pa.release_held({}, [row("1h", "2026-11-06T11:30:00-05:00")], o, at(6, 11, 35))
    assert len(out) == 1 and not day


def test_no_edge_lines_group_by_type():
    lines = pa.no_edge_lines([row("1h", "2026-11-06T11:30:00-05:00", "SPY"), row("1h", "2026-11-06T12:30:00-05:00", "QQQ"),
                              row("4h", "2026-11-06T13:30:00-05:00", "GLD")])
    assert len(lines) == 4                                                         # two types x (ETFs, back-test)
    assert "(2)" in lines[0] and "**QQQ**" in lines[0] and lines[2].startswith("• :arrow_up_small: 4h")


def test_tags_and_weekly_wording():
    assert pa.verdict_tag("edge") == (True, "EDGE")
    assert pa.verdict_tag("weak") == (True, "WEAK EDGE")
    assert pa.verdict_tag("none")[0] is False and pa.verdict_tag(None)[1] == "NOT BACK-TESTED"
    assert pa.closed_where("below the channel (up channel)") == "below a rising channel"
    assert pa.closed_where("channel bottom quarter (down channel)") == "in the bottom quarter of a falling channel"
    assert pa.closed_where("broke below a rising wedge") == "below a rising wedge"
    assert "could still be luck" in pa.strength({"verdict": "weak", "z": 1.5, "events": 117})
    assert "clear of luck" in pa.strength({"verdict": "edge", "z": 2.9, "events": 44})
    assert pa.strength({"verdict": "none", "z": 0.3, "events": 50}) == ""


# ---------------------------------------------------------------- candles
def test_4h_candles_are_0930_and_1330():
    h1 = candles(np.linspace(100, 106.5, 14), start="2026-11-05 09:30")           # 7 hourly candles x 2 days
    h1 = h1[(h1.index.time >= scan.SESSION_OPEN) & (h1.index.time < scan.SESSION_CLOSE)]
    four = scan.resample_session(h1, 240, scan.SESSION_OPEN)
    assert {t.strftime("%H:%M") for t in four.index} == {"09:30", "13:30"}


def test_a_forming_candle_is_dropped():
    df = candles([100, 101, 102], start="2026-11-06 09:30")
    done = pa._finished(df, "1h", at(6, 11, 45))                                   # the 11:30 candle is still forming
    assert len(done) == 2 and done.index[-1].strftime("%H:%M") == "10:30"


# ---------------------------------------------------------------- alert feed and dashboard tables
def test_feed_entries_are_classified():
    cases = [(":white_check_mark: **EDGE · 1d gap down 2.4%: XLE** (Energy) · $61.80", "EDGE", "XLE"),
             (":large_yellow_circle: **WEAK EDGE · 4h falling channel breakout: GDX** (Gold Miners)", "WEAK EDGE", "GDX"),
             (":large_yellow_circle: **WEAK EDGE · weekly · EWZ closed below a rising channel** · Friday", "WEAK EDGE", "EWZ"),
             (":white_circle: **No edge in the back-test: 29 pattern / setup / gap alerts** · 1h", "No-edge list", ""),
             (":chart_with_upwards_trend: **New BULLISH SIGNAL: SOXX** (Semiconductors)", "Signal", "SOXX"),
             (":heavy_multiplication_x: **Bullish SIGNAL ended: SOXX** (Semiconductors)", "Signal ended", "SOXX"),
             (":calendar: **Weekly channels and wedges · where each ETF closed on Fri Nov 06**", "Weekly", ""),
             ("**ETF scanner started** on PC", "Status", "")]
    for text, kind, ticker in cases:
        e = scan.feed_entry(text + "\nsecond line")
        assert (e["kind"], e["ticker"]) == (kind, ticker), text
        assert "**" not in e["headline"] and "\n" not in e["headline"]


def test_signal_alerts_carry_a_backtest_line():
    if not edges.get("signals", "lead|1d|bull|WATCH"):
        pytest.skip("no signals in backtest_edges.json")
    cfg = {"rules": {"rsi": {"require": "lead"}}}
    lines = scan.signal_backtest_lines({"direction": "bull", "triggers": {"1d": "WATCH"}}, cfg, ["1h", "4h", "1d"])
    assert len(lines) == 1 and lines[0].startswith("Back-test · 1d bullish WATCH:")


def test_scorecard_lists_every_rule_once():
    import dashboard
    rows, _ = dashboard.scorecard_rows()
    if not rows:
        pytest.skip("no backtest_edges.json")
    assert all(r["verdict"] in dashboard.VERDICTS for r in rows)
    assert rows[0]["verdict"] == min((r["verdict"] for r in rows), key=dashboard.VERDICT_ORDER.get)   # best first
    assert len({(r["area"], r["rule"], r["tf"]) for r in rows}) == len(rows)


# ---------------------------------------------------------------- small channels
def run_then_pause(pause, last_close):
    """60 quiet candles near 100, a 5-candle run up to ~107.5, the `pause` closes, then one last candle."""
    closes = [100 + 0.2 * (-1) ** k for k in range(60)] + [101.5, 103, 104.5, 106, 107.5] + list(pause) + [last_close]
    c = np.asarray(closes, dtype=float)
    o = np.r_[c[0], c[:-1]]
    idx = pd.date_range("2026-06-01 09:30", periods=len(c), freq="60min", tz=ET)
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.4, "low": np.minimum(o, c) - 0.4, "close": c,
                         "volume": 1000.0}, index=idx)


def test_small_channel_that_keeps_creeping_up_breaks_down():
    import patterns
    df = run_then_pause([107.6, 107.75, 107.9, 108.05, 108.2, 108.35], 105.5)
    ev = [e for e in patterns.detect(df) if e["i"] == len(df) - 1]
    assert [(e["kind"], e["direction"]) for e in ev] == [("small_channel_up", "bear")]
    e = ev[0]
    top, bottom = e["lines"][0], e["lines"][1]
    assert top[0] == bottom[0] == 65 and top[3] > bottom[3] and top[3] - top[1] == pytest.approx(bottom[3] - bottom[1])
    assert df["low"].iloc[65:71].min() >= bottom[1] - 1e-9                         # every wick inside the lines
    assert e["level"] == pytest.approx(bottom[3]) and e["target"] < e["level"]


def test_small_channel_is_quiet_while_price_is_inside_and_breaks_once():
    import patterns
    df = run_then_pause([107.6, 107.75, 107.9, 108.05, 108.2, 108.35], 108.4)        # still inside
    assert not [e for e in patterns.detect(df) if e["kind"].startswith("small_channel")]
    df = run_then_pause([107.6, 107.75, 107.9, 108.05, 108.2, 108.35, 105.5, 105.0], 104.5)
    hits = [e["i"] for e in patterns.detect(df) if e["kind"] == "small_channel_up"]
    assert hits == [71]                                                            # the first close below, not the next ones


def test_a_flag_stays_a_flag():
    import patterns
    df = run_then_pause([107.0, 106.8, 106.9, 106.7, 106.8], 108.6)                  # under the run's top, then up
    kinds = {e["kind"] for e in patterns.detect(df) if e["i"] == len(df) - 1}
    assert kinds & {"flag", "pennant"} and not any(k.startswith("small_channel") for k in kinds)


def test_webull_last_half_hour_candle_is_its_own_candle():
    idx = pd.DatetimeIndex(["2026-11-09 13:30", "2026-11-09 14:30", "2026-11-09 15:00", "2026-11-10 09:30"], tz=ET)
    h1 = pd.DataFrame({"open": [1.0, 2, 3, 4], "high": [1.0, 2, 3, 4], "low": [1.0, 2, 3, 4], "close": [1.0, 2, 3, 4],
                       "volume": 1.0}, index=idx)
    out = pa.restamp_half_hour(h1)
    assert [t.strftime("%H:%M") for t in out.index] == ["13:30", "14:30", "15:30", "09:30"]
    hourly = scan.resample_session(out, 60, scan.SESSION_OPEN)
    assert len(hourly) == 4 and hourly["close"].tolist() == [1.0, 2.0, 3.0, 4.0]    # nothing merged into 14:30
    assert pa.restamp_half_hour(out).equals(out)                                   # Yahoo-style stamps: unchanged


def test_small_channel_alert_wording_and_feed():
    it = {"family": "pattern", "ticker": "SOXX", "tf": "1h", "kind": "small_channel_up", "direction": "bear",
          "level": 145.84, "target": 142.70, "price": 145.0, "time": pd.Timestamp("2026-11-10 09:30", tz=ET)}
    assert pa.title(it) == "small channel breakdown after a run up"
    assert "below the small channel's lower line at $145.84" in pa.detail(it) and "$142.70 (-1.6%)" in pa.detail(it)
    assert "already more than the channel's height past it" in pa.detail({**it, "price": 142.0})
    text = pa.edge_message(it, {"SOXX": {"name": "Semiconductors"}}, "bt", [], "none")
    assert text.startswith(":white_circle: **NO EDGE · 1h small channel breakdown after a run up: SOXX**")
    e = scan.feed_entry(text)
    assert (e["kind"], e["ticker"]) == ("No edge", "SOXX")
    assert pa.settings({})["small_tfs"] == ["1h"] and pa.settings({"pattern_alerts": {"small_channels": []}})["small_tfs"] == []
