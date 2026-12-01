"""Chart-pattern, setup and gap alerts, each flagged EDGE or NO EDGE by the back-tests.

Everything the pattern work built, posted when it happens on a finished candle:
  patterns  patterns.py breakouts: ranges, bull / bear flags and pennants,
            triangles, rising / falling wedges, double bottoms / tops, falling /
            rising channels, and small channels (pattern_alerts.small_channels: 1h;
            these post on their own with a chart even when NO EDGE)
  setups    setups.py: higher-low / lower-high retests and the head & shoulders legs
  gaps      a new daily gap (gaps.py). Every pattern / setup alert also names the
            nearest unfilled gap as a target, and bearish ones the weekly RSI 14
            (oversold weeks rarely reached the gap below)
  weekly    once a week, after Friday's close: each ETF's weekly channel / wedge
            position (trendlines.py, fitted on the last 7 years)
The candles are regular-hours (4h = 09:30-13:30 and 13:30-16:00), the same ones the
back-tests measured, so the flags fit them; they're rebuilt from Webull 1h candles
(Webull's own 4h candles start at 12:00, and its last half-hour candle of the day is
stamped 15:00: restamp_half_hour) or Yahoo's.

The flag comes from backtest_edges.json (edges.py, rebuilt by every back-test):
  EDGE     its own Slack message, with a chart of the pattern
  NO EDGE  a line in one "no edge" message per scan (pattern_alerts.no_edge: false
           turns those off), so you can still see them
Judged on candles up to the alert's own (no look-ahead: replay_check.py). Breakouts
on the last 10 days are also kept for the daily long method, which warns when one
came before its entry (those trades did worse in every back-tested variant).
State: state/pattern_alerts.json. Screening only, not financial advice.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import edges
import gaps as gp
import patterns as pt
import setups as su

SKILL_DIR = Path(__file__).resolve().parent.parent
STORE_FILE = SKILL_DIR / "state" / "pattern_alerts.json"
RECENT_DAYS = 10
WEEKS_FIT = 364                     # weekly channels / wedges: the 7 years before the week (as backtest_structures)
DISCLAIMER = "_Pattern alert from the ETF signal scanner (back-tested, screening only), not financial advice._"

PATTERN_NAMES = {
    ("range", "bull"): "range breakout", ("range", "bear"): "range breakdown",
    ("flag", "bull"): "bull flag breakout", ("flag", "bear"): "bear flag breakdown",
    ("pennant", "bull"): "bull pennant breakout", ("pennant", "bear"): "bear pennant breakdown",
    ("triangle", "bull"): "triangle breakout", ("triangle", "bear"): "triangle breakdown",
    ("rising_wedge", "bear"): "rising wedge breakdown", ("falling_wedge", "bull"): "falling wedge breakout",
    ("double_bottom", "bull"): "double bottom breakout", ("double_top", "bear"): "double top breakdown",
    ("falling_channel", "bull"): "falling channel breakout", ("rising_channel", "bear"): "rising channel breakdown",
    ("cup_handle", "bull"): "cup and handle breakout",
    ("small_channel_up", "bull"): "small channel breakout after a run up",
    ("small_channel_up", "bear"): "small channel breakdown after a run up",
    ("small_channel_down", "bull"): "small channel breakout after a drop",
    ("small_channel_down", "bear"): "small channel breakdown after a drop",
}
LINE_NAMES = {"range": "the box", "flag": "the flag's upper line", "pennant": "the pennant", "triangle": "the triangle",
              "rising_wedge": "the wedge's lower line", "falling_wedge": "the wedge's upper line",
              "double_bottom": "the neckline", "double_top": "the neckline", "falling_channel": "the channel's upper line",
              "rising_channel": "the channel's lower line", "cup_handle": "the rim"}
SETUP_NAMES = {
    ("higher_low", "retest"): "higher-low retest", ("lower_high", "retest"): "lower-high retest",
    ("hs_bottom", "1 head"): "inverse H&S, leg 1: the head turning up",
    ("hs_bottom", "2 to shoulder"): "inverse H&S, leg 2: back at the neckline (to the right shoulder)",
    ("hs_bottom", "3 breakout"): "inverse H&S, leg 3: neckline breakout",
    ("hs_top", "1 head"): "H&S top, leg 1: the head turning down",
    ("hs_top", "2 to shoulder"): "H&S top, leg 2: back at the neckline (to the right shoulder)",
    ("hs_top", "3 breakout"): "H&S top, leg 3: neckline breakdown",
}


def settings(cfg: dict) -> dict:
    p = cfg.get("pattern_alerts") or {}
    return {"enabled": bool(p.get("enabled", True)), "timeframes": list(p.get("timeframes") or ["4h", "1d"]),
            "directions": list(p.get("directions") or ["bull", "bear"]), "no_edge": bool(p.get("no_edge", True)),
            "setups": bool(p.get("setups", True)), "gaps": bool(p.get("gaps", True)),
            "weekly": bool(p.get("weekly", True)), "charts": bool(p.get("charts", True)),
            "hold_1h": bool(p.get("no_edge_1h_at_close", True)),
            "small_tfs": list(p["small_channels"] if p.get("small_channels") is not None else ["1h"]),
            "small_charts": bool(p.get("small_channel_charts", True)),
            "max_late": int(p.get("max_late_candles", 2)), "chart_bars": int(p.get("chart_bars", 90))}


# ---------------------------------------------------------------- state
def load(path: Path | None = None) -> dict:
    try:
        data = json.loads((path or STORE_FILE).read_text())
    except (OSError, json.JSONDecodeError):
        data = {}
    return {"seen": dict(data.get("seen") or {}), "slots": dict(data.get("slots") or {}),
            "posted": list(data.get("posted") or []), "recent": dict(data.get("recent") or {}),
            "weekly": dict(data.get("weekly") or {}), "held": list(data.get("held") or [])}


def save(store: dict, path: Path | None = None) -> None:
    path = path or STORE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    store["posted"] = store["posted"][-3000:]
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(store, indent=1, default=str))
    os.replace(tmp, path)


# ---------------------------------------------------------------- candles
def candle_close(ts: pd.Timestamp, tf: str) -> pd.Timestamp:
    """When a regular-hours candle's close is known (a daily one at 16:00 ET)."""
    import scan
    return pd.Timestamp(scan.bar_end(ts, tf, scan.SESSION_CLOSE))


def latest_slot(now: dt.datetime, tf: str) -> str:
    """End time of the latest regular-hours candle on `tf` that has closed by now (weekdays;
    a holiday just finds nothing new)."""
    import scan
    minutes = scan.TIMEFRAMES[tf][1]
    day = now.date()
    for _ in range(7):
        if day.weekday() < 5:
            open_ = dt.datetime.combine(day, scan.SESSION_OPEN, tzinfo=scan.ET)
            close = dt.datetime.combine(day, scan.SESSION_CLOSE, tzinfo=scan.ET)
            ends = [close] if minutes >= 1440 else sorted({min(open_ + dt.timedelta(minutes=minutes * k), close)
                                                          for k in range(1, 400 // max(1, minutes) + 8)})
            done = [e for e in ends if e <= now]
            if done:
                return done[-1].isoformat()
        day -= dt.timedelta(days=1)
    return ""


def _trim_jumps(df: pd.DataFrame, max_change: float) -> pd.DataFrame:
    """Keep the candles after the last close-to-close jump bigger than max_change (an
    unadjusted split, e.g. in Webull's older hourly SOXX candles)."""
    if max_change <= 0 or len(df) < 2:
        return df
    c = df["close"].to_numpy(float)
    big = np.where(np.abs(c[1:] / c[:-1] - 1) > max_change)[0]
    return df.iloc[big[-1] + 1:] if len(big) else df


def _finished(df: pd.DataFrame, tf: str, now: dt.datetime) -> pd.DataFrame:
    keep = len(df)
    while keep and now < candle_close(df.index[keep - 1], tf):
        keep -= 1
    return df.iloc[:keep]


def restamp_half_hour(h1: pd.DataFrame) -> pd.DataFrame:
    """Regular-hours 1h candles start on the half hour (09:30 ... 15:30). Webull stamps the day's last,
    half-hour candle (15:30-16:00) an hour before its end, at 15:00, so it used to be merged into the
    14:30 candle: six candles a day, the last one 90 minutes, where the back-tests (Yahoo) had seven.
    Any candle stamped on the hour is moved 30 minutes later (Yahoo's are already on the half hour)."""
    off = np.asarray(h1.index.minute == 0)
    if not off.any():
        return h1
    out = h1.copy()
    out.index = h1.index.where(~off, h1.index + pd.Timedelta(minutes=30))
    return out[~out.index.duplicated(keep="first")].sort_index()


def rth_candles(tickers: list[str], tfs: list[str], cfg: dict, frames: dict, source: str) -> tuple[dict, list[str]]:
    """{(ticker, tf): regular-hours OHLCV}: intraday ones built from 1h candles anchored at 09:30
    (Webull in one batched call, else Yahoo); daily = the scan's own daily candles."""
    import scan
    out, errors = {}, []
    cols = ["open", "high", "low", "close", "volume"]
    for t in tickers:
        d = frames.get((t, "1d"))
        if "1d" in tfs and d is not None:
            out[(t, "1d")] = d[[c for c in cols if c in d]].copy()
    intraday = [tf for tf in tfs if tf != "1d"]
    if not intraday:
        return out, errors
    hourly = {}
    if source == "webull":
        try:
            import webull_source as wb
            got = wb.fetch_bars(tickers, "1h", 1200, False)
            hourly = {t: scan.clean_bars(got[t.upper()]) for t in tickers if got.get(t.upper()) is not None}
        except Exception as exc:
            errors.append(f"Webull 1h candles: {type(exc).__name__}: {exc}; using Yahoo")
    dc = dict(cfg["data"], source="yfinance", include_prepost=False, history_range={"60m": "729d", "1d": "2y"})
    for t in tickers:
        h1 = hourly.get(t)
        if h1 is None or h1.empty:
            try:
                h1 = scan.load_bars(t, ["1h"], dc, None)["1h"]
            except Exception as exc:
                errors.append(f"{t} 1h candles: {type(exc).__name__}: {exc}")
                continue
        h1 = restamp_half_hour(h1)
        t_ = h1.index.time
        h1 = h1[(t_ >= scan.SESSION_OPEN) & (t_ < scan.SESSION_CLOSE)]
        for tf in intraday:
            out[(t, tf)] = scan.resample_session(h1, scan.TIMEFRAMES[tf][1], scan.SESSION_OPEN)[cols]
    return out, errors


# ---------------------------------------------------------------- wording
def _p(v, nd=2) -> str:
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:,.{nd}f}"


def _pct(a, b) -> str:
    return f"{(a / b - 1) * 100:+.1f}%"


def _when(ts: pd.Timestamp, tf: str) -> str:
    return f"daily candle closed {ts:%a %b %d}" if tf == "1d" else \
        f"{tf} candle closed {candle_close(ts, tf):%a %b %d %H:%M} ET"


BADGES = {"edge": ":white_check_mark:", "weak": ":large_yellow_circle:"}
NO_EDGE_BADGE = ":white_circle:"                     # a no-edge alert that still gets its own post (small channels)


def is_small_channel(kind: str) -> bool:
    return str(kind).startswith("small_channel")


def strength(s: dict | None) -> str:
    """How clear of luck a back-test result is (edges.py: alerts close together count as one event)."""
    if not s or s.get("z") is None or s.get("verdict") not in ("edge", "weak"):
        return ""
    what = f"{abs(s['z']):.1f} standard errors over {s['events']} separate events"
    return (f"; clear of luck ({what})" if s["verdict"] == "edge" else
            f"; the margin could still be luck ({what}; EDGE needs {edges.Z_EDGE:g}+ over {edges.MIN_EVENTS}+)")


def verdict_tag(v: str | None) -> tuple[bool, str]:
    """(gets its own post?, short tag). EDGE = beat the comparison and clear of luck; WEAK EDGE = beat
    it, but the margin could still be luck."""
    return {"edge": (True, "EDGE"), "weak": (True, "WEAK EDGE"), "worse": (False, "NO EDGE (worse than average)"),
            "none": (False, "NO EDGE"), "few": (False, "NO EDGE (too few in the back-test to tell)")}.get(
        v, (False, "NOT BACK-TESTED"))


def pattern_backtest(tf: str, kind: str, d: str) -> tuple[str | None, str]:
    s = edges.get("patterns", f"{tf}|{kind}|{d}")
    if not s:
        return None, "not in the back-test"
    sg = 1 if d == "bull" else -1
    txt = (f"{s['n']} breakouts on {tf}: price {sg * s['ret5']:+.2f}% 5 candles later vs {sg * s['base5']:+.2f}% for "
           f"an average candle, {s['win5']:.0%} went its way")
    if s.get("half1") is not None:
        txt += f"; {sg * s['half1']:+.2f}% / {sg * s['half2']:+.2f}% in the two halves of the test"
    return s["verdict"], txt + strength(s)


def setup_backtest(tf: str, kind: str, leg: str, direction: str) -> tuple[str | None, str]:
    s = edges.get("setups", f"{tf}|{kind}|{leg}|{direction}")
    if not s:
        return None, "not in the back-test"
    txt = (f"{s['n']} trades on {tf}: {s['avg']:+.2f}% per trade (target first {s['target']:.0%}) vs "
           f"{s['random']:+.2f}% for random entries with the same target / stop")
    if s.get("edge1") is not None:
        txt += f"; beat random by {s['edge1']:+.2f} / {s['edge2']:+.2f} points in the two halves"
    return s["verdict"], txt + strength(s)


def _prob_line(s: dict | None, what: str) -> str:
    if not s:
        return f"{what}: not in the back-test"
    edge, tag = verdict_tag(s["verdict"])
    word = ("more" if s["more"] else "less") + " likely" if edge else ""
    return f"{what} {s['hit']:.0%} vs {s['random']:.0%} random ({s['n']}) — {tag}{(': ' + word) if word else ''}{strength(s)}"


def _day(ts: pd.Timestamp, index: pd.DatetimeIndex) -> pd.Timestamp:
    """Midnight of ts's day, in the timezone (or none) of a daily index."""
    if index.tz is None:
        return (ts.tz_localize(None) if ts.tzinfo else ts).normalize()
    return (ts.tz_convert(index.tz) if ts.tzinfo else ts.tz_localize(index.tz)).normalize()


def weekly_rsi14(daily: pd.DataFrame, before: pd.Timestamp, cfg: dict) -> float | None:
    """Weekly RSI 14 of the last week that ended before `before`'s day (as backtest_gaps G3)."""
    import scan
    wk = daily[["open", "high", "low", "close", "volume"]].resample("W-FRI").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    wk = wk[wk.index < _day(before, daily.index)]
    if len(wk) < 20:
        return None
    v = scan.compute_indicators(wk, cfg["indicators"])["rsi14"].iloc[-1]
    return None if pd.isna(v) else float(v)


def gap_context(item: dict, daily: pd.DataFrame | None, cfg: dict) -> tuple[list[str], dict | None]:
    """The nearest unfilled gap the alert points at (gaps known at the previous daily close for an
    intraday alert, as in the back-test), plus the weekly RSI note for gaps below.
    Returns (message lines, the gap or None)."""
    if daily is None or len(daily) < 30:
        return [], None
    up = item["direction"] == "bull"
    t = item["time"]
    day = _day(t, daily.index)
    known = daily[daily.index <= day] if item["tf"] == "1d" else daily[daily.index < day]
    if len(known) < 2:
        return [], None
    found_gaps = gp.find(known)
    found = gp.nearest_target(found_gaps, len(known) - 1, item["price"], "up" if up else "down", edge="far")
    lines = []
    if found:
        side = "top" if up else "bottom"
        what = f"Gap target: ${_p(found['level'])}, the {side} of the {found['time']:%b %d} gap ({_pct(found['level'], item['price'])})"
        if item["family"] == "pattern":
            s = edges.get("gap_targets", f"{item['tf']}|{item['kind']}|{item['direction']}")
            lines.append(_prob_line(s, what + " · back-test: reached within 20 candles") if s else
                         what + " · not back-tested for this pattern")
        else:
            lines.append(what)
    if not up:
        w = weekly_rsi14(daily, t, cfg)
        below = gp.nearest_target(found_gaps, len(known) - 1, item["price"], "down", edge="near")
        if w is not None and below:
            s = edges.get("weekly_rsi_gap", edges.g3_bucket(w) or "")
            lines.append(_prob_line(s, f"Weekly RSI 14 {w:.0f}: falling days reached the gap below "
                                       f"(${_p(below['level'])}) within 20 days"))
    return lines, found


# ---------------------------------------------------------------- one scan
def _items_for(t: str, tf: str, df: pd.DataFrame, new: set[int], o: dict, cfg: dict) -> tuple[list[dict], list[dict]]:
    """New alerts on candles `new`, plus every breakout in the last RECENT_DAYS (for the daily method)."""
    import scan
    items, recent = [], []
    c = df["close"].to_numpy(float)
    last = candle_close(df.index[-1], tf)
    kinds = tuple(k for k in pt.DEFAULT_KINDS if k != "small_channel" or tf in o["small_tfs"])
    for e in pt.detect(df, start=40, kinds=kinds):
        known = candle_close(e["time"], tf)
        small = is_small_channel(e["kind"])
        # small channels stay out of the daily method's "bullish breakout before entry" warning: that
        # warning was back-tested on the other patterns only
        if known > last - pd.Timedelta(days=RECENT_DAYS) and not small:
            recent.append({"tf": tf, "kind": e["kind"], "direction": e["direction"], "known": known.isoformat(),
                           "level": float(e["level"])})
        if e["i"] in new and e["direction"] in o["directions"]:
            items.append({"family": "pattern", "ticker": t, "tf": tf, "kind": e["kind"], "direction": e["direction"],
                          "i": int(e["i"]), "time": e["time"], "price": float(c[e["i"]]), "level": float(e["level"]),
                          "target": float(e["target"]), "shape": e.get("shape"),
                          "lines": [[float(v) for v in ln] for ln in e.get("lines") or []]})
    if o["setups"]:
        ind = scan.compute_indicators(df, cfg["indicators"])
        for s in su.find(ind):
            d = "bull" if s["direction"] == "long" else "bear"
            if s["i"] in new and d in o["directions"]:
                items.append({"family": "setup", "ticker": t, "tf": tf, "kind": s["kind"], "leg": s["leg"],
                              "side": s["direction"], "direction": d, "i": int(s["i"]), "time": s["time"],
                              "price": float(c[s["i"]]), "entry": float(s["entry"]), "target": float(s["target"]),
                              "stop": float(s["stop"]), "refs": [int(r) for r in s["refs"]]})
    if o["gaps"] and tf == "1d":
        for g in gp.find(df):
            d = "bull" if g["dir"] == "down" else "bear"         # a gap down fills by going up
            if g["i"] in new and d in o["directions"]:
                items.append({"family": "gap", "ticker": t, "tf": tf, "kind": f"gap_{g['dir']}", "direction": d,
                              "i": int(g["i"]), "time": g["time"], "price": float(c[g["i"]]),
                              "bottom": float(g["bottom"]), "top": float(g["top"]),
                              "size": (g["top"] / g["bottom"] - 1) * 100})
    return items, recent


def rate(item: dict) -> tuple[str | None, str]:
    """(verdict, back-test text) for an item."""
    if item["family"] == "pattern":
        return pattern_backtest(item["tf"], item["kind"], item["direction"])
    if item["family"] == "setup":
        return setup_backtest(item["tf"], item["kind"], item["leg"], item["side"])
    bucket = edges.g1_size(item["size"])
    s = edges.get("gaps", f"{item['kind'][4:]}|{bucket}") if bucket else None
    if not s:
        return None, "not in the back-test"
    return s["verdict"], (f"{s['n']} gaps {item['kind'][4:]} of {bucket}: filled within 20 days {s['hit']:.0%} vs "
                          f"{s['random']:.0%} for a random day aiming the same % away"
                          + ("" if verdict_tag(s["verdict"])[0] is False else
                             f" ({'more' if s['more'] else 'less'} likely)") + strength(s))


def title(item: dict) -> str:
    if item["family"] == "pattern":
        name = PATTERN_NAMES.get((item["kind"], item["direction"]), f"{item['kind'].replace('_', ' ')} breakout")
        return (f"{item['shape']} {name}" if item.get("shape") and item["kind"] == "triangle" else name)
    if item["family"] == "setup":
        return f"{SETUP_NAMES.get((item['kind'], item['leg']), item['kind'])} ({item['side']})"
    return f"gap {item['kind'][4:]} {item['size']:.1f}%"


def detail(item: dict) -> str:
    if item["family"] == "pattern":
        word = "above" if item["direction"] == "bull" else "below"
        if is_small_channel(item["kind"]):
            past = (item["target"] - item["price"]) * (1 if word == "above" else -1) <= 0
            return (f"Closed {word} the small channel's {'upper' if word == 'above' else 'lower'} line at "
                    f"${_p(item['level'])} · " + (
                        f"already more than the channel's height past it (${_p(item['target'])})" if past else
                        f"the channel's height from there: ${_p(item['target'])} ({_pct(item['target'], item['price'])})"))
        return (f"Closed {word} {LINE_NAMES.get(item['kind'], 'the pattern')} at ${_p(item['level'])} · "
                f"pattern target ${_p(item['target'])} ({_pct(item['target'], item['price'])})")
    if item["family"] == "setup":
        return (f"Entry ${_p(item['entry'])} at the close · target ${_p(item['target'])} "
                f"({_pct(item['target'], item['entry'])}) · stop ${_p(item['stop'])} ({_pct(item['stop'], item['entry'])})")
    fill = item["top"] if item["kind"] == "gap_down" else item["bottom"]
    return (f"Gap zone ${_p(item['bottom'])}–${_p(item['top'])}, unfilled · fills at ${_p(fill)} "
            f"({_pct(fill, item['price'])})")


def chart_overlay(item: dict, df: pd.DataFrame) -> dict:
    """Lines for snapshot.render, in candle indexes of `df` (cut at the alert candle)."""
    ov = {"lines": [], "hlines": [], "zones": []}
    if item["family"] == "pattern":
        ov["lines"] = [list(ln) for ln in item["lines"]]
        ov["hlines"].append([item["target"], "target", f"target {_p(item['target'])}"])
    elif item["family"] == "setup":
        h, l = df["high"].to_numpy(float), df["low"].to_numpy(float)
        lows_first = item["kind"] in ("higher_low", "hs_bottom")
        pts = [[r, float(l[r] if (k % 2 == 0) == lows_first else h[r])] for k, r in enumerate(item["refs"])]
        ov["lines"] = [[a[0], a[1], b[0], b[1]] for a, b in zip(pts, pts[1:])]
        ov["hlines"] += [[item["target"], "target", f"target {_p(item['target'])}"],
                         [item["stop"], "stop", f"stop {_p(item['stop'])}"]]
    else:
        ov["zones"].append([item["bottom"], item["top"], "new gap"])
    if item.get("gap"):
        ov["zones"].append([item["gap"]["bottom"], item["gap"]["top"], f"open gap {item['gap']['label']}"])
    return ov


def edge_message(item: dict, meta: dict, bt: str, gap_lines: list[str], verdict: str = "edge") -> str:
    bull = item["direction"] == "bull"
    info = meta.get(item["ticker"], {})
    funds = info.get("funds_bull" if bull else "funds_bear", "")
    head = (f"{BADGES.get(verdict, NO_EDGE_BADGE)} **{verdict_tag(verdict)[1]} · {item['tf']} {title(item)}: "
            f"{item['ticker']}** ({info.get('name', item['ticker'])}) · "
            f"${_p(item['price'])} · {_when(item['time'], item['tf'])}")
    return "\n".join([head, detail(item), f"Back-test: {bt}.", *gap_lines,
                      *([f"{'Leveraged' if bull else 'Inverse leveraged'}: **{funds}**"] if funds else []), DISCLAIMER])


def group_name(item: dict) -> str:
    if item["family"] == "gap":
        return f"gap {item['kind'][4:]} {edges.g1_size(item['size']) or ''}".strip()
    return title(item)


FAMILY_ORDER = {"pattern": 0, "setup": 1, "gap": 2}


def no_edge_row(it: dict, verdict: str | None, bt: str, gl: list[str]) -> dict:
    """A no-edge alert as plain values (it can wait in the saved state for the 1h end-of-day message)."""
    return {"tf": it["tf"], "family": it["family"], "group": group_name(it), "direction": it["direction"],
            "ticker": it["ticker"], "time": pd.Timestamp(it["time"]).isoformat(), "price": float(it["price"]),
            "size": float(it["size"]) if it["family"] == "gap" else None, "title": title(it), "detail": detail(it),
            "tag": verdict_tag(verdict)[1], "bt": bt, "extra": gl[0] if gl and it["family"] == "pattern" else ""}


def no_edge_lines(rows: list[dict]) -> list[str]:
    """no_edge_row()s -> two lines per type (timeframe + pattern / setup / gap size): the ETFs, then
    the back-test result they share."""
    import scan
    tf_rank = {tf: k for k, tf in enumerate(scan.TIMEFRAMES)}
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((tf_rank.get(r["tf"], 99), FAMILY_ORDER[r["family"]], r["group"], r["direction"]), []).append(r)
    lines = []
    for key in sorted(groups):
        g = sorted(groups[key], key=lambda r: (r["ticker"], r["time"]))
        r = g[0]
        arrow = ":arrow_up_small:" if r["direction"] == "bull" else ":arrow_down_small:"
        if len(g) == 1:
            extra = f" · {r['extra']}" if r["extra"] else ""
            lines.append(f"• {arrow} {r['tf']} {r['title']}: **{r['ticker']}** ${_p(r['price'])} · {r['detail']}{extra}")
        else:
            names = ", ".join(f"**{x['ticker']}** " + (f"{x['size']:.1f}%" if x["family"] == "gap" else f"${_p(x['price'])}")
                              for x in g)
            lines.append(f"• {arrow} {r['tf']} {r['group']} ({len(g)}): {names}")
        lines.append(f"   _{r['tag']}: {r['bt']}_")
    return lines


def release_held(store: dict, rows: list[dict], o: dict, now: dt.datetime) -> tuple[list[dict], bool]:
    """1h no-edge alerts wait in store["held"] for the day's last 1h candle (one message a day, not
    one an hour). Returns (rows to post now, whether a day of 1h ones is among them)."""
    held = store.setdefault("held", [])
    if not o["hold_1h"]:
        store["held"] = []
        return held + rows, False
    held += [r for r in rows if r["tf"] == "1h"]
    rows = [r for r in rows if r["tf"] != "1h"]
    if not held:
        return rows, False
    import scan
    last = pd.Timestamp(latest_slot(now, "1h"))
    stale = min(pd.Timestamp(r["time"]) for r in held).date() < last.date()
    if last.time() == scan.SESSION_CLOSE or stale or "1h" not in o["timeframes"]:
        store["held"] = []
        return held + rows, True
    return rows, False


def run(store: dict, cfg: dict, scan_result: dict, frames: dict, now: dt.datetime) -> tuple[list[dict], dict]:
    """Alerts for every regular-hours candle that has closed since the last run.
    Returns (notes [{ticker, kind, text, chart}], chart frames {(ticker, tf, 'rth'): indicator frame})."""
    import scan
    o = settings(cfg)
    if not o["enabled"]:
        return [], {}
    tfs = [tf for tf in o["timeframes"] if tf in scan.TIMEFRAMES]
    due = {tf: latest_slot(now, tf) for tf in tfs}
    due = {tf: s for tf, s in due.items() if s and store["slots"].get(tf) != s}
    notes, chart_frames, no_edge = [], {}, []
    meta = {r["ticker"]: {"name": r.get("name", r["ticker"]),
                          "funds_bull": ", ".join(f"{e['ticker']} ({abs(e['leverage']):g}x)" for e in r.get("trade_bull", [])
                                                  if e.get("leverage") is not None),
                          "funds_bear": ", ".join(f"{e['ticker']} ({abs(e['leverage']):g}x)" for e in r.get("trade_bear", [])
                                                  if e.get("leverage") is not None)}
            for r in scan_result.get("results", [])}
    tickers = sorted(meta)
    if due and tickers:
        need = sorted(set(due) | {"1d"})              # daily candles: gap targets and weekly RSI
        candles, errors = rth_candles(tickers, need, cfg, frames, scan_result.get("source", cfg["data"].get("source")))
        for e in errors:
            print(f"{now:%Y-%m-%d %H:%M} pattern alerts: {e}", flush=True, file=sys.stderr)
        max_jump = float(cfg["data"].get("max_bar_change", 0.4))
        items = []
        for (t, tf), raw in candles.items():
            if tf not in due:
                continue
            df = _finished(_trim_jumps(raw, max_jump), tf, now)
            if len(df) < 60:
                continue
            key = f"{t}|{tf}"
            last_seen = store["seen"].get(key)
            n = len(df)
            if last_seen is None:          # first sight: start from here (no backlog of old breakouts)
                new = set()
            else:
                ls = pd.Timestamp(last_seen)
                new = {j for j in range(max(40, n - 1 - o["max_late"]), n) if df.index[j] > ls}
            got, recent = _items_for(t, tf, df, new, o, cfg)
            store["seen"][key] = df.index[-1].isoformat()
            store["recent"][t] = [r for r in store["recent"].get(t, []) if r["tf"] != tf] + recent
            daily = _finished(candles[(t, "1d")], "1d", now) if (t, "1d") in candles else None
            for it in got:
                it["df"] = df
                it["daily"] = daily
            items += got
        for tf, s in due.items():
            store["slots"][tf] = s
        posted = set(store["posted"])
        for it in sorted(items, key=lambda x: (x["time"], x["ticker"])):
            pkey = "|".join(str(x) for x in (it["ticker"], it["tf"], it["family"], it["kind"], it.get("leg", ""),
                                              it["direction"], it["time"]))
            if pkey in posted:
                continue
            store["posted"].append(pkey)
            posted.add(pkey)
            verdict, bt = rate(it)
            gl, tgt = gap_context(it, it["daily"], cfg) if it["family"] != "gap" else ([], None)
            if tgt:
                it["gap"] = {"bottom": float(tgt["bottom"]), "top": float(tgt["top"]), "label": f"{tgt['time']:%b %d}"}
            edge, tag = verdict_tag(verdict)
            # a small channel is drawn even with no edge: its own post and chart, tagged as what it is
            drawn = it["family"] == "pattern" and is_small_channel(it["kind"]) and o["small_charts"] and o["no_edge"]
            if edge or drawn:
                df = it["df"].iloc[:it["i"] + 1]
                fkey = (it["ticker"], it["tf"], "rth")
                if fkey not in chart_frames:
                    chart_frames[fkey] = scan.compute_indicators(it["df"], cfg["indicators"])
                fill = "" if it["family"] != "gap" else (" · FILL ABOVE" if it["kind"] == "gap_down" else " · FILL BELOW")
                chart = None if not o["charts"] else {
                    "ticker": it["ticker"], "timeframe": it["tf"], "direction": it["direction"],
                    "level": f"{title(it).upper()} · {tag}", "headline": f"{title(it).upper()}{fill} · {tag}",
                    "name": meta[it["ticker"]]["name"],
                    "funds": meta[it["ticker"]]["funds_bull" if it["direction"] == "bull" else "funds_bear"],
                    "frame_key": list(fkey), "upto": it["i"], "overlay": chart_overlay(it, df),
                    "note": "alert candle"}
                notes.append({"ticker": it["ticker"], "kind": f"{it['family']}:{it['kind']}", "edge": edge,
                              "verdict": verdict, "text": edge_message(it, meta, bt, gl, verdict), "chart": chart})
            else:
                no_edge.append(no_edge_row(it, verdict, bt, gl))
    no_edge, day_1h = release_held(store, no_edge, o, now)
    if no_edge and o["no_edge"]:
        tf_list = [tf + (" (all day)" if tf == "1h" and day_1h else "") for tf in scan.TIMEFRAMES
                   if tf in {r["tf"] for r in no_edge}]
        notes.append({"ticker": "", "kind": "no_edge", "edge": False, "chart": None, "lines": len(no_edge),
                      "text": "\n".join([
            f":white_circle: **No edge in the back-test: {len(no_edge)} pattern / setup / gap alert"
            f"{'s' if len(no_edge) != 1 else ''}** · {' + '.join(tf_list)} candles · {now:%a %b %d %H:%M} ET",
            *no_edge_lines(no_edge), "",
            "_These did no better than an average candle (or a random entry) in the 2022-2026 back-test on the "
            "scanner's ETFs; listed so you can see them. Screening only, not financial advice._"])})
    if o["weekly"]:
        w = weekly_digest(store, cfg, tickers, now)
        if w:
            text, charts = w
            notes.append({"ticker": "", "kind": "weekly", "edge": False, "chart": None, "text": text})
            for c in charts if o["charts"] else []:
                fkey = (c["ticker"], "1wk", "weekly")
                chart_frames[fkey] = scan.compute_indicators(c["weeks"], cfg["indicators"])
                wtag = verdict_tag(c["verdict"])[1]
                notes.append({"ticker": c["ticker"], "kind": "weekly:" + c["name"], "edge": True, "text": c["text"],
                              "verdict": c["verdict"],
                              "chart": {"ticker": c["ticker"], "timeframe": "1wk",
                                        "direction": "bull" if c["bull"] else "bear",
                                        "level": f"WEEKLY · {wtag}", "headline": f"WEEKLY · CLOSED {closed_where(c['name']).upper()} · {wtag}",
                                        "name": meta.get(c["ticker"], {}).get("name", c["ticker"]),
                                        "funds": meta.get(c["ticker"], {}).get("funds_bull" if c["bull"] else "funds_bear", ""),
                                        "frame_key": list(fkey), "upto": None, "overlay": c["overlay"], "bars": 156,
                                        "note": "week ending " + f"{c['weeks'].index[-1]:%b %d}"}})
    return notes, chart_frames


# ---------------------------------------------------------------- weekly channels / wedges
def last_friday_close(now: dt.datetime) -> dt.datetime:
    import scan
    day = now.date()
    while True:
        if day.weekday() == 4:
            close = dt.datetime.combine(day, scan.SESSION_CLOSE, tzinfo=scan.ET)
            if close <= now:
                return close
        day -= dt.timedelta(days=1)


def weekly_fit(daily: pd.DataFrame, week_end: dt.date) -> dict | None:
    """The back-test's weekly groups for the week ending `week_end` (daily candles -> W-FRI weeks),
    with the weekly candles and the fitted channel / wedge (for the chart)."""
    import trendlines as tl
    wk = daily[["open", "high", "low", "close", "volume"]].resample("W-FRI").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    wk = wk[[d.date() <= week_end for d in wk.index]]
    if len(wk) < 120:
        return None
    part = wk.iloc[-(WEEKS_FIT + 1):]
    ch, wd = tl.channels(part, top=1), tl.wedges(part, top=1)
    groups = edges.weekly_group(ch[0]["where"] if ch else None, ("up" if ch[0]["upper"][0] > 0 else "down") if ch else "",
                                wd[0]["kind"] if wd else "", wd[0]["where"] if wd else None)
    return {"groups": groups, "weeks": wk, "offset": len(wk) - len(part), "n": len(part),
            "channel": ch[0] if ch else None, "wedge": wd[0] if wd else None}


def weekly_state(daily: pd.DataFrame, week_end: dt.date) -> list[str]:
    fit = weekly_fit(daily, week_end)
    return fit["groups"] if fit else []


def weekly_overlay(fit: dict, group: str) -> dict:
    """The wedge (or channel) behind `group` as two lines, in candle indexes of fit["weeks"]."""
    shape = fit["wedge"] if "wedge" in group else fit["channel"]
    ov = {"lines": [], "hlines": [], "zones": []}
    if not shape:
        return ov
    a, z, off = int(shape["start"]), fit["n"] - 1, fit["offset"]
    close = fit["weeks"]["close"].to_numpy(float)[off:]
    for s, b in (shape["upper"], shape["lower"]):
        # start where the line first runs near price (a steep line projected back can go below zero)
        j = next((j for j in range(a, z + 1) if abs(s * j + b - close[j]) <= 0.35 * close[j]), a)
        ov["lines"].append([j + off, float(s * j + b), z + off, float(s * z + b)])
    return ov


def weekly_digest(store: dict, cfg: dict, tickers: list[str], now: dt.datetime) -> str | None:
    """Once a week, after Friday's close: every ETF's weekly channel / wedge position, grouped,
    each group flagged by what the next 3 weeks did in the back-test (edges.WEEK_HORIZON)."""
    import scan
    week = last_friday_close(now)
    key = week.date().isoformat()
    w = store["weekly"]
    if w.get("done") == key or not tickers:
        return None
    tried = w.get("tried")
    if tried and w.get("tried_for") == key and now - dt.datetime.fromisoformat(tried) < dt.timedelta(hours=2):
        return None
    w.update(tried=now.isoformat(timespec="seconds"), tried_for=key)
    groups: dict[str, list[str]] = {}
    fits: dict[str, dict] = {}
    failed = 0
    for t in tickers:
        try:
            d = scan.clean_bars(scan.fetch_yfinance(t, "1d", "10y", False))
        except Exception:
            failed += 1
            continue
        fit = weekly_fit(d, week.date())
        if not fit:
            continue
        fits[t] = fit
        for g in fit["groups"]:
            groups.setdefault(g, []).append(t)
    if failed > len(tickers) // 2:
        return None                      # Yahoo down: try again in 2 hours
    w["done"] = key
    base = edges.get("weekly", "all weeks")
    lines = [f":calendar: **Weekly channels and wedges · where each ETF closed on {week:%a %b %d}**"
             + (f"\nBack-test, for comparison: across all {base['n']:,} past weeks, price moved {base['fwd']:+.1f}% "
                f"on average over the next {base['weeks']} weeks and was higher {base['up']:.0%} of the time." if base else "")]
    rows = []
    for name, _ in edges.WEEKLY_GROUPS:
        if name not in groups:
            continue
        s = edges.get("weekly", name)
        v = s["verdict"] if s else None
        edge, tag = verdict_tag(v)
        rows.append(({"edge": 0, "weak": 1}.get(v, 2),
                     f"• {BADGES[v] + ' **' + tag + '**' if edge else ':white_circle: ' + tag} · "
                     f"closed {closed_where(name)}: **{', '.join(sorted(groups[name]))}** · "
                     + (weekly_stat(s) + strength(s) if s else "not back-tested")))
    if not rows:
        return None
    lines += [r for _, r in sorted(rows, key=lambda x: x[0])]
    lines += ["", "_Weekly lines fitted on the last 7 years (trendlines.py). Screening only, not financial advice._"]
    return "\n".join(lines), weekly_charts(groups, fits, base, week)


WEEKLY_MAX_CHARTS = 12


def closed_where(name: str) -> str:
    """A weekly group as where Friday's close sat: 'below the channel (up channel)' -> 'below a rising channel'."""
    ch = "a rising channel" if "(up channel)" in name else "a falling channel"
    return {
        "below the channel": f"below {ch}", "above the channel": f"above {ch}",
        "channel bottom quarter": f"in the bottom quarter of {ch}", "channel middle": f"in the middle of {ch}",
        "channel top quarter": f"in the top quarter of {ch}",
        "in a rising wedge": "inside a rising wedge", "broke below a rising wedge": "below a rising wedge",
        "in a falling wedge": "inside a falling wedge", "broke above a falling wedge": "above a falling wedge",
    }.get(name.split(" (")[0], name)


def weekly_stat(s: dict) -> str:
    return (f"after the {s['n']:,} past weeks that closed there, price moved {s['fwd']:+.1f}% on average "
            f"over the next {s['weeks']} weeks and was higher {s['up']:.0%} of the time")


def weekly_charts(groups: dict, fits: dict, base: dict | None, week: dt.datetime) -> list[dict]:
    """One chart note per ETF in an EDGE weekly group (an ETF in two EDGE groups gets one note listing
    both, charted with the first): weekly candles with the wedge / channel lines."""
    per: dict[str, list[tuple[str, dict]]] = {}
    for name, _ in edges.WEEKLY_GROUPS:
        s = edges.get("weekly", name)
        if name in groups and s and verdict_tag(s["verdict"])[0]:
            for t in groups[name]:
                per.setdefault(t, []).append((name, s))
    out = []
    vs = (f" (all weeks: {base['fwd']:+.1f}%, higher {base['up']:.0%} of the time)" if base else "")
    for t in sorted(per)[:WEEKLY_MAX_CHARTS]:
        per[t].sort(key=lambda x: x[1]["verdict"] != "edge")          # the strongest first: it's charted
        fit, (name, s) = fits[t], per[t][0]
        bull = base is None or s["fwd"] >= base["fwd"]
        lines = [f"{BADGES[s['verdict']]} **{verdict_tag(s['verdict'])[1]} · weekly · {t} closed "
                 f"{' and '.join(closed_where(n) for n, _ in per[t])}** · "
                 f"Friday {week:%b %d} close ${_p(float(fit['weeks']['close'].iloc[-1]))}"]
        lines += [f"Back-test{f' ({closed_where(n)})' if len(per[t]) > 1 else ''}: {weekly_stat(g)}{vs}{strength(g)}."
                  for n, g in per[t]]
        out.append({"ticker": t, "name": name, "bull": bull, "weeks": fit["weeks"], "verdict": s["verdict"],
                    "overlay": weekly_overlay(fit, name), "text": "\n".join(lines + [DISCLAIMER])})
    return out


def recent_bullish(store: dict, ticker: str, before: dt.datetime, days: int = 7) -> list[dict]:
    """Bullish daily / 4h breakouts known in the `days` before `before` (the daily method's warning)."""
    out = []
    for r in store.get("recent", {}).get(ticker, []):
        k = pd.Timestamp(r["known"])
        if r["direction"] == "bull" and r["tf"] in ("1d", "4h") and before - dt.timedelta(days=days) < k <= before:
            out.append(r)
    return sorted(out, key=lambda r: r["known"])
