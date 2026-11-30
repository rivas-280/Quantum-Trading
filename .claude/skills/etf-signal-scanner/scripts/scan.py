#!/usr/bin/env python3
"""Multi-timeframe ETF confluence scanner: RSI + StochRSI + MACD + Bollinger.

Bullish setup (look at the leveraged bull ETFs):
  * RSI(7) and RSI(14) below 30
  * StochRSI(3,3,14,14) %K/%D below 30
  * MACD(8,21,5) line about to cross ABOVE its signal line (or just did)
  * A candle pierces BELOW the lower Bollinger Band (20, 2)

Bearish setup (look at the inverse leveraged ETFs): the mirror image -
  RSI / StochRSI above 70, MACD about to cross BELOW signal, candle pierces
  ABOVE the upper band.

Every ticker is evaluated on each timeframe in data.timeframes (default
1h, 2h, 4h, 1d). When any timeframe triggers, the alert shows all of them.
2h/4h bars are built from 1h bars anchored to the 09:30 ET open.

All thresholds, lengths, timeframes and the universe live in ../config.yaml.

Usage:
  python3 scan.py                 # one scan, human-readable output
  python3 scan.py --json          # one scan, JSON (what the Claude skill reads)
  python3 scan.py --loop          # scan forever every interval_minutes
  python3 scan.py --force         # ignore market-hours gate
  python3 scan.py --tickers SPY,QQQ --timeframes 1h,1d --all
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import socket
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml

SKILL_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = SKILL_DIR / "config.yaml"
STATE_FILE = SKILL_DIR / "state" / "last_scan.json"
STATUS_FILE = SKILL_DIR / "state" / "status.json"
CONTROL_FILE = SKILL_DIR / "state" / "control.json"      # written by the dashboard: pause / scan now / tickers
DASHBOARD_FILE = SKILL_DIR / "state" / "dashboard.json"  # written by --loop: heartbeat + last check
WEBHOOK_FILE = SKILL_DIR / "slack_webhook_url.txt"   # git-ignored; or set SLACK_WEBHOOK_URL
ET = ZoneInfo("America/New_York")
SESSION_OPEN = dt.time(9, 30)        # regular trading hours
SESSION_CLOSE = dt.time(16, 0)
EXT_OPEN = dt.time(4, 0)             # pre-market start / post-market end
EXT_CLOSE = dt.time(20, 0)

# timeframe -> (interval to download, minutes per bar, resample from download?)
TIMEFRAMES = {
    "1m": ("1m", 1, False), "2m": ("2m", 2, False), "5m": ("5m", 5, False),
    "15m": ("15m", 15, False), "30m": ("30m", 30, False),
    "1h": ("60m", 60, False), "60m": ("60m", 60, False),
    "2h": ("60m", 120, True), "3h": ("60m", 180, True), "4h": ("60m", 240, True),
    "1d": ("1d", 1440, False),
}
# history to download per interval (valid for both Yahoo and yfinance)
AUTO_RANGE = {"1m": "5d", "2m": "1mo", "5m": "1mo", "15m": "60d", "30m": "60d",
              "60m": "1y", "1d": "2y"}


def session_hours(data_cfg: dict) -> tuple[dt.time, dt.time]:
    """Intraday session the candles cover: 04:00-20:00 with extended hours, else 09:30-16:00."""
    return (EXT_OPEN, EXT_CLOSE) if data_cfg.get("include_prepost") else (SESSION_OPEN, SESSION_CLOSE)


def timeframe_plan(tf: str, data_cfg: dict) -> tuple[str, int, bool]:
    """(interval to download, minutes per bar, resample?) for a timeframe.

    With extended hours, Yahoo's 60m bars mix clock hours (04:00...09:00) with
    09:30-anchored ones, so 1h/2h/3h/4h are built from 15m bars on the clock,
    anchored to 04:00 like TradingView's extended-hours charts."""
    interval, minutes, derived = TIMEFRAMES[tf]
    if data_cfg.get("include_prepost") and 60 <= minutes < 1440:
        return "15m", minutes, True
    return interval, minutes, derived

# =========================================================================
# Indicators (TradingView-compatible definitions, pure pandas)
# =========================================================================

def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()


def rma(series: pd.Series, length: int) -> pd.Series:
    """Wilder's moving average, seeded with an SMA like TradingView's ta.rma."""
    values = series.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    valid = np.flatnonzero(~np.isnan(values))
    if len(valid) < length:
        return pd.Series(out, index=series.index)
    start = valid[0]
    seed_end = start + length
    if np.isnan(values[start:seed_end]).any():
        return pd.Series(out, index=series.index)
    out[seed_end - 1] = values[start:seed_end].mean()
    alpha = 1.0 / length
    for i in range(seed_end, len(values)):
        v = values[i]
        out[i] = out[i - 1] if np.isnan(v) else alpha * v + (1 - alpha) * out[i - 1]
    return pd.Series(out, index=series.index)


def rsi(close: pd.Series, length: int) -> pd.Series:
    delta = close.diff()
    avg_gain = rma(delta.clip(lower=0), length)
    avg_loss = rma(-delta.clip(upper=0), length)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = 100 - 100 / (1 + avg_gain / avg_loss)
    value = value.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    value = value.mask((avg_loss == 0) & (avg_gain == 0), 50.0)
    return value


def stoch_rsi(close: pd.Series, smooth_k: int = 3, smooth_d: int = 3,
              rsi_length: int = 14, stoch_length: int = 14) -> tuple[pd.Series, pd.Series]:
    r = rsi(close, rsi_length)
    lowest = r.rolling(stoch_length).min()
    highest = r.rolling(stoch_length).max()
    span = (highest - lowest).replace(0, np.nan)
    stoch = 100 * (r - lowest) / span
    k = stoch.rolling(smooth_k).mean()
    d = k.rolling(smooth_d).mean()
    return k, d


def macd(close: pd.Series, fast: int = 8, slow: int = 21,
         signal: int = 5) -> tuple[pd.Series, pd.Series, pd.Series]:
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def bollinger(close: pd.Series, length: int = 20,
              stddev: float = 2.0) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid = close.rolling(length).mean()
    sd = close.rolling(length).std(ddof=0)  # population stdev, as TradingView
    return mid - stddev * sd, mid, mid + stddev * sd


def compute_indicators(df: pd.DataFrame, ind_cfg: dict) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    for length in ind_cfg["rsi"]["lengths"]:
        out[f"rsi{length}"] = rsi(close, int(length))
    s = ind_cfg["stochrsi"]
    out["stoch_k"], out["stoch_d"] = stoch_rsi(
        close, int(s["smooth_k"]), int(s["smooth_d"]),
        int(s["rsi_length"]), int(s["stoch_length"]))
    m = ind_cfg["macd"]
    out["macd"], out["macd_signal"], out["macd_hist"] = macd(
        close, int(m["fast"]), int(m["slow"]), int(m["signal"]))
    b = ind_cfg["bollinger"]
    out["bb_lower"], out["bb_mid"], out["bb_upper"] = bollinger(
        close, int(b["length"]), float(b["stddev"]))
    return out


def min_bars_needed(ind_cfg: dict) -> int:
    s, m, b = ind_cfg["stochrsi"], ind_cfg["macd"], ind_cfg["bollinger"]
    return max(
        int(s["rsi_length"]) + int(s["stoch_length"]) + int(s["smooth_k"]) + int(s["smooth_d"]),
        3 * int(m["slow"]) + int(m["signal"]),   # EMA warm-up
        int(b["length"]),
        3 * max(int(x) for x in ind_cfg["rsi"]["lengths"]),
    ) + 5


# =========================================================================
# Signal evaluation
# =========================================================================

def macd_cross_state(hist: pd.Series, direction: str, rules: dict) -> dict:
    """Is MACD about to cross (or has it just crossed) its signal line?

    Works on the histogram h = MACD - signal. For a bullish cross h goes from
    negative to positive; bearish is the mirror, so we flip the sign and use
    the same logic.
    """
    conv = int(rules.get("converging_bars", 2))
    lookahead = float(rules.get("lookahead_bars", 2))
    max_since = int(rules.get("max_bars_since_cross", 1))

    h = hist.dropna().to_numpy(dtype=float)
    if len(h) < max(conv, max_since) + 2:
        return {"met": False, "state": "insufficient_data"}
    x = h if direction == "bull" else -h

    # 1) Crossed within the last `max_since` bars and still on the new side?
    for since in range(0, max_since + 1):
        i = len(x) - 1 - since
        if i < 1:
            break
        if x[i] > 0 and x[i - 1] <= 0:
            if (x[i:] > 0).all():
                return {"met": True, "state": "crossed", "bars_since_cross": since}
            break

    # 2) Still on the wrong side but converging fast enough?
    if x[-1] < 0:
        steps = np.diff(x[-(conv + 1):])
        if len(steps) == conv and (steps > 0).all():
            bars_to_cross = -x[-1] / steps[-1]
            return {
                "met": bool(bars_to_cross <= lookahead),
                "state": "approaching",
                "bars_to_cross": round(float(bars_to_cross), 2),
            }
        return {"met": False, "state": "diverging"}
    return {"met": False, "state": "already_crossed"}


def _recent(mask: pd.Series, window: int) -> bool:
    return bool(mask.iloc[-window:].fillna(False).astype(bool).any())


def evaluate_direction(df: pd.DataFrame, direction: str, cfg: dict) -> dict:
    rules = cfg["rules"]
    window = max(1, int(rules.get("window_bars", 3)))
    rsi_lengths = [int(x) for x in cfg["indicators"]["rsi"]["lengths"]]
    bull = direction == "bull"
    conditions: dict[str, bool] = {}
    details: dict[str, object] = {}

    r = rules["rsi"]
    if r.get("enabled", True):
        level = float(r["oversold"] if bull else r["overbought"])
        masks = [(df[f"rsi{n}"] < level) if bull else (df[f"rsi{n}"] > level) for n in rsi_lengths]
        combined = masks[0]
        for mk in masks[1:]:
            combined = (combined & mk) if r.get("require", "all") == "all" else (combined | mk)
        conditions["rsi"] = _recent(combined, window)

    s = rules["stochrsi"]
    if s.get("enabled", True):
        level = float(s["oversold"] if bull else s["overbought"])
        cmp = (lambda col: df[col] < level) if bull else (lambda col: df[col] > level)
        line = s.get("line", "both")
        if line == "k":
            mask = cmp("stoch_k")
        elif line == "d":
            mask = cmp("stoch_d")
        else:
            mask = cmp("stoch_k") & cmp("stoch_d")
        conditions["stochrsi"] = _recent(mask, window)

    m = rules["macd"]
    if m.get("enabled", True):
        state = macd_cross_state(df["macd_hist"], direction, m)
        conditions["macd"] = state["met"]
        details["macd"] = state

    b = rules["bollinger"]
    if b.get("enabled", True):
        mode = b.get("mode", "touch")
        if bull:
            if mode == "close":
                mask = df["close"] < df["bb_lower"]
            elif mode == "cross":
                mask = (df["close"] < df["bb_lower"]) & (df["close"].shift() >= df["bb_lower"].shift())
            else:
                mask = df["low"] < df["bb_lower"]
        else:
            if mode == "close":
                mask = df["close"] > df["bb_upper"]
            elif mode == "cross":
                mask = (df["close"] > df["bb_upper"]) & (df["close"].shift() <= df["bb_upper"].shift())
            else:
                mask = df["high"] > df["bb_upper"]
        pierced = _recent(mask, window)
        if b.get("counts", True):
            conditions["bollinger"] = pierced
        else:                            # information only: shown in alerts, not one of the conditions
            details["bollinger"] = pierced

    met = sum(conditions.values())
    enabled = len(conditions)
    sig_min = min(int(rules.get("signal_min_conditions", 4)), enabled)
    watch_min = int(rules.get("watch_min_conditions", 3))
    level = None
    if enabled and met >= sig_min:
        level = "SIGNAL"
    elif enabled and met >= watch_min:
        level = "WATCH"
    return {"level": level, "met": met, "enabled": enabled,
            "conditions": conditions, "details": details}


def _num(v) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else round(f, 4)


def analyze(df: pd.DataFrame, cfg: dict) -> dict:
    ind = compute_indicators(df, cfg["indicators"])
    last = ind.iloc[-1]
    snapshot = {col: _num(last[col]) for col in ind.columns
                if col not in ("open", "volume")}
    return {
        "last_bar": ind.index[-1].isoformat(),
        "bars": len(ind),
        "price": _num(last["close"]),
        "indicators": snapshot,
        "bull": evaluate_direction(ind, "bull", cfg),
        "bear": evaluate_direction(ind, "bear", cfg),
    }


# =========================================================================
# Data
# =========================================================================

def fetch_yahoo(ticker: str, interval: str, history_range: str,
                prepost: bool, session) -> pd.DataFrame:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    params = {"interval": interval, "range": history_range,
              "includePrePost": "true" if prepost else "false"}
    headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) etf-signal-scanner/1.0"}
    resp = session.get(url, params=params, headers=headers, timeout=20)
    resp.raise_for_status()
    chart = resp.json().get("chart", {})
    if chart.get("error"):
        raise RuntimeError(chart["error"].get("description", str(chart["error"])))
    result = (chart.get("result") or [None])[0]
    if not result or not result.get("timestamp"):
        raise RuntimeError("no data returned")
    quote = result["indicators"]["quote"][0]
    idx = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert(ET)
    return pd.DataFrame({k: quote.get(k) for k in ("open", "high", "low", "close", "volume")},
                        index=idx)


def fetch_yfinance(ticker: str, interval: str, history_range: str, prepost: bool) -> pd.DataFrame:
    import yfinance as yf
    df = yf.Ticker(ticker).history(period=history_range, interval=interval,
                                   prepost=prepost, auto_adjust=False)
    if df.empty:
        raise RuntimeError(f"no {interval} data returned")
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
    df.index = df.index.tz_convert(ET) if df.index.tz else df.index.tz_localize(ET)
    return df


def fetch_csv(ticker: str, csv_dir: Path) -> pd.DataFrame:
    """<TICKER>.csv with intraday bars; every timeframe is resampled from it."""
    path = csv_dir / f"{ticker}.csv"
    if not path.exists():
        raise RuntimeError(f"missing {path}")
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    time_col = next((c for c in ("datetime", "date", "time", "timestamp") if c in df.columns),
                    df.columns[0])
    idx = pd.to_datetime(df[time_col], utc=True).dt.tz_convert(ET)
    return df.set_index(pd.DatetimeIndex(idx))[["open", "high", "low", "close", "volume"]]


def clean_bars(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.astype(float)


_AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


def resample_session(df: pd.DataFrame, minutes: int, anchor: dt.time = SESSION_OPEN) -> pd.DataFrame:
    """Group bars into `minutes`-long bars anchored at `anchor` each day
    (regular hours: 4h = 09:30-13:30 and 13:30-16:00, like TradingView;
    extended hours anchor at 04:00), or one bar per day when minutes >= 1440."""
    if df.empty:
        return df
    day = df.index.normalize()
    if minutes >= 1440:
        key = day
    else:
        start = anchor.hour * 60 + anchor.minute
        since_open = (df.index.hour * 60 + df.index.minute) - start
        bucket = np.floor_divide(np.asarray(since_open), minutes)
        offset = start + bucket * minutes
        key = day + pd.to_timedelta(offset, unit="m")
    out = df.groupby(key).agg(_AGG)
    out.index = pd.DatetimeIndex(out.index).tz_convert(ET) if out.index.tz else out.index
    return out.dropna(subset=["close"])


def check_price_jumps(bars: pd.DataFrame, max_change: float, lookback: int = 250) -> None:
    """Refuse data with an implausible close-to-close jump (typically a split
    the feed has only partly adjusted), instead of computing bogus signals."""
    if not max_change or len(bars) < 2:
        return
    change = bars["close"].iloc[-lookback:].pct_change().abs()
    worst = change.idxmax() if change.notna().any() else None
    if worst is not None and change[worst] > max_change:
        raise RuntimeError(f"close jumps {change[worst]:.0%} at {worst:%Y-%m-%d %H:%M}; "
                           "likely an unadjusted split in the data feed, skipped")


def bar_end(start: pd.Timestamp, timeframe: str, session_close: dt.time = SESSION_CLOSE) -> dt.datetime:
    minutes = TIMEFRAMES[timeframe][1]
    if minutes >= 1440:   # daily candles are regular-session only
        return dt.datetime.combine(start.date(), SESSION_CLOSE, tzinfo=ET)
    close = dt.datetime.combine(start.date(), session_close, tzinfo=ET)
    end = start.to_pydatetime() + dt.timedelta(minutes=minutes)
    # session-anchored bars stop at the close (e.g. the 15:30 1h bar, 13:30 4h bar)
    return min(end, close) if start.time() < session_close else end


def drop_forming_bar(df: pd.DataFrame, timeframe: str, now: dt.datetime,
                     session_close: dt.time = SESSION_CLOSE) -> pd.DataFrame:
    if df.empty:
        return df
    return df.iloc[:-1] if now < bar_end(df.index[-1], timeframe, session_close) else df


# =========================================================================
# Universe
# =========================================================================

def _etfs(spec, inverse: bool) -> list[dict]:
    """Accept {TICKER: leverage} or [TICKER, ...] and label each fund."""
    items = spec.items() if isinstance(spec, dict) else ((t, None) for t in (spec or []))
    out = []
    for ticker, lev in items:
        lev = None if lev is None else -abs(float(lev)) if inverse else abs(float(lev))
        out.append({"ticker": ticker, "leverage": lev,
                    "type": "inverse leveraged" if inverse else "leveraged"})
    return out


def describe_etf(e: dict) -> str:
    if e.get("leverage") is None:
        return f"{e['ticker']} ({e['type']})"
    return f"{e['ticker']} ({abs(e['leverage']):g}x {e['type']})"


def build_targets(cfg: dict, only: set[str] | None) -> list[dict]:
    mode = cfg.get("scan_targets", "underlying")
    targets: list[dict] = []
    seen: set[str] = set()

    def add(ticker, **meta):
        if ticker in seen or (only and ticker not in only):
            return
        seen.add(ticker)
        targets.append({"ticker": ticker, **meta})

    for entry in cfg["universe"]:
        u = entry["underlying"]
        bulls, bears = _etfs(entry.get("bull"), False), _etfs(entry.get("bear"), True)
        name = entry.get("name", u)
        if mode in ("underlying", "both"):
            add(u, name=name, role="underlying", underlying=u,
                trade_bull=bulls, trade_bear=bears)
        if mode in ("leveraged", "both"):
            for e in bulls:   # bull ETF rising -> it; falling -> the inverse funds
                add(e["ticker"], name=f"{name} ({describe_etf(e)})", role="leveraged",
                    underlying=u, trade_bull=[e], trade_bear=bears)
            for e in bears:   # inverse ETF rising == underlying falling
                add(e["ticker"], name=f"{name} ({describe_etf(e)})", role="inverse",
                    underlying=u, trade_bull=[e], trade_bear=bulls)
    if only:
        for t in sorted(only - seen):  # ad-hoc tickers not in the universe
            add(t, name=t, role="adhoc", underlying=t, trade_bull=[], trade_bear=[])
    return targets


# =========================================================================
# Scan
# =========================================================================

def market_is_open(now: dt.datetime, extended: bool = False) -> bool:
    """Weekday 09:30-16:05 ET, or 04:00-20:05 with extended hours."""
    now = now.astimezone(ET)
    if now.weekday() >= 5:
        return False
    open_, close = (EXT_OPEN, EXT_CLOSE) if extended else (SESSION_OPEN, SESSION_CLOSE)
    last = (dt.datetime.combine(now.date(), close) + dt.timedelta(minutes=5)).time()
    return open_ <= now.time() <= last


def configured_timeframes(data_cfg: dict) -> list[str]:
    tfs = data_cfg.get("timeframes") or [data_cfg.get("timeframe", "1h")]
    if isinstance(tfs, str):
        tfs = [t.strip() for t in tfs.split(",") if t.strip()]
    bad = [t for t in tfs if t not in TIMEFRAMES]
    if bad:
        raise SystemExit(f"Unsupported timeframe(s) {bad}; use any of {list(TIMEFRAMES)}")
    return list(dict.fromkeys(tfs))


def load_bars(ticker: str, timeframes: list[str], data_cfg: dict, session,
              prefetched: dict | None = None) -> dict[str, pd.DataFrame]:
    """Download each needed interval once and build every timeframe from it.
    With source: webull every timeframe is Webull's own candle series
    (`prefetched` = {timeframe: {TICKER: bars}} from one batched download)."""
    source = data_cfg.get("source", "yfinance")
    prepost = bool(data_cfg.get("include_prepost", False))
    if source == "webull":
        import webull_source as wb
        out = {}
        for tf in timeframes:
            src = tf if tf in wb.TIMESPANS else "1h"      # e.g. 3h: built from Webull's 1h candles
            got = (prefetched or {}).get(src)
            if got is None:
                got = wb.fetch_bars([ticker], src, int(data_cfg.get("webull_bars", 600)), prepost)
            bars = got.get(ticker.upper())
            if bars is None or bars.empty:
                raise RuntimeError(f"Webull returned no {src} candles")
            bars = clean_bars(bars)
            out[tf] = bars if src == tf else resample_session(bars, TIMEFRAMES[tf][1], session_hours(data_cfg)[0])
        return out
    ranges = data_cfg.get("history_range", "auto")
    anchor = session_hours(data_cfg)[0]
    if source == "csv":
        base = clean_bars(fetch_csv(ticker, (SKILL_DIR / data_cfg.get("csv_dir", "./data")).resolve()))
        if not prepost:   # keep only regular-hours bars
            t = base.index.time
            base = base[(t >= SESSION_OPEN) & (t < SESSION_CLOSE)]
        return {tf: resample_session(base, TIMEFRAMES[tf][1], anchor) for tf in timeframes}
    downloads: dict[str, pd.DataFrame] = {}
    out = {}
    for tf in timeframes:
        interval, minutes, derived = timeframe_plan(tf, data_cfg)
        if interval not in downloads:
            rng = AUTO_RANGE.get(interval, "1y") if ranges == "auto" else (
                ranges.get(interval, AUTO_RANGE.get(interval, "1y")) if isinstance(ranges, dict) else ranges)
            if source == "yahoo":
                raw = fetch_yahoo(ticker, interval, rng, prepost, session)
                time.sleep(float(data_cfg.get("request_pause_seconds", 0.25)))
            elif source == "yfinance":
                raw = fetch_yfinance(ticker, interval, rng, prepost)
            else:
                raise SystemExit(f"Unknown data source {source!r}")
            downloads[interval] = clean_bars(raw)
        bars = downloads[interval]
        out[tf] = resample_session(bars, minutes, anchor) if derived else bars
    return out


def prefetch_webull(tickers: list[str], timeframes: list[str], data_cfg: dict) -> tuple[dict | None, str | None]:
    """Download every ticker's candles from Webull in a few batched requests.
    Returns ({timeframe: {TICKER: bars}}, None), or (None, why it failed)."""
    try:
        import webull_source as wb
    except ImportError as exc:                    # SDK missing
        return None, f"{type(exc).__name__}: {exc}"
    try:
        count = int(data_cfg.get("webull_bars", 600))
        prepost = bool(data_cfg.get("include_prepost", False))
        wanted = list(dict.fromkeys(tf if tf in wb.TIMESPANS else "1h" for tf in timeframes))
        return {tf: wb.fetch_bars(tickers, tf, count, prepost) for tf in wanted}, None
    except wb.WebullError as exc:
        return None, str(exc)
    except Exception as exc:                      # unexpected response layout etc.
        wb.reset_client()
        return None, f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------- multi-timeframe quick-short alert
# Bearish setup across several charts at once (default 1h / 2h / 3h), counting
# only RSI, StochRSI and MACD (the Bollinger Band is information here):
#   short  = at least min_conditions of the 3 on at least min_charts charts
#   strong = all 3 on at least min_charts charts -> not alerted (in the backtest,
#            this much overbought meant the rally kept going)
# Judged on completed candles, only while VIX <= vix_max. Backtested as a quick
# trade in the inverse fund (+3% target, take +1% after a day).

def mtf_config(cfg: dict) -> dict:
    m = (cfg.get("multi_timeframe_short") or {})
    return {"enabled": bool(m.get("enabled", False)),
            "timeframes": [str(t) for t in (m.get("timeframes") or ["1h", "2h", "3h"])],
            "min_conditions": int(m.get("min_conditions", 2)), "min_charts": int(m.get("min_charts", 2)),
            "vix_max": float(m.get("vix_max", 16) or 0)}


def mtf_short_state(cfg: dict, per_tf: dict[str, pd.DataFrame], now: dt.datetime) -> dict:
    """{"tier": "short" | "strong" | None, "charts": {tf: {...}}} from completed candles."""
    m = mtf_config(cfg)
    rules_cfg = {**cfg, "rules": {**cfg["rules"], "bollinger": {**cfg["rules"]["bollinger"], "counts": False}}}
    session_close = session_hours(cfg["data"])[1]
    need = min_bars_needed(cfg["indicators"])
    charts = {}
    for tf in m["timeframes"]:
        bars = per_tf.get(tf)
        if bars is None:
            continue
        bars = drop_forming_bar(bars, tf, now, session_close)
        if len(bars) < need:
            continue
        ind = compute_indicators(bars.iloc[-400:], cfg["indicators"])
        ev = evaluate_direction(ind.iloc[-80:], "bear", rules_cfg)
        last = ind.iloc[-1]
        charts[tf] = {"timeframe": tf, "level": None, "met": ev["met"], "enabled": ev["enabled"],
                      "conditions": ev["conditions"], "macd": ev["details"].get("macd"),
                      "band": ev["details"].get("bollinger"), "last_bar": ind.index[-1].isoformat(),
                      "indicators": {"rsi14": _num(last.get("rsi14")), "stoch_k": _num(last.get("stoch_k")),
                                     "rsi7": _num(last.get("rsi7"))}}
    if len(charts) < len(m["timeframes"]):
        return {"tier": None, "charts": charts, "incomplete": True}
    full = sum(c["met"] >= c["enabled"] for c in charts.values())
    some = sum(c["met"] >= m["min_conditions"] for c in charts.values())
    tier = "strong" if full >= m["min_charts"] else ("short" if some >= m["min_charts"] else None)
    return {"tier": tier, "charts": charts}


def mtf_short_message(a: dict, cfg: dict) -> str:
    m = mtf_config(cfg)
    charts = a["mtf"]["charts"]
    hits = [tf for tf in m["timeframes"] if charts[tf]["met"] >= m["min_conditions"]]
    score = ", ".join(f"{tf} {charts[tf]['met']}/{charts[tf]['enabled']}" for tf in m["timeframes"])
    funds = ", ".join(f"**{e['ticker']}** (" + (f"{abs(e['leverage']):g}x " if e.get("leverage") else "")
                      + f"{e['type']})" for e in a["trade"]) or "no inverse leveraged fund mapped"
    lines = [f":small_red_triangle_down: **{a['ticker']} · quick short setup** (experimental) · {a['name']} · "
             f"${_fmt(a['price'], 2)}",
             f"**Overbought on {len(hits)} of {len(m['timeframes'])} charts** ({score})"
             + (f" · VIX {a['vix']:.1f}" if a.get("vix") is not None else ""),
             f"Fund to look at: {funds} · tested as a quick trade: +3% target, take +1% after a day", ""]
    order = sorted(m["timeframes"], key=lambda tf: (-charts[tf]["met"], m["timeframes"].index(tf)))
    lines += [_timeframe_line(tf, {**charts[tf], "level": None}, False, 14) for tf in order]
    if not any(charts[tf]["conditions"].get("macd") for tf in m["timeframes"]):
        lines.append("⏳ _MACD is still rising on every chart, so the rally may run further before it turns. "
                     "In testing these still made money, but about half as much (69% won vs 83% when "
                     "MACD had started turning down on at least one chart)._")
    lines += ["", "_Experimental: in testing this worked only in calm markets (VIX 16 or lower) and only as a "
                  "quick trade. Not financial advice._"]
    return "\n".join(lines)


def latest_vix() -> float:
    """Latest VIX value (Yahoo ^VIX; Webull's API doesn't serve the index)."""
    bars = clean_bars(fetch_yfinance("^VIX", "15m", "5d", False))
    if bars.empty:
        raise RuntimeError("no VIX data")
    return float(bars.close.iloc[-1])


def vix_gate(cfg: dict) -> tuple[float | None, str | None]:
    """rules.bearish_vix: (VIX value, why bearish setups are off) - why is None when allowed."""
    g = (cfg.get("rules") or {}).get("bearish_vix") or {}
    above, below = float(g.get("above") or 0), float(g.get("below") or 0)
    if not above and not below:
        return None, None
    try:
        vix = latest_vix()
    except Exception as exc:
        return None, f"VIX unavailable ({type(exc).__name__}: {str(exc)[:80]}), so bearish setups are skipped this scan"
    if above and vix <= above:
        return vix, f"VIX {vix:.1f} is not above {above:g}"
    if below and vix >= below:
        return vix, f"VIX {vix:.1f} is not below {below:g}"
    return vix, None


def run_scan(cfg: dict, only: set[str] | None, now: dt.datetime) -> dict:
    data_cfg = cfg["data"]
    timeframes = configured_timeframes(data_cfg)
    need = min_bars_needed(cfg["indicators"])
    closed_only = bool(data_cfg.get("closed_bars_only", False))
    session_close = session_hours(data_cfg)[1]
    targets = build_targets(cfg, only)
    mtf = mtf_config(cfg)
    load_tfs = list(dict.fromkeys(timeframes + (mtf["timeframes"] if mtf["enabled"] else [])))
    requested = data_cfg.get("source", "yfinance")
    prefetched, source_error = None, None
    if requested == "webull":
        prefetched, source_error = prefetch_webull([t["ticker"] for t in targets], load_tfs, data_cfg)
        if source_error:
            fallback = data_cfg.get("fallback_source")
            if not fallback:
                raise RuntimeError(f"Webull data unavailable: {source_error}")
            print(f"{now.astimezone(ET):%Y-%m-%d %H:%M} Webull data unavailable ({source_error}); "
                  f"using {fallback} for this scan.", file=sys.stderr, flush=True)
            data_cfg = {**data_cfg, "source": fallback}
    session = None
    if data_cfg.get("source", "yfinance") == "yahoo":
        import requests
        session = requests.Session()

    results, errors = [], []
    vix, vix_block = vix_gate(cfg)
    if vix_block and vix is None:
        errors.append({"ticker": "VIX", "error": vix_block})
    if mtf["enabled"] and mtf["vix_max"] and vix is None and not vix_block:
        try:
            vix = latest_vix()
        except Exception as exc:
            errors.append({"ticker": "VIX", "error": f"VIX unavailable ({type(exc).__name__}: {str(exc)[:80]}), "
                                                     "so quick-short alerts are skipped this scan"})
    for target in targets:
        t = target["ticker"]
        try:
            per_tf = load_bars(t, load_tfs, data_cfg, session, prefetched)
        except SystemExit:
            raise
        except Exception as exc:
            errors.append({"ticker": t, "error": f"{type(exc).__name__}: {exc}"})
            continue
        tf_results, price = {}, None
        for tf in timeframes:
            bars = per_tf.get(tf)
            try:
                if closed_only:
                    bars = drop_forming_bar(bars, tf, now, session_close)
                if bars is None or len(bars) < need:
                    raise RuntimeError(f"only {0 if bars is None else len(bars)} {tf} bars, need {need}")
                check_price_jumps(bars, float(data_cfg.get("max_bar_change", 0.4)))
                res = analyze(bars, cfg)
                if vix_block and res["bear"]["level"]:     # bearish setups only count inside the VIX range
                    res["bear"]["details"]["vix_blocked"] = res["bear"]["level"]
                    res["bear"]["level"] = None
                res["live"] = bool(now < bar_end(bars.index[-1], tf, session_close))
                res["extended_hours"] = bool(data_cfg.get("include_prepost")) and TIMEFRAMES[tf][1] < 1440
                tf_results[tf] = res
                price = res["price"] if price is None or TIMEFRAMES[tf][1] < 1440 else price
            except Exception as exc:
                errors.append({"ticker": t, "timeframe": tf, "error": f"{type(exc).__name__}: {exc}"})
        if tf_results:
            row = {**target, "price": price, "timeframes": tf_results}
            if mtf["enabled"]:
                try:
                    row["mtf_short"] = mtf_short_state(cfg, per_tf, now)
                except Exception as exc:
                    errors.append({"ticker": t, "timeframe": "quick short", "error": f"{type(exc).__name__}: {exc}"})
            results.append(row)

    return {
        "scanned_at": now.astimezone(ET).isoformat(timespec="seconds"),
        "timeframes": timeframes,
        "session": "extended (04:00-20:00 ET)" if data_cfg.get("include_prepost") else "regular (09:30-16:00 ET)",
        "source": data_cfg.get("source", "yfinance"),
        "requested_source": requested,
        "source_error": source_error,
        "tickers_scanned": len(results),
        "vix": vix, "vix_block": vix_block,
        "errors": errors,
        "results": results,
    }


# =========================================================================
# Alerts / state
# =========================================================================

LEVEL_RANK = {"SIGNAL": 2, "WATCH": 1, None: 0}


def lean(res: dict) -> dict:
    """Which way the current candle points: more bullish or bearish conditions met."""
    up, down = res["bull"]["met"], res["bear"]["met"]
    side = "upside" if up > down else "downside" if down > up else "neutral"
    return {"side": side, "bull_met": up, "bear_met": down, "enabled": res["bull"]["enabled"]}


def _tf_summary(res: dict, direction: str, tf: str) -> dict:
    ev = res[direction]
    return {"timeframe": tf, "level": ev["level"], "met": ev["met"], "enabled": ev["enabled"],
            "lean": lean(res),
            "conditions": ev["conditions"], "macd": ev["details"].get("macd"),
            "band": ev["details"].get("bollinger"),           # set when the band is information only
            "last_bar": res["last_bar"], "live": res.get("live", False),
            "indicators": res["indicators"]}


def apply_state(scan: dict, cfg: dict, use_state: bool, now: dt.datetime) -> None:
    """Group triggers per ticker+direction and tag which are new.

    State is kept per ticker:direction:timeframe. A trigger that disappears
    is remembered for `rules.clear_after_minutes`, so a live bar flickering
    in and out of a setup is not reported as new each time.
    """
    clear_after = float(cfg["rules"].get("clear_after_minutes", 60))
    previous = {}
    if use_state and STATE_FILE.exists():
        try:
            previous = json.loads(STATE_FILE.read_text()).get("active", {})
        except (OSError, json.JSONDecodeError):
            previous = {}
    stamp = now.astimezone(ET).isoformat(timespec="seconds")
    active: dict[str, dict] = {}
    alerts = []
    for res in scan["results"]:
        for direction in ("bull", "bear"):
            tfs = res["timeframes"]
            triggers = {tf: r[direction]["level"] for tf, r in tfs.items() if r[direction]["level"]}
            if not triggers:
                continue
            new_tfs = []
            for tf, level in triggers.items():
                key = f"{res['ticker']}:{direction}:{tf}"
                prior = previous.get(key)
                is_new = prior is None or LEVEL_RANK[level] > LEVEL_RANK[prior.get("level")]
                if is_new:
                    new_tfs.append(tf)
                active[key] = {"level": level, "last_seen": stamp,
                               "first_seen": stamp if is_new else prior.get("first_seen", stamp)}
            best = max(triggers.values(), key=LEVEL_RANK.get)
            alerts.append({
                "ticker": res["ticker"], "name": res["name"], "direction": direction,
                "level": best, "new": bool(new_tfs), "triggers": triggers, "new_triggers": new_tfs,
                "trade": res["trade_bull" if direction == "bull" else "trade_bear"],
                "price": res["price"], "vix": scan.get("vix"),
                "timeframes": {tf: _tf_summary(r, direction, tf) for tf, r in tfs.items()},
            })
    mtf = mtf_config(cfg)
    vix = scan.get("vix")
    vix_ok = not mtf["vix_max"] or (vix is not None and vix <= mtf["vix_max"])
    mtf_alerts = []
    for res in scan["results"]:
        st = res.get("mtf_short") or {}
        if st.get("tier") != "short" or not vix_ok:
            continue
        key = f"{res['ticker']}:mtf-short"
        prior = previous.get(key)
        active[key] = {"level": "SHORT", "last_seen": stamp,
                       "first_seen": stamp if prior is None else prior.get("first_seen", stamp)}
        mtf_alerts.append({"ticker": res["ticker"], "name": res["name"], "new": prior is None, "price": res["price"],
                           "vix": vix, "trade": res["trade_bear"], "mtf": st})
    scan["mtf_alerts"] = mtf_alerts
    cleared = []
    for key, prior in previous.items():
        if key in active:
            continue
        try:
            age = (now - dt.datetime.fromisoformat(prior["last_seen"])).total_seconds() / 60
        except (KeyError, ValueError, TypeError):
            age = math.inf
        if age < clear_after:
            active[key] = prior          # cooling down; keep so a re-trigger isn't "new"
        else:
            cleared.append(key)
    alerts.sort(key=lambda a: (-LEVEL_RANK[a["level"]], not a["new"], -len(a["triggers"]), a["ticker"]))
    scan["alerts"] = alerts
    scan["cleared"] = sorted(cleared)
    if use_state:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(json.dumps({"updated": stamp, "active": active}, indent=2))


# =========================================================================
# Output
# =========================================================================

def _fmt(v, nd=1):
    return "n/a" if v is None else f"{v:.{nd}f}"


def _macd_text(mac: dict | None, direction: str, short: bool = False) -> str:
    mac = mac or {}
    arrow = ("↑" if direction == "bull" else "↓") if short else ("up" if direction == "bull" else "down")
    if mac.get("state") == "crossed":
        return f"{arrow} crossed {mac['bars_since_cross']} bar(s) ago" if not short else f"{arrow} crossed {mac['bars_since_cross']}b ago"
    if mac.get("state") == "approaching":
        return f"crossing {arrow} in ~{mac['bars_to_cross']} bars" if not short else f"{arrow} in ~{mac['bars_to_cross']}b"
    return {"diverging": "moving away", "already_crossed": "crossed earlier",
            "insufficient_data": "n/a"}.get(mac.get("state"), str(mac.get("state", "n/a")))


def _band_text(t: dict, bull: bool) -> str:
    i = t["indicators"]
    if not t["conditions"].get("bollinger"):
        return f"inside (lower {_fmt(i.get('bb_lower'), 2)})" if bull else f"inside (upper {_fmt(i.get('bb_upper'), 2)})"
    return f"below lower {_fmt(i.get('bb_lower'), 2)}" if bull else f"above upper {_fmt(i.get('bb_upper'), 2)}"


def _lean_text(t: dict) -> str:
    ln = t.get("lean") or {}
    if ln.get("side") == "upside":
        return f"▲ upside {ln['bull_met']}/{ln['enabled']}"
    if ln.get("side") == "downside":
        return f"▼ downside {ln['bear_met']}/{ln['enabled']}"
    return "neutral" if ln else ""


def _status(t: dict) -> str:
    return f"{t['level'] or '-'} {t['met']}/{t['enabled']}"


def _bar_label(t: dict) -> str:
    start = dt.datetime.fromisoformat(t["last_bar"]).astimezone(ET)
    minutes = TIMEFRAMES.get(t.get("timeframe", ""), (None, 0))[1]
    if minutes >= 1440:
        label = start.strftime("%b %d")
    else:
        label = start.strftime("%H:%M")
        end = (start + dt.timedelta(minutes=minutes)).time()
        if end <= SESSION_OPEN and start.time() < SESSION_OPEN:
            label += " pre-mkt"
        elif start.time() >= SESSION_CLOSE:
            label += " after-hrs"
    return label + (" live" if t.get("live") else "")


def _whole(v) -> str:
    return "n/a" if v is None else f"{v:.0f}"


def _macd_phrase(mac: dict | None, bull: bool) -> str | None:
    way = "up" if bull else "down"
    state = (mac or {}).get("state")
    if state == "crossed":
        return f"MACD just crossed {way}"
    if state == "approaching":
        return f"MACD about to cross {way}" if mac.get("met") else "MACD turning, not close yet"
    return {"diverging": "MACD not turning yet", "already_crossed": "MACD crossed earlier"}.get(state)


def _timeframe_line(tf: str, t: dict, bull: bool, rsi_len: int) -> str:
    """One readable line per timeframe: score as check marks, two numbers, and
    the conditions in plain words (met ones first, then what is missing)."""
    i, cond = t["indicators"], t["conditions"]
    checks = ":white_check_mark:" * t["met"] + ":white_large_square:" * (t["enabled"] - t["met"])
    label = {"SIGNAL": " **SIGNAL**", "WATCH": " watch"}.get(t["level"], "")
    parts = [f"RSI {_whole(i.get(f'rsi{rsi_len}'))}", f"StochRSI {_whole(i.get('stoch_k'))}"]
    band, extreme = ("lower", "low") if bull else ("upper", "high")
    macd = _macd_phrase(t.get("macd"), bull)
    met, missing = [], []
    if "macd" in cond and macd:
        (met if cond["macd"] else missing).append(macd)
    if cond.get("bollinger"):
        met.append(f"pierced {band} band")
    elif "bollinger" in cond and t["level"]:
        missing.append(f"hasn't pierced {band} band")
    elif "bollinger" not in cond and t.get("band"):
        met.append(f"pierced {band} band (info)")
    if t["level"]:   # on near-misses, name the oscillator that is holding it back
        if cond.get("rsi") is False:
            missing.insert(0, f"RSI not {extreme} enough")
        if cond.get("stochrsi") is False:
            missing.insert(0, f"StochRSI not {extreme} enough")
    return f"• **{tf}** {checks}{label} · " + " · ".join(parts + met + missing)


def alert_message(a: dict, cfg: dict, timeframes: list[str]) -> str:
    """Slack alert: the answer in the first three lines (what, which chart, which
    fund), then one line per timeframe, closest setups first. No tables, so it
    reads the same on a phone and through an incoming webhook."""
    bull = a["direction"] == "bull"
    rsi_len = max((int(x) for x in cfg["indicators"]["rsi"].get("lengths") or []), default=14)
    rank = {"SIGNAL": 2, "WATCH": 1, None: 0}
    shown = [tf for tf in timeframes if a["timeframes"].get(tf)]
    missing = [tf for tf in timeframes if not a["timeframes"].get(tf)]
    # headline = the timeframes that just triggered at the alert's level
    lead = ([tf for tf in shown if tf in a["new_triggers"] and a["triggers"].get(tf) == a["level"]]
            or [tf for tf in shown if a["triggers"].get(tf) == a["level"]])
    order = sorted(shown, key=lambda tf: (tf not in lead, -rank[a["timeframes"][tf]["level"]],
                                          -a["timeframes"][tf]["met"], timeframes.index(tf)))
    head = (f"{':large_green_circle:' if bull else ':red_circle:'} **{a['ticker']} · potential "
            f"{'upside' if bull else 'downside'}** · {a['name']} · ${_fmt(a['price'], 2)}")
    what = "Signal" if a["level"] == "SIGNAL" else "Watch"
    if lead:
        charts = lead[0] if len(lead) == 1 else ", ".join(lead[:-1]) + " and " + lead[-1]
        counts = sorted({(a["timeframes"][tf]["met"], a["timeframes"][tf]["enabled"]) for tf in lead})
        if len(counts) == 1:
            score = f"{counts[0][0]} of {counts[0][1]} conditions"
        else:                                   # timeframes that triggered with different scores
            score = ", ".join(f"{tf} {a['timeframes'][tf]['met']} of {a['timeframes'][tf]['enabled']}" for tf in lead)
        where = f"**{what} on the {charts} chart{'s' if len(lead) > 1 else ''}** ({score})"
    else:
        where = f"**{what}**"
    kind = "leveraged" if bull else "inverse leveraged"
    if a["trade"]:
        funds = ", ".join(f"**{e['ticker']}** (" + (f"{abs(e['leverage']):g}x " if e.get("leverage") else "") + f"{e['type']})"
                          for e in a["trade"])
        fund_line = f"Fund{'s' if len(a['trade']) > 1 else ''} to look at: {funds}"
    else:
        fund_line = f"No {kind} fund mapped for {a['ticker']}"
    if not bull and a.get("vix") is not None:
        fund_line += f" · VIX {a['vix']:.1f}"
    lines = [_timeframe_line(tf, a["timeframes"][tf], bull, rsi_len) for tf in order]
    if lead and not any(a["timeframes"][tf]["conditions"].get("macd") for tf in lead):
        way = "dip may keep falling" if bull else "rally may keep rising"
        lines.append(f"⏳ _MACD hasn't turned {'up' if bull else 'down'} yet on the {charts} chart"
                     f"{'s' if len(lead) > 1 else ''}, so the {way} before it reverses. In testing these "
                     "won about as often, but the biggest losses came from them._")
    c4 = a.get("check4h")
    if c4:
        if c4.get("verdict"):
            word = {"with": "leans your way", "against": "leans against you", "neutral": "is neutral"}[c4["verdict"]]
            way, other = ("upside", "downside") if bull else ("downside", "upside")
            fund_line += (f"\n4h chart (last completed candle) {word}: {way} {c4['met_with']}/{c4['enabled']} "
                          f"vs {other} {c4['met_against']}/{c4['enabled']}")
        else:
            fund_line += "\n4h check unavailable this scan, so this alert wasn't filtered by it"
    if missing:
        lines.append(f"• {', '.join(missing)}: no data this scan")
    return "\n".join([head, where, fund_line, "", *lines, "", "_Screening alert, not financial advice._"])


def _postable(a: dict, slack: dict) -> bool:
    """A main-rule alert Slack should get: newly triggered at slack.levels, in one
    of slack.directions, and (longs) the 4h chart leaning the same way."""
    levels = set(slack.get("levels") or ["SIGNAL"])
    if not any(a["triggers"][tf] in levels for tf in a["new_triggers"]):
        return False
    if a["direction"] not in set(slack.get("directions") or ["bull", "bear"]):
        return False
    if a["direction"] == "bull" and slack.get("long_requires_4h_lean"):
        verdict = (a.get("check4h") or {}).get("verdict")
        return verdict in ("with", None)          # None = check unavailable: posted, and the alert says so
    return True


def add_4h_checks(scan: dict, cfg: dict) -> None:
    """Run the 4h-lean check for long alerts that are about to be posted (it
    downloads the underlying's regular-hours 4h candles, so only for those)."""
    slack = cfg.get("slack") or {}
    if not slack.get("long_requires_4h_lean"):
        return
    for a in scan.get("alerts", []):
        if a["direction"] != "bull" or "check4h" in a:
            continue
        if not _postable({**a, "check4h": {"verdict": "with"}}, slack):
            continue
        try:
            c = entry_check(cfg, a["ticker"])
            a["check4h"] = {k: c[k] for k in ("verdict", "met_with", "met_against", "enabled", "candle_start")}
        except Exception as exc:
            a["check4h"] = {"verdict": None, "error": f"{type(exc).__name__}: {exc}"[:200]}


def build_notification(scan: dict, cfg: dict) -> dict | None:
    """Slack messages (one per ticker) for alerts with a new trigger at slack.levels."""
    slack = cfg.get("slack") or {}
    if not slack.get("enabled") or not slack.get("channel_id"):
        return None
    fresh = [a for a in scan.get("alerts", []) if _postable(a, slack)]
    quick = [a for a in scan.get("mtf_alerts", []) if a["new"]]
    if not fresh and not quick:
        return None
    return {"channel_id": slack["channel_id"], "channel_name": slack.get("channel_name"),
            "count": len(fresh) + len(quick),
            "messages": [alert_message(a, cfg, scan["timeframes"]) for a in fresh]
                        + [mtf_short_message(a, cfg) for a in quick]}


def format_text(scan: dict, cfg: dict, show_all: bool) -> str:
    ind, rules = cfg["indicators"], cfg["rules"]
    rsi_lens = [int(x) for x in ind["rsi"]["lengths"]]
    s, m, b = ind["stochrsi"], ind["macd"], ind["bollinger"]
    tfs = scan["timeframes"]
    lines = [
        f"ETF Signal Scan  {scan['scanned_at']}  |  timeframes {', '.join(tfs)}  |  "
        f"{scan['tickers_scanned']} scanned, {len(scan['errors'])} errors",
        f"Rules: RSI({','.join(map(str, rsi_lens))}) <{rules['rsi']['oversold']}/>{rules['rsi']['overbought']} "
        f"[{rules['rsi'].get('require', 'all')}]  StochRSI({s['smooth_k']},{s['smooth_d']},{s['rsi_length']},{s['stoch_length']}) "
        f"<{rules['stochrsi']['oversold']}/>{rules['stochrsi']['overbought']} [{rules['stochrsi'].get('line', 'both')}]  "
        f"MACD({m['fast']},{m['slow']},{m['signal']})  BB({b['length']},{b['stddev']}) [{rules['bollinger'].get('mode', 'touch')}]  "
        f"window={rules.get('window_bars', 3)} bars",
        "",
    ]
    for direction, title in (("bull", "BULLISH  (oversold, MACD turning up, lower-band pierce)"),
                             ("bear", "BEARISH  (overbought, MACD turning down, upper-band pierce)")):
        lines.append(f"== {title}")
        rows = [a for a in scan["alerts"] if a["direction"] == direction]
        if not rows:
            lines.append("   (none)")
        for a in rows:
            trig = ",".join(f"{tf}{'*' if tf in a['new_triggers'] else ''}" for tf in tfs if tf in a["triggers"])
            lines.append(f" {'NEW' if a['new'] else '   '} {a['level']:<6} {a['ticker']:<5} {_fmt(a['price'], 2):>8}"
                         f"  on {trig}   {a['name']}")
            funds = ", ".join(describe_etf(e) for e in a["trade"]) or "(none mapped)"
            lines.append(f"        {'Leveraged' if direction == 'bull' else 'Inverse leveraged'}: {funds}")
            for tf in tfs:
                t = a["timeframes"].get(tf)
                if not t:
                    continue
                i = t["indicators"]
                lines.append(
                    f"        {tf:<4}{'*' if tf in a['triggers'] else ' '} {_status(t):<10} {_lean_text(t):<14}"
                    + " ".join(f"RSI{n} {_fmt(i.get(f'rsi{n}')):>5}" for n in rsi_lens)
                    + f"  K/D {_fmt(i.get('stoch_k')):>5}/{_fmt(i.get('stoch_d')):<5}"
                    f"  MACD {_macd_text(t['macd'], direction, True):<14} BB {_band_text(t, direction == 'bull'):<22} {_bar_label(t)}")
        lines.append("")
    if scan.get("cleared"):
        lines.append("Cleared since last scan: " + ", ".join(scan["cleared"]))
    if scan["errors"]:
        lines.append("Errors: " + "; ".join(
            f"{e['ticker']}{'/' + e['timeframe'] if e.get('timeframe') else ''}: {e['error']}" for e in scan["errors"]))
    if show_all and scan["results"]:
        lines += ["", "All tickers:",
                  f"  {'TICKER':<6}{'TF':<4}{'PRICE':>9} " + " ".join(f"{'RSI' + str(n):>6}" for n in rsi_lens)
                  + f"{'K':>7}{'D':>7}{'HIST':>9}{'%B':>7}  BULL  BEAR"]
        for r in scan["results"]:
            for tf, res in r["timeframes"].items():
                i = res["indicators"]
                pct_b = None
                if None not in (i.get("bb_upper"), i.get("bb_lower"), i.get("close")) and i["bb_upper"] != i["bb_lower"]:
                    pct_b = (i["close"] - i["bb_lower"]) / (i["bb_upper"] - i["bb_lower"])
                lines.append(
                    f"  {r['ticker']:<6}{tf:<4}{_fmt(res['price'], 2):>9} "
                    + " ".join(f"{_fmt(i.get(f'rsi{n}')):>6}" for n in rsi_lens)
                    + f"{_fmt(i.get('stoch_k')):>7}{_fmt(i.get('stoch_d')):>7}"
                    f"{_fmt(i.get('macd_hist'), 3):>9}{_fmt(pct_b, 2):>7}"
                    f"  {res['bull']['met']}/{res['bull']['enabled']}   {res['bear']['met']}/{res['bear']['enabled']}")
    return "\n".join(lines).rstrip() + "\n"


# =========================================================================
# CLI
# =========================================================================

def load_config(path: Path) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def seconds_until_next_run(now: dt.datetime, interval_min: int, align: bool, delay: int) -> float:
    if not align:
        return interval_min * 60
    now_et = now.astimezone(ET)
    midnight = now_et.replace(hour=0, minute=0, second=0, microsecond=0)
    elapsed = (now_et - midnight).total_seconds()
    step = interval_min * 60
    nxt = (math.floor((elapsed - delay) / step) + 1) * step + delay
    return max(1.0, nxt - elapsed)


def next_session_start(now: dt.datetime, extended: bool) -> dt.datetime:
    """Next weekday session open after `now` (exchange holidays not detected)."""
    open_ = EXT_OPEN if extended else SESSION_OPEN
    now = now.astimezone(ET)
    day = now.date()
    while True:
        start = dt.datetime.combine(day, open_, tzinfo=ET)
        if start > now and start.weekday() < 5:
            return start
        day += dt.timedelta(days=1)


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def update_status(now: dt.datetime, cfg: dict, scan: dict | None) -> list[str]:
    """Track whether the scanner is running and return Slack status messages:
    one when it stops for the day (first skipped scan after a session), one
    when most tickers can't be fetched, and one when data comes back.
    `scan` is None when the scan was skipped because the market is closed."""
    extended = bool(cfg["data"].get("include_prepost"))
    st = _read_json(STATUS_FILE) or {"running": False, "outage": False}
    msgs: list[str] = []
    now_et = now.astimezone(ET)
    if scan is None:
        if st.get("running"):
            nxt = next_session_start(now_et, extended)
            hours = "04:00-20:00 ET" if extended else "09:30-16:00 ET"
            last = st.get("last_scan")
            last_txt = dt.datetime.fromisoformat(last).astimezone(ET).strftime("%H:%M") if last else "n/a"
            msgs.append(
                f":octagonal_sign: **ETF scanner stopped for the day** · {now_et:%a %b %d %H:%M} ET, "
                f"outside scan hours ({hours}). Last scan {last_txt} ET. "
                f"Next scans start {nxt:%a %b %d %H:%M} ET (exchange holidays aren't detected).")
            st.update(running=False, stopped_at=now_et.isoformat(timespec="seconds"))
    else:
        failures = sum(1 for e in scan["errors"] if not e.get("timeframe"))
        total = scan["tickers_scanned"] + failures
        failing = total > 0 and failures / total >= 0.5
        if failing and not st.get("outage"):
            first = next(e for e in scan["errors"] if not e.get("timeframe"))
            msgs.append(
                f":warning: **ETF scanner isn't getting market data** · {now_et:%H:%M} ET: "
                f"{failures} of {total} ETFs failed to download (e.g. {first['ticker']}: {first['error'][:150]}). "
                "Signals can't fire until this clears; it keeps retrying every scan and will post here when data is back.")
            st["outage"] = True
        elif not failing and st.get("outage"):
            msgs.append(f":white_check_mark: **ETF scanner market data is back** · {now_et:%H:%M} ET, "
                        f"{scan['tickers_scanned']} of {total} ETFs scanned.")
            st["outage"] = False
        if scan.get("requested_source") == "webull":
            err = scan.get("source_error")
            if err and not st.get("webull_down"):
                msgs.append(
                    f":warning: **Webull data unavailable** · {now_et:%H:%M} ET: {err[:300]}. "
                    f"Scanning with {scan.get('source', 'the backup source')} data until it's fixed; "
                    "this posts again when Webull data is back.")
                st["webull_down"] = True
            elif not err and st.get("webull_down"):
                msgs.append(f":white_check_mark: **Webull data is back** · {now_et:%H:%M} ET; scanning with Webull again.")
                st["webull_down"] = False
        st.update(running=True, last_scan=scan["scanned_at"])
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATUS_FILE.write_text(json.dumps(st, indent=2))
    slack = cfg.get("slack") or {}
    return msgs if slack.get("enabled") and slack.get("status_messages", True) else []


def combine_notify(cfg: dict, status_msgs: list[str], signals: dict | None) -> dict | None:
    msgs = status_msgs + ((signals or {}).get("messages") or [])
    slack = cfg.get("slack") or {}
    if not msgs or not slack.get("channel_id"):
        return None
    return {"channel_id": slack["channel_id"], "channel_name": slack.get("channel_name"),
            "count": len(msgs), "status_count": len(status_msgs), "messages": msgs}


def scan_once(cfg: dict, args) -> dict:
    now = dt.datetime.now(tz=ET)
    extended = bool(cfg["data"].get("include_prepost"))
    gated = cfg.get("market_hours_only", True) and not args.force
    track = gated and not args.no_state   # forced / stateless runs don't change running status
    if gated and not market_is_open(now, extended):
        msgs = update_status(now, cfg, None) if track else []
        return {"status": "market_closed",
                "message": "Outside scan hours; skipped scan (use --force to override).",
                "notify": combine_notify(cfg, msgs, None)}
    only = {t.strip().upper() for t in args.tickers.split(",")} if args.tickers else None
    scan = run_scan(cfg, only, now)
    apply_state(scan, cfg, use_state=not args.no_state, now=now)
    msgs = update_status(now, cfg, scan) if track else []
    add_4h_checks(scan, cfg)
    scan["notify"] = combine_notify(cfg, msgs, build_notification(scan, cfg))
    return scan


# ---------------------------------------------------------------- direct Slack posting
# Used when the scanner runs on its own (e.g. a Windows scheduled task) instead
# of through the Claude skill, which posts via the Slack connector.

def webhook_url() -> str | None:
    url = os.environ.get("SLACK_WEBHOOK_URL", "").strip()
    if not url and WEBHOOK_FILE.exists():
        url = WEBHOOK_FILE.read_text().strip()
    return url or None


def to_slack_mrkdwn(md: str) -> str:
    """Convert the alert markdown to Slack's mrkdwn: **bold** -> *bold*, and
    markdown tables -> an aligned monospace block (webhooks don't render tables)."""
    out: list[str] = []
    table: list[str] = []

    def flush():
        if not table:
            return
        rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in table
                if not set(r.replace("|", "").strip()) <= set("-: ")]
        ncol = max(len(r) for r in rows)
        widths = [max(len(r[i]) if i < len(r) else 0 for r in rows) for i in range(ncol)]
        lines = ["  ".join(c.ljust(widths[i]) for i, c in enumerate(r)).rstrip() for r in rows]
        out.append("```\n" + "\n".join(lines) + "\n```")
        table.clear()

    for line in md.splitlines():
        if line.lstrip().startswith("|"):
            table.append(line)
            continue
        flush()
        out.append(re.sub(r"\*\*(.+?)\*\*", r"*\1*", line))
    flush()
    return "\n".join(out)


def post_to_slack(messages: list[str], url: str) -> list[str]:
    """Post each message to a Slack incoming webhook; return error strings."""
    import requests
    errors = []
    for m in messages:
        try:
            r = requests.post(url, json={"text": to_slack_mrkdwn(m)}, timeout=20)
            if r.status_code != 200:
                errors.append(f"HTTP {r.status_code}: {r.text[:120]}")
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
    return errors


def deliver(scan: dict, args) -> None:
    if not getattr(args, "post_slack", False):
        return
    msgs = (scan.get("notify") or {}).get("messages") or []
    if not msgs:
        return
    url = webhook_url()
    if not url:
        print("--post-slack: no webhook URL (set SLACK_WEBHOOK_URL or create "
              f"{WEBHOOK_FILE.name}); {len(msgs)} message(s) not sent", file=sys.stderr, flush=True)
        return
    errors = post_to_slack(msgs, url)
    scan["posted"] = len(msgs) - len(errors)
    for e in errors:
        print(f"Slack post failed: {e}", file=sys.stderr, flush=True)


def lifecycle_message(cfg: dict, event: str, interval: int, paused: bool = False) -> str | None:
    slack = cfg.get("slack") or {}
    if not (slack.get("enabled") and slack.get("status_messages", True)):
        return None
    now = dt.datetime.now(tz=ET)
    host = socket.gethostname()
    hours = "04:00-20:00 ET" if cfg["data"].get("include_prepost") else "09:30-16:00 ET"
    if event == "start" and paused:
        return (f":double_vertical_bar: **ETF scanner started, but paused** on {host} · {now:%a %b %d %H:%M} ET · "
                "it was paused from the dashboard; press Start there to resume scanning.")
    if event == "start":
        return (f":arrow_forward: **ETF scanner started** on {host} · {now:%a %b %d %H:%M} ET · "
                f"scanning every {interval} min during {hours}.")
    if event == "pause":
        return (f":double_vertical_bar: **ETF scanner paused** on {host} · {now:%a %b %d %H:%M} ET, "
                "from the dashboard. No scans or alerts until it's started again.")
    if event == "resume":
        return (f":arrow_forward: **ETF scanner resumed** on {host} · {now:%a %b %d %H:%M} ET, "
                f"from the dashboard · scanning every {interval} min during {hours}.")
    return (f":octagonal_sign: **ETF scanner stopped** on {host} · {now:%a %b %d %H:%M} ET "
            "(the program was closed). No scans or alerts until it starts again.")


def emit(scan: dict, cfg: dict, args) -> None:
    deliver(scan, args)
    if scan.get("status") == "market_closed":
        if args.json:
            print(json.dumps(scan), flush=True)
        else:
            print(scan["message"], flush=True)
            for m in (scan.get("notify") or {}).get("messages", []):
                print(m, flush=True)
        return
    if args.json:
        if not args.all:
            scan = {k: v for k, v in scan.items() if k != "results"}
        print(json.dumps(scan, indent=2, default=str), flush=True)
    else:
        print(format_text(scan, cfg, args.all), flush=True)


# ---------------------------------------------------------------- 4h-lean check before buying
# Before you buy a fund, which way does the 4h chart of its underlying lean?
# Judged on the last *completed* regular-hours 4h candle (09:30-13:30 or
# 13:30-16:00 ET): the same definition that, replayed on past trades, separated
# entries with small worst-case losses from the ones that blew up.

CHECK_TF = "4h"


def resolve_fund(cfg: dict, ticker: str) -> dict:
    """What buying `ticker` is a bet on: its underlying and the direction."""
    t = ticker.strip().upper()
    for entry in cfg["universe"]:
        u, name = entry["underlying"], entry.get("name", entry["underlying"])
        if t == u:
            return {"fund": t, "underlying": u, "name": name, "direction": "bull", "leverage": 1.0,
                    "label": "the ETF itself", "known": True}
        for e in _etfs(entry.get("bull"), False) + _etfs(entry.get("bear"), True):
            if e["ticker"] == t:
                label = (f"{abs(e['leverage']):g}x {e['type']}" if e.get("leverage") is not None else e["type"])
                return {"fund": t, "underlying": u, "name": name,
                        "direction": "bull" if e["type"] == "leveraged" else "bear",
                        "leverage": e["leverage"], "label": label, "known": True}
    return {"fund": t, "underlying": t, "name": t, "direction": "bull", "leverage": 1.0,
            "label": "not in your ETF list, checked as buying it outright", "known": False}


def _check_bars(cfg: dict, underlying: str) -> tuple[pd.DataFrame, str, str | None]:
    """Regular-hours 4h candles for the check, falling back like the scanner does."""
    data_cfg = dict(cfg["data"], include_prepost=False)
    session = None
    if data_cfg.get("source", "yfinance") == "yahoo":
        import requests
        session = requests.Session()
    try:
        return load_bars(underlying, [CHECK_TF], data_cfg, session)[CHECK_TF], data_cfg.get("source", "yfinance"), None
    except Exception as exc:
        fallback = data_cfg.get("fallback_source")
        if data_cfg.get("source") != "webull" or not fallback:
            raise
        data_cfg["source"] = fallback
        bars = load_bars(underlying, [CHECK_TF], data_cfg, None)[CHECK_TF]
        return bars, fallback, f"Webull unavailable ({str(exc)[:120]}); used {fallback} data"


def _side_of(res: dict, direction: str) -> str:
    side = lean(res)["side"]
    if side == "neutral":
        return "neutral"
    return "with" if (side == "upside") == (direction == "bull") else "against"


def entry_check(cfg: dict, ticker: str, now: dt.datetime | None = None,
                bars: pd.DataFrame | None = None) -> dict:
    """Does the 4h chart of `ticker`'s underlying lean the way the trade bets?
    verdict: "with" | "against" | "neutral"."""
    now = _as_et(now)
    f = resolve_fund(cfg, ticker)
    source, note = (cfg["data"].get("source", "yfinance"), None)
    if bars is None:
        bars, source, note = _check_bars(cfg, f["underlying"])
    bars = clean_bars(bars) if not bars.empty else bars
    closed = drop_forming_bar(bars, CHECK_TF, now)
    if len(closed) < min_bars_needed(cfg["indicators"]):
        raise RuntimeError(f"not enough 4h history for {f['underlying']} ({len(closed)} candles)")
    res = analyze(closed, cfg)
    bull = f["direction"] == "bull"
    you, other = (res["bull"], res["bear"]) if bull else (res["bear"], res["bull"])
    i = res["indicators"]
    start = closed.index[-1]
    forming = None
    if len(bars) > len(closed):                     # the 4h candle still in progress
        live = analyze(bars, cfg)
        forming = {"start": bars.index[-1].isoformat(), "end": bar_end(bars.index[-1], CHECK_TF).isoformat(),
                   "verdict": _side_of(live, f["direction"])}
    return {**f, "verdict": _side_of(res, f["direction"]),
            "candle_start": start.isoformat(), "candle_end": bar_end(start, CHECK_TF).isoformat(),
            "met_with": you["met"], "met_against": other["met"], "enabled": you["enabled"],
            "conditions": you["conditions"], "macd": you["details"].get("macd"),
            "against_conditions": other["conditions"],
            "price": res["price"], "rsi14": i.get("rsi14"), "stoch_k": i.get("stoch_k"),
            "bb_lower": i.get("bb_lower"), "bb_upper": i.get("bb_upper"), "low": i.get("low"), "high": i.get("high"),
            "forming": forming, "source": source, "source_note": note,
            "checked_at": now.astimezone(ET).isoformat(timespec="seconds")}


CHECK_NAMES = {"rsi": "RSI", "stochrsi": "StochRSI", "macd": "MACD", "bollinger": "Bollinger"}


def entry_check_text(c: dict) -> list[str]:
    """Headline + detail lines, plain text with emoji (dashboard, terminal, Slack)."""
    bet = "goes up" if c["direction"] == "bull" else "goes down"
    what = (f"{c['fund']} ({c['label']}, a bet that {c['underlying']} {bet})" if c["fund"] != c["underlying"]
            else f"{c['fund']} ({c['label']})")
    head = {"with": f"✅ {what}: the 4h chart leans your way",
            "against": f"⚠️ {what}: the 4h chart leans AGAINST you",
            "neutral": f"➖ {what}: the 4h chart is neutral"}[c["verdict"]]
    start, end = dt.datetime.fromisoformat(c["candle_start"]), dt.datetime.fromisoformat(c["candle_end"])
    your_way = "upside" if c["direction"] == "bull" else "downside"
    other_way = "downside" if c["direction"] == "bull" else "upside"
    for_you = [CHECK_NAMES[k] for k, v in c["conditions"].items() if v]
    for_them = [CHECK_NAMES[k] for k, v in c["against_conditions"].items() if v]
    lines = [head,
             f"Last completed 4h candle of {c['underlying']} ({start:%a %b %d %H:%M}-{end:%H:%M} ET): "
             f"{your_way} {c['met_with']}/{c['enabled']}"
             + (f" ({', '.join(for_you)})" if for_you else "")
             + f" vs {other_way} {c['met_against']}/{c['enabled']}"
             + (f" ({', '.join(for_them)})" if for_them else ""),
             f"RSI {_whole(c['rsi14'])} · StochRSI {_whole(c['stoch_k'])} · price ${_fmt(c['price'], 2)} "
             f"between bands ${_fmt(c['bb_lower'], 2)}-${_fmt(c['bb_upper'], 2)}"]
    if c.get("forming"):
        fs = dt.datetime.fromisoformat(c["forming"]["start"])
        fe = dt.datetime.fromisoformat(c["forming"]["end"])
        same = c["forming"]["verdict"] == c["verdict"]
        word = {"with": "your way", "against": "against you", "neutral": "neutral"}[c["forming"]["verdict"]]
        lines.append(f"The candle forming now ({fs:%H:%M}-{fe:%H:%M}) leans {word}"
                     + (" too, though that can still change before it closes" if same
                        else "; it can still change before it closes") + ".")
    if not c["known"]:
        lines.append(f"{c['fund']} isn't in config.yaml, so this checks {c['fund']}'s own chart as a long position.")
    if c.get("source_note"):
        lines.append(c["source_note"])
    return lines


# ---------------------------------------------------------------- position loss alerts
# Positions are entered in the dashboard ("My positions": ticker + price paid)
# and saved in state/positions.json. Each scan the --loop scanner prices them
# (extended hours included) and posts to Slack when one is down
# positions.loss_alert_pct from what you paid, then again every
# positions.repeat_every_pct further. Nothing is ever sold automatically.

POSITIONS_FILE = SKILL_DIR / "state" / "positions.json"          # written by the dashboard
POSITION_ALERTS_FILE = SKILL_DIR / "state" / "position_alerts.json"   # written by the scanner


def read_positions() -> list[dict]:
    """[{id, ticker, entry, shares, opened}], skipping anything malformed."""
    out = []
    for p in _read_json(POSITIONS_FILE).get("positions") or []:
        try:
            entry = float(p["entry"])
            ticker = str(p["ticker"]).strip().upper()
        except (KeyError, TypeError, ValueError):
            continue
        if ticker and entry > 0:
            shares = p.get("shares")
            out.append({"id": str(p.get("id") or f"{ticker}-{p.get('opened', '')}"), "ticker": ticker,
                        "entry": entry, "shares": float(shares) if isinstance(shares, (int, float)) and shares > 0 else None,
                        "opened": p.get("opened")})
    return out


def latest_price(cfg: dict, ticker: str) -> tuple[float, str, str]:
    """(last price, time of that price ISO, source), extended hours included,
    using the configured data source with the usual Webull fallback."""
    data_cfg = dict(cfg["data"], include_prepost=True)

    def from_source(source):
        if source == "webull":
            import webull_source as wb
            bars = wb.fetch_bars([ticker], "15m", 40, True).get(ticker.upper())
        elif source in ("yfinance", "yahoo"):
            bars = fetch_yfinance(ticker, "15m", "5d", True)
        else:
            bars = load_bars(ticker, ["1h"], dict(data_cfg, source=source), None)["1h"]
        bars = clean_bars(bars) if bars is not None else None
        if bars is None or bars.empty:
            raise RuntimeError(f"no recent price for {ticker}")
        return float(bars.close.iloc[-1]), bars.index[-1].isoformat(), source
    try:
        return from_source(data_cfg.get("source", "yfinance"))
    except Exception:
        fallback = data_cfg.get("fallback_source")
        if data_cfg.get("source") != "webull" or not fallback:
            raise
        return from_source(fallback)


def alert_levels(change_pct: float, first: float, step: float) -> list[float]:
    """Loss levels reached: change -23% with first 10, step 10 -> [10, 20]."""
    loss = round(-change_pct, 6)          # 80/100 - 1 is -19.999...%, which must count as -20%
    if first <= 0 or loss < first:
        return []
    if step <= 0:
        return [first]
    n = int((loss - first) // step) + 1
    return [round(first + k * step, 6) for k in range(n)]


def _as_et(t: dt.datetime | None) -> dt.datetime:
    """Now, or `t` in ET; a naive datetime is taken to be ET (not this PC's zone)."""
    if t is None:
        return dt.datetime.now(tz=ET)
    return t.replace(tzinfo=ET) if t.tzinfo is None else t.astimezone(ET)


def _held(opened: str | None, now: dt.datetime) -> str:
    try:
        # subtract in UTC: two ET times subtract by wall clock, which is an hour off across a DST change
        secs = (_as_et(now).astimezone(dt.timezone.utc)
                - _as_et(dt.datetime.fromisoformat(opened)).astimezone(dt.timezone.utc)).total_seconds()
    except (TypeError, ValueError):
        return ""
    secs = max(secs, 0.0)                     # a clock running behind must not show "-1 days"
    days, hours = int(secs // 86400), int(secs % 86400 // 3600)
    return f"{days} day{'s' if days != 1 else ''} {hours} h" if days else f"{max(hours, 0)} h"


def position_alert_message(p: dict, level: float) -> str:
    lines = [f":warning: **{p['ticker']} position down {-p['change_pct']:.1f}%** · passed -{level:g}% · "
             f"paid ${p['entry']:,.2f}, now ${p['price']:,.2f}"
             + (f" · {p['held']} held" if p.get("held") else "")
             + (f" · about -${abs(p['pnl']):,.0f}" if p.get("pnl") is not None else "")]
    c = p.get("check")
    if c:
        your_way = "upside" if c["direction"] == "bull" else "downside"
        other_way = "downside" if c["direction"] == "bull" else "upside"
        word = {"with": "still leans your way", "against": "leans against you", "neutral": "is neutral"}[c["verdict"]]
        lines.append(f"{c['underlying']} 4h chart {word} ({your_way} {c['met_with']}/{c['enabled']} vs "
                     f"{other_way} {c['met_against']}/{c['enabled']}, RSI {_whole(c['rsi14'])}, StochRSI {_whole(c['stoch_k'])})")
    lines.append("_Time to decide whether to cut it or keep it. Nothing is sold automatically._")
    return "\n".join(lines)


def check_positions(cfg: dict, now: dt.datetime | None = None) -> tuple[list[dict], list[dict]]:
    """Price every position; return (rows for the dashboard, pending alerts).

    A pending alert is {"id", "levels", "message"} for a newly crossed loss
    level. Nothing is marked as sent here: the caller posts the message and
    calls record_position_alert() only once Slack has accepted it, so a dry
    run or a failed post never suppresses the alert."""
    now = _as_et(now)
    pcfg = cfg.get("positions") or {}
    first = float(pcfg.get("loss_alert_pct", 10))
    step = float(pcfg.get("repeat_every_pct", 10))
    positions = read_positions()
    sent = {k: v for k, v in _read_json(POSITION_ALERTS_FILE).items()
            if k in {p["id"] for p in positions}}               # forget positions you removed
    rows, pending = [], []
    for p in positions:
        row = {**p, "price": None, "price_time": None, "change_pct": None, "pnl": None,
               "held": _held(p["opened"], now), "alerted": max(sent.get(p["id"], {}).get("levels") or [0]) or None,
               "lean": None, "error": None}
        try:
            price, when, _ = latest_price(cfg, p["ticker"])
            row.update(price=price, price_time=when, change_pct=(price / p["entry"] - 1) * 100)
            if p["shares"]:
                row["pnl"] = (price - p["entry"]) * p["shares"]
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"[:200]
            rows.append(row)
            continue
        new = [lvl for lvl in alert_levels(row["change_pct"], first, step)
               if lvl not in (sent.get(p["id"], {}).get("levels") or [])]
        try:                                   # which way the 4h chart leans for this position
            row["check"] = entry_check(cfg, p["ticker"], now)
            row["lean"] = row["check"]["verdict"]
        except Exception:
            row["check"] = None
        if new:
            pending.append({"id": p["id"], "levels": alert_levels(row["change_pct"], first, step),
                            "message": position_alert_message(row, max(new))})
        row.pop("check", None)
        rows.append(row)
    if sent != _read_json(POSITION_ALERTS_FILE):       # only forgetting removed positions
        write_json_atomic(POSITION_ALERTS_FILE, sent)
    return rows, pending


def record_position_alert(alert: dict, now: dt.datetime | None = None) -> None:
    """Mark an alert's loss levels as sent (call only after Slack accepted it)."""
    sent = _read_json(POSITION_ALERTS_FILE)
    rec = sent.setdefault(alert["id"], {"levels": []})
    rec["levels"] = sorted(set(rec.get("levels") or []) | set(alert["levels"]))
    rec["last_alert"] = _as_et(now).isoformat(timespec="seconds")
    write_json_atomic(POSITION_ALERTS_FILE, sent)


def deliver_position_alerts(pending: list[dict], rows: list[dict], url: str | None) -> list[str]:
    """Post each pending alert; record the ones Slack accepted and show them as
    alerted. Returns error strings (unsent alerts are retried next check)."""
    errors = []
    for a in pending:
        if not url:
            errors.append(f"{a['message'].splitlines()[0]}: not sent (no Slack webhook)")
            continue
        errs = post_to_slack([a["message"]], url)
        if errs:
            errors += [f"{a['message'].splitlines()[0]}: {e}" for e in errs]
            continue
        record_position_alert(a)
        for r in rows:
            if r["id"] == a["id"]:
                r["alerted"] = max(a["levels"])
    return errors


def positions_signature() -> tuple:
    try:
        st = POSITIONS_FILE.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return ()


# ---------------------------------------------------------------- dashboard link
# The --loop scanner and the desktop dashboard (dashboard.py) talk through two
# small JSON files in state/: the dashboard writes control.json (pause, scan
# now, which ETFs to scan) and the scanner writes dashboard.json (heartbeat,
# last check, results).

POLL_SECONDS = 5          # how often --loop checks control.json between scans
HEARTBEAT_SECONDS = 30    # how often --loop refreshes dashboard.json while idle


def write_json_atomic(path: Path, data: dict) -> None:
    """Write via a temp file + rename so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str))
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:     # Windows: the reader has it open this instant
            time.sleep(0.05)
    tmp.unlink(missing_ok=True)


def read_control() -> dict:
    c = _read_json(CONTROL_FILE)
    tickers = c.get("tickers")
    if isinstance(tickers, list):
        tickers = sorted({str(t).strip().upper() for t in tickers if str(t).strip()}) or None
    else:
        tickers = None
    return {"paused": bool(c.get("paused", False)), "scan_now": c.get("scan_now"), "tickers": tickers}


def universe_tickers(cfg: dict) -> list[dict]:
    """Every ticker the config scans, in config order: [{ticker, name}, ...]."""
    return [{"ticker": t["ticker"], "name": t["name"]} for t in build_targets(cfg, None)]


def selected_tickers(cfg: dict, chosen) -> list[str] | None:
    """The tickers picked in the dashboard, limited to ones still in the config
    and kept in config order. None means "scan everything": nothing chosen,
    everything chosen, or none of the chosen tickers exist any more."""
    if not chosen:
        return None
    wanted = {str(t).strip().upper() for t in chosen}
    universe = [u["ticker"] for u in universe_tickers(cfg)]
    keep = [t for t in universe if t in wanted]
    return keep if keep and len(keep) < len(universe) else None


def selection_message(cfg: dict, selection: list[str] | None) -> str | None:
    slack = cfg.get("slack") or {}
    if not (slack.get("enabled") and slack.get("status_messages", True)):
        return None
    now = dt.datetime.now(tz=ET)
    total = len(universe_tickers(cfg))
    if not selection:
        return (f":ballot_box_with_check: **ETF scanner now watching all {total} ETFs** · {now:%a %b %d %H:%M} ET, "
                "changed in the dashboard.")
    return (f":ballot_box_with_check: **ETF scanner now watching {len(selection)} of {total} ETFs** · "
            f"{now:%a %b %d %H:%M} ET, chosen in the dashboard: {', '.join(selection)}. "
            "No alerts for the others.")


def scan_summary(scan: dict, forced: bool = False) -> dict:
    """The parts of a scan the dashboard shows: per-ticker, per-timeframe
    level/lean, the alerts and the errors."""
    alerts: dict[str, list] = {}
    for a in scan.get("alerts", []):
        alerts.setdefault(a["ticker"], []).append({
            "direction": a["direction"], "level": a["level"], "new": a["new"],
            "triggers": a["triggers"], "funds": [describe_etf(e) for e in a["trade"]]})
    rows = []
    for r in scan["results"]:
        tfs = {}
        for tf, res in r["timeframes"].items():
            tfs[tf] = {"bull": res["bull"]["level"], "bull_met": res["bull"]["met"],
                       "bear": res["bear"]["level"], "bear_met": res["bear"]["met"],
                       "enabled": res["bull"]["enabled"], "lean": lean(res)["side"],
                       "live": bool(res.get("live"))}
        rows.append({"ticker": r["ticker"], "name": r.get("name", r["ticker"]), "price": r.get("price"),
                     "trade_bull": [describe_etf(e) for e in r.get("trade_bull", [])],
                     "trade_bear": [describe_etf(e) for e in r.get("trade_bear", [])],
                     "timeframes": tfs, "alerts": alerts.get(r["ticker"], []),
                     "quick_short": (r.get("mtf_short") or {}).get("tier")})
    return {"scanned_at": scan["scanned_at"], "forced": forced, "timeframes": scan["timeframes"],
            "session": scan.get("session"), "tickers_scanned": scan["tickers_scanned"],
            "source": scan.get("source"), "requested_source": scan.get("requested_source"),
            "source_error": scan.get("source_error"),
            "alert_count": len(scan.get("alerts", [])),
            "signal_count": sum(1 for a in scan.get("alerts", []) if a["level"] == "SIGNAL"),
            "posted": scan.get("posted", 0),
            "errors": scan["errors"][:50], "error_count": len(scan["errors"]), "rows": rows}


class LoopStatus:
    """dashboard.json, kept up to date by the --loop scanner."""

    def __init__(self, cfg: dict, interval: int, paused: bool):
        previous = _read_json(DASHBOARD_FILE)
        now = dt.datetime.now(tz=ET).isoformat(timespec="seconds")
        self.data = {
            "pid": os.getpid(), "host": socket.gethostname(), "started_at": now,
            "interval_minutes": interval,
            "hours": "04:00-20:00 ET" if cfg["data"].get("include_prepost") else "09:30-16:00 ET",
            "slack_webhook": bool(webhook_url()), "paused": paused, "state": "idle",
            "tickers": None,                              # dashboard's choice; None = all
            "universe": universe_tickers(cfg),            # what the dashboard's dropdown lists
            "last_check": None, "last_result": None, "message": None, "next_check": None,
            "last_scan": previous.get("last_scan"),       # keep showing results across restarts
            "scan_now_handled": None, "stopped_at": None,
        }
        self.saved = 0.0

    def save(self, **changes) -> None:
        self.data.update(changes)
        self.data["heartbeat"] = dt.datetime.now(tz=ET).isoformat(timespec="seconds")
        try:
            write_json_atomic(DASHBOARD_FILE, self.data)
        except OSError as exc:
            print(f"Couldn't update {DASHBOARD_FILE.name}: {exc}", file=sys.stderr, flush=True)
        self.saved = time.monotonic()


def run_loop(cfg: dict, args) -> int:
    interval = int(args.interval or cfg.get("interval_minutes", 15))
    align = bool(cfg.get("align_to_bar_close", True))
    delay = int(cfg.get("post_close_delay_seconds", 20))
    print(f"Looping every {interval} min (Ctrl-C to stop)", file=sys.stderr, flush=True)
    url = webhook_url() if args.post_slack else None

    def slack(event: str, paused: bool = False) -> None:
        msg = lifecycle_message(cfg, event, interval, paused)
        if url and msg:
            for err in post_to_slack([msg], url):
                print(f"Slack post failed: {err}", file=sys.stderr, flush=True)

    def stamp() -> str:
        return dt.datetime.now(tz=ET).isoformat(timespec="seconds")

    control = read_control()
    paused = control["paused"]
    handled = control["scan_now"]          # ignore requests made before this start
    selection = selected_tickers(cfg, control["tickers"])
    pos_sig = positions_signature()
    status = LoopStatus(cfg, interval, paused)
    status.save(scan_now_handled=handled, tickers=selection)
    slack("start", paused)
    if selection:
        print(f"{dt.datetime.now(tz=ET):%Y-%m-%d %H:%M} Scanning only the {len(selection)} tickers chosen in the "
              f"dashboard: {', '.join(selection)}", file=sys.stderr, flush=True)
    if paused:
        print(f"{dt.datetime.now(tz=ET):%Y-%m-%d %H:%M} Paused from the dashboard; not scanning.",
              file=sys.stderr, flush=True)

    def positions(reason: str) -> None:
        """Price your positions, post newly crossed loss alerts, show them on the dashboard."""
        if not read_positions():
            status.save(positions=[], positions_checked=stamp())
            return
        try:
            rows, pending = check_positions(cfg)
        except Exception as exc:
            print(f"{dt.datetime.now(tz=ET):%Y-%m-%d %H:%M} position check failed: {exc}", file=sys.stderr, flush=True)
            return
        for a in pending:
            print(f"{dt.datetime.now(tz=ET):%Y-%m-%d %H:%M} Position alert: {a['message'].splitlines()[0]}",
                  file=sys.stderr, flush=True)
        for err in deliver_position_alerts(pending, rows, url):
            print(f"Slack post failed, will retry next check: {err}", file=sys.stderr, flush=True)
        status.save(positions=rows, positions_checked=stamp())

    def check(force: bool = False) -> None:
        overrides = {}
        if force:
            overrides["force"] = True
        if selection:                       # the dashboard's choice wins over --tickers
            overrides["tickers"] = ",".join(selection)
        run_args = argparse.Namespace(**{**vars(args), **overrides}) if overrides else args
        status.save(state="scanning", scan_started=stamp())
        try:
            scan = scan_once(cfg, run_args)
            emit(scan, cfg, args)
            if scan.get("status") == "market_closed":
                status.save(state="idle", last_check=stamp(), last_result="market_closed",
                            message="Outside scan hours; skipped.")
            else:
                s = scan_summary(scan, forced=force)
                positions("scan")
                status.save(state="idle", last_check=stamp(), last_result="scanned", last_scan=s,
                            message=f"{s['tickers_scanned']} ETFs scanned, {s['signal_count']} signal(s), "
                                    f"{s['error_count']} error(s)" + (" (Scan now)" if force else ""))
        except Exception as exc:
            print(f"{dt.datetime.now(tz=ET):%Y-%m-%d %H:%M} scan failed: {exc}", file=sys.stderr, flush=True)
            status.save(state="idle", last_check=stamp(), last_result="failed", message=str(exc)[:300])

    next_run = time.time()                  # first check straight away
    try:
        while True:
            control = read_control()
            if control["paused"] != paused:
                paused = control["paused"]
                print(f"{dt.datetime.now(tz=ET):%Y-%m-%d %H:%M} "
                      f"{'Paused' if paused else 'Resumed'} from the dashboard.", file=sys.stderr, flush=True)
                slack("pause" if paused else "resume")
                status.save(paused=paused)
                if not paused:
                    next_run = time.time()   # resume -> check right away
            sig = positions_signature()
            if sig != pos_sig:                  # positions added / removed in the dashboard
                pos_sig = sig
                positions("changed")
            chosen = selected_tickers(cfg, control["tickers"])
            if chosen != selection:
                selection = chosen
                print(f"{dt.datetime.now(tz=ET):%Y-%m-%d %H:%M} Tickers changed from the dashboard: "
                      f"{', '.join(selection) if selection else 'all'}", file=sys.stderr, flush=True)
                msg = selection_message(cfg, selection)
                if url and msg:
                    for err in post_to_slack([msg], url):
                        print(f"Slack post failed: {err}", file=sys.stderr, flush=True)
                status.save(tickers=selection)
                next_run = time.time()       # apply it straight away (within scan hours)
            if control["scan_now"] and control["scan_now"] != handled:
                handled = control["scan_now"]
                print(f"{dt.datetime.now(tz=ET):%Y-%m-%d %H:%M} Scan requested from the dashboard.",
                      file=sys.stderr, flush=True)
                check(force=True)
                status.save(scan_now_handled=handled)
            if time.time() >= next_run:
                if paused:
                    status.save(last_check=stamp(), last_result="paused",
                                message="Paused from the dashboard; skipped.")
                else:
                    check()
                next_run = time.time() + seconds_until_next_run(dt.datetime.now(tz=ET), interval, align, delay)
                status.save(next_check=dt.datetime.fromtimestamp(next_run, tz=ET).isoformat(timespec="seconds"))
            elif time.monotonic() - status.saved >= HEARTBEAT_SECONDS:
                status.save()
            time.sleep(max(0.2, min(POLL_SECONDS, next_run - time.time())))
    except KeyboardInterrupt:
        status.save(state="stopped", stopped_at=stamp())
        slack("stop")
        return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.add_argument("--all", action="store_true", help="include every scanned ticker, not just alerts")
    p.add_argument("--force", action="store_true", help="scan even when the market is closed")
    p.add_argument("--tickers", help="comma-separated subset / ad-hoc tickers")
    p.add_argument("--timeframes", "--timeframe", dest="timeframes",
                   help="override data.timeframes, comma-separated (e.g. 1h,4h,1d)")
    p.add_argument("--source", help="override data.source (yfinance | yahoo | csv)")
    p.add_argument("--loop", action="store_true", help="keep scanning every interval")
    p.add_argument("--interval", type=int, help="override interval_minutes for --loop")
    p.add_argument("--no-state", action="store_true", help="don't read/write new-vs-ongoing state")
    p.add_argument("--post-slack", action="store_true",
                   help="post alerts/status straight to a Slack incoming webhook "
                        "(SLACK_WEBHOOK_URL or slack_webhook_url.txt) instead of via Claude")
    p.add_argument("--test-slack", action="store_true", help="post one test message via the webhook and exit")
    p.add_argument("--webull-login", action="store_true",
                   help="log in to the Webull OpenAPI (approve the request in the Webull app), check data access, and exit")
    p.add_argument("--check", metavar="TICKER[,TICKER]",
                   help="before buying: does the 4h chart of each fund's underlying lean your way? (e.g. SOXL,SOXS)")
    p.add_argument("--positions", action="store_true",
                   help="price the positions saved from the dashboard, show their loss, and post any new loss alerts "
                        "(with --post-slack)")
    p.add_argument("--announce", choices=["start", "stop"],
                   help="post the started/stopped status message via the webhook and exit")
    args = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):   # Windows consoles default to cp1252
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    cfg = load_config(args.config)
    if args.timeframes:
        cfg["data"]["timeframes"] = args.timeframes
    if args.source:
        cfg["data"]["source"] = args.source

    if args.test_slack:
        url = webhook_url()
        if not url:
            print(f"No webhook URL: set SLACK_WEBHOOK_URL or create {WEBHOOK_FILE}", file=sys.stderr)
            return 2
        errs = post_to_slack([f":white_check_mark: **ETF scanner test** from {socket.gethostname()} · "
                              f"{dt.datetime.now(tz=ET):%H:%M} ET. Slack posting works."], url)
        print("\n".join(errs) or "Test message posted.", file=sys.stderr if errs else sys.stdout)
        return 1 if errs else 0

    if args.webull_login:
        import webull_source as wb
        print("Requesting a Webull OpenAPI login. If asked, approve it in the Webull app "
              f"(waiting up to {wb.LOGIN_TOKEN_WAIT // 60} min)...", flush=True)
        result = wb.login()
        result["at"] = dt.datetime.now(tz=ET).isoformat(timespec="seconds")
        exp = wb.token_expiry()
        result["token_expires"] = exp.isoformat(timespec="seconds") if exp else None
        write_json_atomic(SKILL_DIR / "state" / "webull_login.json", result)
        print(("Webull: " if result["ok"] else "Webull problem: ") + result["message"]
              + (f" (login valid until {exp:%a %b %d})" if result["ok"] and exp else ""), flush=True)
        return 0 if result["ok"] else 1

    if args.check:
        results, failed = [], False
        for t in [x.strip() for x in args.check.split(",") if x.strip()]:
            try:
                results.append(entry_check(cfg, t))
            except Exception as exc:
                failed = True
                results.append({"fund": t.upper(), "error": f"{type(exc).__name__}: {exc}"})
        if args.json:
            print(json.dumps(results, indent=2, default=str))
        else:
            for c in results:
                print("\n".join(entry_check_text(c)) if "error" not in c else f"{c['fund']}: check failed: {c['error']}")
                print()
        return 1 if failed else 0

    if args.positions:
        rows, pending = check_positions(cfg)
        msgs = [a["message"] for a in pending]
        if args.json:
            print(json.dumps({"positions": rows, "alerts": msgs}, indent=2, default=str))
        else:
            if not rows:
                print(f"No positions saved (add them in the dashboard's My positions box; file: {POSITIONS_FILE})")
            for r in rows:
                if r["error"]:
                    print(f"{r['ticker']:<6} paid ${r['entry']:,.2f}  price unavailable: {r['error']}")
                else:
                    print(f"{r['ticker']:<6} paid ${r['entry']:,.2f}  now ${r['price']:,.2f}  {r['change_pct']:+.1f}%"
                          + (f"  {r['held']} held" if r["held"] else "")
                          + (f"  (alerted at -{r['alerted']:g}%)" if r["alerted"] else ""))
            for m in msgs:
                print("\n" + m)
        if args.post_slack and pending:            # without --post-slack this is a dry run: nothing is recorded
            for err in deliver_position_alerts(pending, rows, webhook_url()):
                print(f"Slack post failed: {err}", file=sys.stderr)
        elif pending and not args.json:
            print("\n(Not posted and not marked as sent: add --post-slack to send these.)")
        return 0

    if args.announce:
        url, msg = webhook_url(), lifecycle_message(cfg, args.announce, int(cfg.get("interval_minutes", 15)))
        if url and msg:
            errs = post_to_slack([msg], url)
            print("\n".join(errs) or "Posted.", file=sys.stderr if errs else sys.stdout)
            return 1 if errs else 0
        return 0

    if not args.loop:
        emit(scan_once(cfg, args), cfg, args)
        return 0

    return run_loop(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
