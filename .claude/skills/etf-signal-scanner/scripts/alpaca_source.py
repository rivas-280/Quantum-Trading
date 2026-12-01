"""Alpaca market-data candles for the scanner, via Alpaca's official SDK (pip package alpaca-py).

Used when config.yaml has `data.source: alpaca`. Needs an Alpaca API key ID and
secret (paper or live account keys both work for market data), saved by
`scan.py --alpaca-keys` in ../alpaca_credentials.yaml (git-ignored), or set in
the environment as ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY (or APCA_API_KEY_ID /
APCA_API_SECRET_KEY).

Feeds (data.alpaca_feed):
  iex          free, real time, trades on the IEX exchange only (a small share of
               volume: prices track the market closely, volume is much lower)
  delayed_sip  free, every US exchange, 15 minutes late
  sip          every US exchange in real time (Alpaca's paid market-data plan)

Alpaca's hourly bars start on the clock hour (10:00, 11:00), not at the 09:30
open, so 1h / 2h / 3h / 4h candles are built from 30-minute bars anchored the way
the rest of the scanner does it (09:30, or 04:00 with extended hours).
"""

from __future__ import annotations

import datetime as dt
import os
import threading
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yaml

SKILL_DIR = Path(__file__).resolve().parent.parent
CREDENTIALS_FILE = SKILL_DIR / "alpaca_credentials.yaml"
ET = ZoneInfo("America/New_York")

FEEDS = ("iex", "delayed_sip", "sip")
# scanner interval -> (amount, unit) of Alpaca's TimeFrame
INTERVALS = {"1m": (1, "Minute"), "5m": (5, "Minute"), "15m": (15, "Minute"), "30m": (30, "Minute"),
             "1d": (1, "Day")}
DEFAULT_DAYS = {"intraday": 120, "daily": 730}
REG_OPEN, REG_CLOSE = dt.time(9, 30), dt.time(16, 0)
EXT_OPEN, EXT_CLOSE = dt.time(4, 0), dt.time(20, 0)

_client = None
_client_key = None
_client_lock = threading.Lock()


class AlpacaError(RuntimeError):
    """Alpaca data can't be used right now (no keys, bad keys, no access, outage)."""


def credentials() -> tuple[str, str]:
    key = os.environ.get("ALPACA_API_KEY_ID") or os.environ.get("APCA_API_KEY_ID")
    secret = os.environ.get("ALPACA_API_SECRET_KEY") or os.environ.get("APCA_API_SECRET_KEY")
    if key and secret:
        return key.strip(), secret.strip()
    if not CREDENTIALS_FILE.exists():
        raise AlpacaError(f"no {CREDENTIALS_FILE.name}; run scan.py --alpaca-keys to save your Alpaca API key")
    try:
        creds = yaml.safe_load(CREDENTIALS_FILE.read_text()) or {}
    except yaml.YAMLError as exc:
        raise AlpacaError(f"{CREDENTIALS_FILE.name} isn't valid YAML: {exc}") from None
    key, secret = str(creds.get("key_id") or "").strip(), str(creds.get("secret_key") or "").strip()
    if not key or not secret:
        raise AlpacaError(f"key_id / secret_key missing in {CREDENTIALS_FILE.name}")
    return key, secret


def save_credentials(key: str, secret: str) -> Path:
    CREDENTIALS_FILE.write_text(yaml.safe_dump({"key_id": key.strip(), "secret_key": secret.strip()}))
    try:
        os.chmod(CREDENTIALS_FILE, 0o600)
    except OSError:
        pass
    reset_client()
    return CREDENTIALS_FILE


def _make_client(key: str, secret: str):
    from alpaca.data.historical import StockHistoricalDataClient
    return StockHistoricalDataClient(key, secret, raw_data=True)


def client():
    global _client, _client_key
    key, secret = credentials()
    with _client_lock:
        if _client is None or _client_key != key:
            try:
                _client = _make_client(key, secret)
            except ImportError as exc:
                raise AlpacaError(f"alpaca-py isn't installed ({exc}); run pip install alpaca-py") from None
            _client_key = key
        return _client


def reset_client() -> None:
    global _client, _client_key
    with _client_lock:
        _client, _client_key = None, None


def plan(tf_minutes: int, interval: str) -> tuple[str, bool]:
    """(Alpaca interval to download, build by resampling?) for a scanner timeframe."""
    if tf_minutes >= 1440:
        return "1d", False
    if tf_minutes >= 60:
        return "30m", True
    if interval in INTERVALS:
        return interval, False
    return "1m", True                     # e.g. 2m


def history_days(interval: str, data_cfg: dict) -> int:
    days = {**DEFAULT_DAYS, **(data_cfg.get("alpaca_history_days") or {})}
    return int(days["daily" if interval == "1d" else "intraday"])


def _timeframe(interval: str):
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    amount, unit = INTERVALS[interval]
    return TimeFrame(amount, getattr(TimeFrameUnit, unit))


def _frame(rows: list[dict], interval: str, prepost: bool) -> pd.DataFrame:
    """Raw Alpaca bars -> OHLCV indexed by bar start in ET; intraday trimmed to the session."""
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df = pd.DataFrame(rows)
    idx = pd.to_datetime(df["t"], utc=True).dt.tz_convert(ET)
    out = pd.DataFrame({"open": df["o"].astype(float), "high": df["h"].astype(float), "low": df["l"].astype(float),
                        "close": df["c"].astype(float), "volume": df["v"].astype(float)})
    out.index = pd.DatetimeIndex(idx)
    if interval == "1d":                  # one candle per trading day, stamped at midnight ET like Yahoo's
        out.index = out.index.normalize()
        return out[~out.index.duplicated(keep="last")]
    t = out.index.time
    lo, hi = (EXT_OPEN, EXT_CLOSE) if prepost else (REG_OPEN, REG_CLOSE)
    return out[(t >= lo) & (t < hi)]


def fetch_bars(tickers: list[str], interval: str, days: int, prepost: bool, feed: str = "iex",
               now: dt.datetime | None = None) -> dict[str, pd.DataFrame]:
    """{TICKER: bars} for every ticker in one (paged) request."""
    if not tickers:
        return {}
    feed = (feed or "iex").lower()
    if feed not in FEEDS:
        raise AlpacaError(f"unknown data.alpaca_feed {feed!r} (use one of {', '.join(FEEDS)})")
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    now = now or dt.datetime.now(dt.timezone.utc)
    syms = sorted({t.upper() for t in tickers})
    req = StockBarsRequest(symbol_or_symbols=syms, timeframe=_timeframe(interval),
                           start=now - dt.timedelta(days=days), adjustment=Adjustment.SPLIT,
                           feed=DataFeed(feed))
    try:
        raw = client().get_stock_bars(req)
    except AlpacaError:
        raise
    except Exception as exc:
        reset_client()
        text = str(exc)
        try:
            status = getattr(exc, "status_code", None)
        except Exception:                 # APIError.status_code can raise if there's no response
            status = None
        if status == 401:
            raise AlpacaError("Alpaca didn't accept the API key (401); run scan.py --alpaca-keys again") from None
        if status == 403:
            raise AlpacaError(f"Alpaca refused the {feed} feed (403: {text[:120]}); without a paid data plan "
                              "use data.alpaca_feed: iex or delayed_sip") from None
        raise AlpacaError(f"{type(exc).__name__}: {text[:200]}") from None
    raw = raw or {}
    return {s: _frame(raw.get(s) or [], interval, prepost) for s in syms}


def check() -> str:
    """One small request to prove the saved keys work; returns a short description."""
    bars = fetch_bars(["SPY"], "1d", 10, False)
    got = bars.get("SPY")
    if got is None or got.empty:
        raise AlpacaError("Alpaca answered, but returned no SPY candles")
    return f"Alpaca OK: SPY closed ${got.close.iloc[-1]:,.2f} on {got.index[-1]:%a %b %d}"
