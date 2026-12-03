"""What the desktop window (dashboard.py) and the web dashboard (web_dashboard.py)
share: the Settings list, the back-test scorecard, the 4h-lean check, the
"ETFs to scan" choice, manual positions and the Windows scheduled task.

Nothing here imports tkinter, so the web dashboard (and its tests) don't need it.
Functions that touch a file take its path, so each dashboard (and its tests) can
point them at its own copy.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import math
import os
import subprocess
import time
import uuid
from pathlib import Path
from zoneinfo import ZoneInfo

SKILL_DIR = Path(__file__).resolve().parent.parent
CONFIG_FILE = SKILL_DIR / "config.yaml"
EDGES_FILE = SKILL_DIR / "backtest_edges.json"
LOG_FILE = SKILL_DIR / "logs" / "scanner.log"
TASK_NAME = "ETF Signal Scanner"
ET = ZoneInfo("America/New_York")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# the modules the --loop scanner loads (a change to one of them needs a Restart)
SCANNER_MODULES = ("scan", "pattern_alerts", "edges", "daily_method", "market_outlook", "ma_moves", "snapshot",
                   "patterns", "setups", "gaps", "trendlines", "webull_source", "alpaca_source", "webull_account")
VERDICT_ORDER = {"edge": 0, "weak": 1, "worse": 2, "none": 3, "few": 4}


# ---------------------------------------------------------------- files and times
def read_json(path: Path) -> dict:
    for _ in range(3):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except FileNotFoundError:
            return {}
        except (OSError, json.JSONDecodeError):
            time.sleep(0.05)       # being replaced this instant; try again
    return {}


def write_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(data, indent=2))
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:     # Windows: the other side has it open this instant
            time.sleep(0.05)
    tmp.unlink(missing_ok=True)
    raise OSError(f"Couldn't write {path}")


def now_et() -> dt.datetime:
    return dt.datetime.now(tz=ET)


def parse_time(s) -> dt.datetime | None:
    try:
        return dt.datetime.fromisoformat(s).astimezone(ET) if s else None
    except (TypeError, ValueError):
        return None


def scanner_alive(d: dict, now: dt.datetime | None = None) -> bool:
    """The scanner refreshes its heartbeat every 30 s while idle; a scan can
    take a few minutes, so allow longer while one is in progress."""
    hb = parse_time(d.get("heartbeat"))
    if not hb or d.get("state") == "stopped":
        return False
    limit = 20 * 60 if d.get("state") == "scanning" else 120
    return ((now or now_et()) - hb).total_seconds() < limit


def code_changed_at(config_file: Path = CONFIG_FILE) -> dt.datetime | None:
    """When the code the scanner loads (not the dashboards or the back-tests) or config.yaml last changed."""
    newest = 0.0
    for p in [*(SKILL_DIR / "scripts" / f"{m}.py" for m in SCANNER_MODULES), config_file]:
        try:
            newest = max(newest, p.stat().st_mtime)
        except OSError:
            pass
    return dt.datetime.fromtimestamp(newest, tz=ET) if newest else None


def log_tail(lines: int = 60, path: Path = LOG_FILE) -> list[str]:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 64 * 1024))
            text = f.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    return text.splitlines()[-lines:]


# ---------------------------------------------------------------- which ETFs to scan
def load_universe(config_file: Path = CONFIG_FILE) -> list[dict]:
    """Every ticker config.yaml scans, in its order: [{ticker, name}, ...] (the fallback
    when the scanner hasn't handed it over in dashboard.json yet; imports pandas, so slow)."""
    try:
        import scan
        return scan.universe_tickers(scan.load_config(config_file))
    except Exception:              # unreadable config: the list is simply empty
        return []


def chosen_tickers(control: dict, universe: list[dict]) -> list[str] | None:
    """The tickers picked, in config order; None = all of them
    (nothing saved, everything picked, or the saved ones no longer exist)."""
    saved = control.get("tickers")
    if not isinstance(saved, list):
        return None
    wanted = {str(t).strip().upper() for t in saved if str(t).strip()}
    if not universe:               # ETF list not known yet: trust what was saved
        return sorted(wanted) or None
    keep = [u["ticker"] for u in universe if u["ticker"] in wanted]
    return keep if keep and len(keep) < len(universe) else None


# ---------------------------------------------------------------- manual positions
def parse_position(ticker: str, price: str, shares: str, now: dt.datetime | None = None) -> tuple[dict | None, str]:
    """Validate the My positions form: (position, "") or (None, what's wrong)."""
    t = str(ticker).strip().upper()
    if not t or len(t) > 10 or not all(ch.isalnum() or ch in ".-" for ch in t):
        return None, "Enter the fund's ticker, e.g. SOXL."
    try:
        entry = float(str(price).strip().lstrip("$").replace(",", ""))
    except ValueError:
        entry = 0
    if not math.isfinite(entry) or entry <= 0:          # also rejects "nan" / "inf"
        return None, "Enter the price you paid per share, e.g. 45.84."
    qty = None
    if str(shares or "").strip():
        try:
            qty = float(str(shares).strip().replace(",", ""))
        except ValueError:
            qty = 0
        if not math.isfinite(qty) or qty <= 0:
            return None, "Shares must be a positive number (or leave it empty)."
        qty = int(qty) if qty.is_integer() else qty
    opened = (now or now_et()).isoformat(timespec="seconds")
    # unique even for two entries of the same fund in the same second
    return {"id": f"{t}-{opened}-{uuid.uuid4().hex[:6]}", "ticker": t, "entry": entry, "shares": qty,
            "opened": opened}, ""


# ---------------------------------------------------------------- 4h-lean check before buying
def run_check(ticker: str, config_file: Path = CONFIG_FILE) -> tuple[dict | None, list[str]]:
    """(result, text lines) or (None, [error]). Downloads candles: run it off the UI thread."""
    try:
        import scan                     # pandas / data sources: loaded on first check only
        c = scan.entry_check(scan.load_config(config_file), ticker)
        return c, scan.entry_check_text(c)
    except Exception as exc:
        return None, [f"Couldn't check {ticker.upper()}: {exc}"]


# ---------------------------------------------------------------- Windows scheduled task
def task_state() -> str | None:
    """'Running' / 'Ready' / 'Disabled', or None if the task isn't installed."""
    if os.name != "nt":
        return None
    try:
        out = subprocess.run(["schtasks", "/query", "/tn", TASK_NAME, "/fo", "csv", "/nh"],
                             capture_output=True, text=True, timeout=15, creationflags=NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    rows = list(csv.reader(io.StringIO(out.stdout.strip())))
    return rows[0][-1] if rows and rows[0] else None


def run_task() -> tuple[bool, str]:
    if os.name != "nt":
        return False, "Starting the scanner from here only works on Windows (scheduled task)."
    try:
        out = subprocess.run(["schtasks", "/run", "/tn", TASK_NAME],
                             capture_output=True, text=True, timeout=30, creationflags=NO_WINDOW)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    return out.returncode == 0, (out.stdout + out.stderr).strip()


# ---------------------------------------------------------------- Settings
# What Settings shows: (dotted key in config.yaml, default if missing).
SETTING_DEFAULTS = {
    "slack.alert_timeframes": ["1h", "2h", "4h", "1d"], "slack.alert_directions": ["bull"], "slack.charts": True,
    "slack.lost_messages": True, "daily_method.enabled": True, "daily_method.take_profit_note": True,
    "rules.rsi.require": "lead", "outlook.enabled": True, "heartbeat.enabled": True,
    "pattern_alerts.enabled": True, "pattern_alerts.no_edge": False, "pattern_alerts.no_edge_1h_at_close": True,
    "fed.enabled": True, "fed.post_slack": True,
}
TIMEFRAMES = ("1h", "2h", "4h", "1d")
RSI_RULES = ("lead", "all", "any")


def _dig(cfg: dict, key: str, default):
    node = cfg
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def config_defaults(config_file: Path = CONFIG_FILE) -> dict:
    """The values in config.yaml (what 'Reset' goes back to)."""
    try:
        import yaml
        cfg = yaml.safe_load(config_file.read_text()) or {}
    except Exception:
        cfg = {}
    return {k: _dig(cfg, k, v) for k, v in SETTING_DEFAULTS.items()}


def current_settings(settings_file: Path, config_file: Path = CONFIG_FILE) -> dict:
    """config.yaml with the saved Settings on top."""
    saved = read_json(settings_file)
    return {**config_defaults(config_file), **{k: v for k, v in saved.items() if k in SETTING_DEFAULTS}}


def clean_settings(values: dict) -> dict:
    """Only known keys, each of the right type (what a web form sends can't be trusted to be)."""
    out = {}
    for k, v in (values or {}).items():
        if k not in SETTING_DEFAULTS:
            continue
        if k == "slack.alert_timeframes":
            v = [tf for tf in TIMEFRAMES if tf in (v or [])]
        elif k == "slack.alert_directions":
            v = [d for d in ("bull", "bear") if d in (v or [])]
        elif k == "rules.rsi.require":
            if v not in RSI_RULES:
                continue
        else:
            v = bool(v)
        out[k] = v
    return out


def save_settings(values: dict, settings_file: Path, config_file: Path = CONFIG_FILE) -> None:
    """Save only what differs from config.yaml, so config.yaml edits still apply to the rest."""
    base = config_defaults(config_file)
    data = {k: v for k, v in values.items() if k in SETTING_DEFAULTS and v != base.get(k)}
    write_atomic(settings_file, data)


# ---------------------------------------------------------------- back-test scorecard
def scorecard_rows(rsi_mode: str = "lead", edges_file: Path = EDGES_FILE) -> tuple[list[dict], str]:
    """Every rule in backtest_edges.json as a table row, plus when the table was built."""
    t = read_json(edges_file)
    if not t:
        return [], ""
    import pattern_alerts as pa
    rows = []

    def add(area, rule, tf, s, result, versus, verdict=None):
        rows.append({"area": area, "rule": rule, "tf": tf, "verdict": verdict or s.get("verdict", "none"),
                     "n": s.get("n", ""), "result": result, "versus": versus,
                     "z": "" if s.get("z") is None else f"{s['z']:+.1f}", "events": s.get("events", "")})

    for key, s in (t.get("patterns") or {}).items():
        tf, kind, d = key.split("|")
        sg = 1 if d == "bull" else -1
        add("Chart pattern", pa.PATTERN_NAMES.get((kind, d), kind.replace("_", " ")), tf, s,
            f"{sg * s['ret5']:+.2f}% after 5 candles, {s['win5']:.0%} went its way", f"{sg * s['base5']:+.2f}% average candle")
    for key, s in (t.get("setups") or {}).items():
        tf, kind, leg, side = key.split("|")
        add("Setup", f"{pa.SETUP_NAMES.get((kind, leg), kind)} ({side})", tf, s,
            f"{s['avg']:+.2f}% per trade, target first {s['target']:.0%}", f"{s['random']:+.2f}% random entry")
    for key, s in (t.get("gaps") or {}).items():
        d, bucket = key.split("|")
        add("New gap", f"Gap {d} {bucket} fills within 20 days", "1d", s, f"{s['hit']:.0%} filled",
            f"{s['random']:.0%} random day")
    for key, s in (t.get("gap_targets") or {}).items():
        tf, kind, d = key.split("|")
        add("Gap target", f"{pa.PATTERN_NAMES.get((kind, d), kind)} reaches the nearest gap in 20 candles", tf, s,
            f"{s['hit']:.0%} reached it", f"{s['random']:.0%} random entry")
    for key, s in (t.get("weekly_rsi_gap") or {}).items():
        add("Gap target", f"Weekly RSI {key}: a falling day reaches the gap below in 20 days", "1d", s,
            f"{s['hit']:.0%} reached it", f"{s['random']:.0%} random entry")
    base = (t.get("weekly") or {}).get("all weeks")
    for key, s in (t.get("weekly") or {}).items():
        if key == "all weeks" or not base:
            continue
        add("Weekly", f"Friday close {pa.closed_where(key)}", "1wk", s,
            f"{s['fwd']:+.1f}% over {s['weeks']} weeks, higher {s['up']:.0%} of the time",
            f"{base['fwd']:+.1f}%, {base['up']:.0%} all weeks")
    sig = t.get("signals") or {}
    mode = rsi_mode if any(k.startswith(rsi_mode + "|") for k in sig) else "lead"
    for key, s in sig.items():
        m, tf, d, level = key.split("|")
        if m != mode:
            continue
        sg = 1 if d == "bull" else -1
        add("Scanner alert", f"{'Bullish' if d == 'bull' else 'Bearish'} {level}", tf, s,
            f"{sg * s['ret5']:+.2f}% after 5 candles" + (f", {s['win5']:.0%} went its way" if s.get("win5") is not None else ""),
            f"{sg * s['base5']:+.2f}% average candle")
    meth = t.get("method") or {}
    o = meth.get("overall")
    if o:
        add("Daily method", "Daily long method (4h-confirmed entry, MACD exit)", "1d", o,
            f"{o['avg']:+.2f}% per trade, {o['win']:.0%} won, {o['days']:.0f} days", f"{o['hold_avg']:+.2f}% just holding")
    b = meth.get("bullish pattern before entry")
    v = ((b or {}).get("variants") or {}).get("full|4h-conf|macd-back")
    if b and v:
        add("Daily method", "…after a bullish breakout the week before (did worse)", "1d",
            {"n": v["with"], "z": b.get("z"), "events": v.get("events", "")},
            f"{v['with_avg']:+.2f}% per trade, {v['with_win']:.0%} won",
            f"{v['without_avg']:+.2f}% without one ({v['without']} trades)",
            verdict=("worse" if b.get("clear") else "weak") if b.get("verdict") == "worse" else "none")
    rows.sort(key=lambda r: (VERDICT_ORDER.get(r["verdict"], 9), r["area"], r["tf"], r["rule"]))
    built = parse_time(t.get("built"))
    return rows, (f"{built:%a %b %d %H:%M}" if built else "")


# ---------------------------------------------------------------- candle chart with indicators and drawings
CHART_TFS = ("15m", "1h", "2h", "4h", "1d")
CHART_BARS = {"15m": 220, "1h": 200, "2h": 180, "4h": 160, "1d": 200}
_chart_cache: dict = {}


def _series(values) -> list:
    out = []
    for v in values:
        try:
            f = float(v)
        except (TypeError, ValueError):
            f = float("nan")
        out.append(round(f, 4) if math.isfinite(f) else None)
    return out


def chart_drawings(df, ind, offset: int, tf: str) -> dict:
    """What the scanner sees on these candles, in the sent window's candle indexes:
    pattern breakouts (their lines, target and the breakout candle), long channels and
    wedges, swing setups (their zig-zag, target and stop), and unfilled daily gaps."""
    import patterns as pt
    import setups as su
    import trendlines as tl
    n = len(df)
    out = {"lines": [], "hlines": [], "zones": [], "markers": []}

    def keep(i) -> bool:
        return i >= offset

    def line(x0, y0, x1, y1, kind, label=""):
        if x1 < offset:
            return
        if x0 < offset and x1 != x0:                 # clip to the window's first candle
            y0 = y0 + (y1 - y0) * (offset - x0) / (x1 - x0)
            x0 = offset
        out["lines"].append({"x0": int(x0) - offset, "y0": round(float(y0), 4), "x1": int(x1) - offset,
                             "y1": round(float(y1), 4), "kind": kind, "label": label})

    try:
        import pattern_alerts as pa
        names = pa.PATTERN_NAMES
        setup_names = pa.SETUP_NAMES
    except Exception:
        names, setup_names = {}, {}
    try:
        breaks = [e for e in pt.detect(df, start=max(40, offset)) if keep(e["i"])][-2:]
    except Exception:
        breaks = []
    for e in breaks:
        d = e["direction"]
        name = names.get((e["kind"], d), e["kind"].replace("_", " "))
        for ln in e.get("lines") or []:
            line(*ln, kind="pattern")
        out["markers"].append({"i": int(e["i"]) - offset, "dir": d, "label": name})
        out["hlines"].append({"y": round(float(e["target"]), 4), "kind": "target", "label": f"{name} target",
                              "from": int(e["i"]) - offset})
    try:
        structures = (tl.channels(df, top=1) + tl.wedges(df, top=1)) if n >= 60 else []
    except Exception:
        structures = []
    for s in structures:
        a = max(int(s["start"]), offset)
        for side in ("upper", "lower"):
            m, b = s[side]
            line(a, m * a + b, n - 1, m * (n - 1) + b, kind="trend",
                 label=s["kind"].replace("_", " ") if side == "upper" else "")
    try:
        found = [s for s in su.find(ind) if keep(int(s["i"]))][-1:]
    except Exception:
        found = []
    h, lo = df["high"].to_numpy(float), df["low"].to_numpy(float)
    for s in found:
        lows_first = s["kind"] in ("higher_low", "hs_bottom")
        if s.get("direction") == "short":
            lows_first = not lows_first
        pts = [(r, float(lo[r] if (k % 2 == 0) == lows_first else h[r])) for k, r in enumerate(s["refs"])]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            line(x0, y0, x1, y1, kind="setup")
        name = setup_names.get((s["kind"], s.get("leg")), s["kind"].replace("_", " "))
        d = "bull" if s["direction"] == "long" else "bear"
        out["markers"].append({"i": int(s["i"]) - offset, "dir": d, "label": name})
        out["hlines"] += [{"y": round(float(s["target"]), 4), "kind": "target", "label": "setup target", "from": int(s["i"]) - offset},
                          {"y": round(float(s["stop"]), 4), "kind": "stop", "label": "setup stop", "from": int(s["i"]) - offset}]
    if tf == "1d":
        try:
            import gaps as gp
            for g in gp.find(df):
                if g["filled"] is None:
                    out["zones"].append({"y0": round(float(g["bottom"]), 4), "y1": round(float(g["top"]), 4),
                                         "from": max(int(g["i"]), offset) - offset, "label": f"open gap {g['dir']}"})
        except Exception:
            pass
    out["markers"].sort(key=lambda m: m["i"])
    return out


def chart_payload(ticker: str, tf: str, bars, cfg: dict, source: str = "", note: str | None = None,
                  show: int | None = None) -> dict:
    """Candles, the scanner's indicators and drawings for the web chart (pure: bars in, JSON out)."""
    import scan
    ind = scan.compute_indicators(bars, cfg["indicators"])
    n = len(ind)
    offset = max(0, n - int(show or CHART_BARS.get(tf, 200)))
    win = ind.iloc[offset:]
    rsi_lengths = [int(x) for x in cfg["indicators"]["rsi"]["lengths"]]
    verdict = None
    if n >= scan.min_bars_needed(cfg["indicators"]):
        v = scan.analyze(bars, cfg)
        verdict = {"bull_met": v["bull"]["met"], "bear_met": v["bear"]["met"], "enabled": v["bull"]["enabled"],
                   "bull_level": v["bull"]["level"], "bear_level": v["bear"]["level"],
                   "bull_conditions": v["bull"]["conditions"], "bear_conditions": v["bear"]["conditions"]}
    return {
        "ticker": ticker, "tf": tf, "source": source, "note": note,
        "t": [int(ts.timestamp()) for ts in win.index],
        "o": _series(win["open"]), "h": _series(win["high"]), "l": _series(win["low"]), "c": _series(win["close"]),
        "v": _series(win["volume"]) if "volume" in win else [],
        "bb": {"u": _series(win["bb_upper"]), "m": _series(win["bb_mid"]), "l": _series(win["bb_lower"])},
        "rsi": {str(k): _series(win[f"rsi{k}"]) for k in rsi_lengths if f"rsi{k}" in win},
        "stoch": {"k": _series(win["stoch_k"]), "d": _series(win["stoch_d"])},
        "macd": {"m": _series(win["macd"]), "s": _series(win["macd_signal"]), "h": _series(win["macd_hist"])},
        "verdict": verdict,
        "drawings": chart_drawings(bars, ind, offset, tf),
    }


def load_chart(ticker: str, tf: str, config_file: Path = CONFIG_FILE, max_age: float = 60) -> dict:
    """Download candles (the scanner's data source and its fallback) and build chart_payload. Cached a minute."""
    ticker, tf = ticker.upper(), tf.lower()
    if tf not in CHART_TFS:
        raise ValueError(f"timeframe must be one of {', '.join(CHART_TFS)}")
    hit = _chart_cache.get((ticker, tf))
    if hit and time.time() - hit[0] < max_age:
        return hit[1]
    import scan
    cfg = scan.load_config(config_file)
    data_cfg = dict(cfg["data"])
    note = None

    def fetch(dc):
        session = None
        if dc.get("source", "yfinance") == "yahoo":
            import requests
            session = requests.Session()
        return scan.load_bars(ticker, [tf], dc, session)[tf]
    try:
        bars = fetch(data_cfg)
    except Exception as exc:
        fallback = data_cfg.get("fallback_source")
        if data_cfg.get("source") not in ("webull", "alpaca") or not fallback:
            raise
        note = f"{str(data_cfg.get('source', '')).title()} unavailable ({exc}); showing {fallback} data"
        data_cfg["source"] = fallback
        bars = fetch(data_cfg)
    if bars is None or bars.empty:
        raise RuntimeError(f"no {tf} data for {ticker}")
    out = chart_payload(ticker, tf, bars, cfg, source=str(data_cfg.get("source", "")), note=note)
    _chart_cache[(ticker, tf)] = (time.time(), out)
    return out
