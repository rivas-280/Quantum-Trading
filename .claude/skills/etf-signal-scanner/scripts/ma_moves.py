"""Track how far price moves back toward the 20-period moving average (the
Bollinger middle band) after each new SIGNAL.

A bullish signal fires with price at / below the lower band, so the expected
move is up to the 20 MA; a bearish one fires at / above the upper band and the
expected move is down to it. For every timeframe that newly triggers, a move is
opened at the alert price and followed on that timeframe's candles:

  progress  how much of the way to the 20 MA price got, in % of the distance
            (100% = reached it). The MA moves too, so each candle is measured
            against that candle's own MA: bull (high - entry) / (MA - entry).
  hit       a candle's high (bull) / low (bear) reached its 20 MA.
  against   how far price went the other way first, in % of the starting distance.

The signal candle itself only counts with its close, because its high / low may
be from before the alert. A move closes as "hit" on the first candle that
reaches the MA, or as "missed" after `ma_moves.max_bars` more candles without
it. Closed moves are appended to logs/ma_moves.csv (one row each) and the
open + recent ones are kept in state/ma_moves.json for the dashboard.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
import os
from pathlib import Path

import pandas as pd

SKILL_DIR = Path(__file__).resolve().parent.parent
STORE_FILE = SKILL_DIR / "state" / "ma_moves.json"
LOG_FILE = SKILL_DIR / "logs" / "ma_moves.csv"
KEEP_CLOSED = 1000          # closed moves kept in the JSON (the CSV keeps everything)
FRAME_COLUMNS = ["high", "low", "close", "bb_mid"]

CSV_FIELDS = ["ticker", "direction", "timeframe", "signal_bar", "alerted_at", "entry", "ma_at_signal",
              "distance_pct", "result", "best_pct", "bars_to_hit", "hit_at", "hit_price", "against_pct",
              "bars_watched", "closed_at", "source"]


def settings(cfg: dict) -> dict:
    m = cfg.get("ma_moves") or {}
    return {"enabled": bool(m.get("enabled", True)), "max_bars": max(1, int(m.get("max_bars", 20)))}


def load(path: Path | None = None) -> dict:
    path = path or STORE_FILE
    try:
        data = json.loads(path.read_text())
        return {"open": list(data.get("open") or []), "closed": list(data.get("closed") or [])}
    except (OSError, json.JSONDecodeError, AttributeError):
        return {"open": [], "closed": []}


def save(store: dict, path: Path | None = None) -> None:
    path = path or STORE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    store["closed"] = store["closed"][-KEEP_CLOSED:]
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(store, indent=1))
    os.replace(tmp, path)


def _f(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


# ---------------------------------------------------------------- opening moves
def open_moves(store: dict, scan: dict, alert_levels: set) -> list[dict]:
    """Start a move for every timeframe that newly triggered at an alert level."""
    have = {m["id"] for m in store["open"]} | {m["id"] for m in store["closed"][-200:]}
    started = []
    for a in scan.get("alerts", []):
        for tf in a.get("new_triggers", []):
            if a["triggers"].get(tf) not in alert_levels:
                continue
            t = a["timeframes"].get(tf) or {}
            ind = t.get("indicators") or {}
            entry, ma = _f(ind.get("close")), _f(ind.get("bb_mid"))
            if entry is None or ma is None or not t.get("last_bar"):
                continue
            bull = a["direction"] == "bull"
            if (ma - entry if bull else entry - ma) <= 0:
                continue                      # already at / past the MA: nothing to measure
            mid = f"{a['ticker']}:{a['direction']}:{tf}:{t['last_bar']}"
            if mid in have:
                continue
            move = {"id": mid, "ticker": a["ticker"], "direction": a["direction"], "timeframe": tf,
                    "signal_bar": t["last_bar"], "alerted_at": scan.get("scanned_at"),
                    "entry": round(entry, 4), "ma_at_signal": round(ma, 4),
                    "distance_pct": round(abs(ma - entry) / entry * 100, 3),
                    "best_pct": 0.0, "against_pct": 0.0, "bars_watched": 0,
                    "result": "open", "source": scan.get("source")}
            store["open"].append(move)
            have.add(mid)
            started.append(move)
    return started


# ---------------------------------------------------------------- following moves
def measure(move: dict, frame: pd.DataFrame, max_bars: int) -> dict:
    """Progress of one move over the candles from its signal candle on.
    Returns the updated fields (pure, so a rescan of the same candles gives the same answer)."""
    start = pd.Timestamp(move["signal_bar"])
    rows = frame[frame.index >= start]
    if rows.empty:
        return {}
    window = rows.iloc[: max_bars + 1]
    bull = move["direction"] == "bull"
    entry, dist0 = move["entry"], abs(move["ma_at_signal"] - move["entry"])
    best, against, hit = -math.inf, 0.0, None
    for i, (ts, r) in enumerate(window.iterrows()):
        mid = _f(r["bb_mid"])
        if mid is None:
            continue
        toward = _f(r["close"] if i == 0 else (r["high"] if bull else r["low"]))
        away = _f(r["close"] if i == 0 else (r["low"] if bull else r["high"]))
        if toward is None:
            continue
        reached = toward >= mid if bull else toward <= mid
        gap = (mid - entry) if bull else (entry - mid)
        moved = (toward - entry) if bull else (entry - toward)
        pct = 100.0 if reached else (moved / gap * 100 if gap > 0 else 0.0)
        best = max(best, min(pct, 100.0))
        if away is not None and dist0 > 0:
            against = max(against, ((entry - away) if bull else (away - entry)) / dist0 * 100)
        if reached:
            hit = {"bars_to_hit": i, "hit_at": ts.isoformat(), "hit_price": round(mid, 4)}
            break
    out = {"best_pct": round(max(best, move.get("best_pct", 0.0)) if best > -math.inf else move.get("best_pct", 0.0), 1),
           "against_pct": round(max(against, move.get("against_pct", 0.0)), 1),
           "bars_watched": (hit["bars_to_hit"] if hit else len(window) - 1)}
    if hit:
        out.update(hit, result="hit", best_pct=100.0)
    elif len(rows) > max_bars + 1:          # max_bars candles after the signal have all closed
        out["result"] = "missed"
    return out


def update(store: dict, frames: dict, max_bars: int, now: dt.datetime) -> list[dict]:
    """Follow every open move with this scan's candles; return the moves that closed.
    `frames` = {(ticker, timeframe): DataFrame with high/low/close/bb_mid}. A move
    whose candles weren't downloaded this scan is left as it is."""
    closed, still = [], []
    stamp = now.isoformat(timespec="seconds")
    for move in store["open"]:
        frame = frames.get((move["ticker"], move["timeframe"]))
        if frame is None or frame.empty:
            still.append(move)
            continue
        if frame.index[0] > pd.Timestamp(move["signal_bar"]):
            move.update(result="missed", note="signal candle no longer in the downloaded history")
        else:
            move.update(measure(move, frame, max_bars))
        if move["result"] in ("hit", "missed"):
            move["closed_at"] = stamp
            closed.append(move)
        else:
            still.append(move)
    store["open"] = still
    store["closed"].extend(closed)
    return closed


def append_csv(moves: list[dict], path: Path | None = None) -> None:
    if not moves:
        return
    path = path or LOG_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        for m in moves:
            w.writerow({k: m.get(k, "") for k in CSV_FIELDS})


def describe(move: dict) -> str:
    """One log line for a closed (or open) move."""
    side = "bullish" if move["direction"] == "bull" else "bearish"
    head = (f"{move['ticker']} {move['timeframe']} {side} signal from {move['entry']:.2f} "
            f"(20 MA {move['ma_at_signal']:.2f}, {move['distance_pct']:.2f}% away)")
    if move["result"] == "hit":
        n = move.get("bars_to_hit", 0)
        return f"{head}: reached the 20 MA after {n} candle{'s' if n != 1 else ''}"
    if move["result"] == "missed":
        return (f"{head}: missed the 20 MA, best {move['best_pct']:.0f}% of the way "
                f"in {move['bars_watched']} candles")
    return f"{head}: {move['best_pct']:.0f}% of the way so far, {move['bars_watched']} candles in"


# ---------------------------------------------------------------- summary
def summarize(closed: list[dict]) -> dict:
    """How often signals reached the 20 MA: overall, and per direction + timeframe."""
    def stats(ms: list[dict]) -> dict:
        hits = [m for m in ms if m["result"] == "hit"]
        bars = sorted(m.get("bars_to_hit", 0) for m in hits)
        return {"signals": len(ms), "hits": len(hits),
                "hit_rate": round(len(hits) / len(ms) * 100, 1) if ms else None,
                "avg_best_pct": round(sum(m.get("best_pct", 0.0) for m in ms) / len(ms), 1) if ms else None,
                "median_bars_to_hit": bars[len(bars) // 2] if bars else None,
                "avg_against_pct": round(sum(m.get("against_pct", 0.0) for m in ms) / len(ms), 1) if ms else None}
    groups: dict[str, list] = {}
    for m in closed:
        groups.setdefault(f"{m['direction']}:{m['timeframe']}", []).append(m)
    return {"all": stats(closed), "groups": {k: stats(v) for k, v in sorted(groups.items())}}


def report(store: dict, timeframes: list[str] | None = None, recent: int = 15) -> str:
    """Plain-text summary for `scan.py --ma-moves`."""
    s = summarize(store["closed"])
    a = s["all"]
    lines = ["Moves back to the 20 MA after a SIGNAL", ""]
    if not a["signals"]:
        lines.append("No finished moves yet.")
    else:
        lines.append(f"All: {a['hits']} of {a['signals']} signals reached the 20 MA ({a['hit_rate']:.0f}%), "
                     f"average best {a['avg_best_pct']:.0f}% of the way, went against first by "
                     f"{a['avg_against_pct']:.0f}% on average.")
        lines += ["", f"  {'Setup':<14}{'Signals':>8}{'Hit MA':>8}{'Hit %':>7}{'Avg best':>10}{'Median bars':>13}"]
        order = {tf: i for i, tf in enumerate(timeframes or [])}
        for key, g in sorted(s["groups"].items(), key=lambda kv: (kv[0].split(':')[0], order.get(kv[0].split(':')[1], 99))):
            d, tf = key.split(":")
            med = "" if g["median_bars_to_hit"] is None else str(g["median_bars_to_hit"])
            lines.append(f"  {('Bullish ' if d == 'bull' else 'Bearish ') + tf:<14}{g['signals']:>8}{g['hits']:>8}"
                         f"{g['hit_rate']:>6.0f}%{g['avg_best_pct']:>9.0f}%{med:>13}")
    if store["open"]:
        lines += ["", f"Open ({len(store['open'])}):"] + [f"  {describe(m)}" for m in store["open"]]
    if store["closed"]:
        lines += ["", "Latest finished:"] + [f"  {describe(m)}" for m in reversed(store["closed"][-recent:])]
    lines += ["", f"Every finished move is in {LOG_FILE}."]
    return "\n".join(lines)
