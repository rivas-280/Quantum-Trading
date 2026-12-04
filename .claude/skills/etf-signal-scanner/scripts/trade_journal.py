"""Trade journal: position history and P&L per asset, for the web dashboard's chart.

The scanner only ever sees your *current* positions (state/positions.json: Webull
holdings and the ones you typed in). This module remembers what they were last
time and turns every change into a fill in state/trade_journal.json:

  * a fund that wasn't held before         -> a buy at its average cost
  * more shares than before                -> a buy of the extra shares, at the price
                                              the new average cost implies
  * fewer shares, or the fund is gone      -> a sell at the latest price the scanner
                                              (or Webull) had for it, marked "estimated"
                                              unless you gave the price when closing it
                                              in the dashboard

From those fills summarize() works out, per fund, realized P&L (average-cost
method, the way Webull reports it), unrealized P&L from the latest prices, and the
round trips (first buy to last sell) with their result, which the chart draws as
entry / exit markers and held spans.

Nothing here talks to Webull or places an order; it only reads positions the
caller passes in. Works on totals per ticker, so a manual SOXL entry that the
Webull sync replaces with the real SOXL holding isn't counted as a sale.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import time
import uuid
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
SKILL_DIR = Path(__file__).resolve().parent.parent
JOURNAL_FILE = SKILL_DIR / "state" / "trade_journal.json"
FILLS_KEPT = 5000
EPS = 1e-9


# ---------------------------------------------------------------- files
def load(path: Path | None = None) -> dict:
    path = path or JOURNAL_FILE
    for _ in range(3):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            break
        except FileNotFoundError:
            data = {}
            break
        except (OSError, json.JSONDecodeError):
            time.sleep(0.05)                     # being replaced this instant
    else:
        data = {}
    if not isinstance(data, dict):
        data = {}
    return {"snapshot": data.get("snapshot") if isinstance(data.get("snapshot"), dict) else None,
            "last_price": dict(data.get("last_price") or {}),
            "fills": [f for f in (data.get("fills") or []) if isinstance(f, dict)]}


def save(journal: dict, path: Path | None = None) -> None:
    path = path or JOURNAL_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    journal = {**journal, "fills": journal["fills"][-FILLS_KEPT:]}
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(journal, indent=1, default=str), encoding="utf-8")
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:                  # Windows: a reader has it open this instant
            time.sleep(0.05)
    tmp.unlink(missing_ok=True)
    raise OSError(f"Couldn't write {path}")


# ---------------------------------------------------------------- helpers
def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _time(s) -> dt.datetime | None:
    try:
        t = dt.datetime.fromisoformat(str(s)) if s else None
    except ValueError:
        return None
    if t is not None and t.tzinfo is None:
        t = t.replace(tzinfo=ET)
    return t


def _stamp(t: dt.datetime) -> str:
    return t.astimezone(ET).isoformat(timespec="seconds")


def totals(positions: list[dict]) -> dict[str, dict]:
    """{TICKER: {shares, cost, ids, opened}} from positions.json rows. shares is None when no
    row of that fund has a share count (a manual entry without shares): P&L is then % only."""
    out: dict[str, dict] = {}
    for p in positions or []:
        if not isinstance(p, dict):
            continue
        t = str(p.get("ticker") or "").strip().upper()
        entry = _num(p.get("entry"))
        if not t or not entry or entry <= 0:
            continue
        sh = _num(p.get("shares"))
        sh = sh if sh and sh > 0 else None
        a = out.setdefault(t, {"shares": None, "cost": 0.0, "unsized_entry": None, "ids": [], "opened": None})
        if sh:
            a["shares"] = (a["shares"] or 0.0) + sh
            a["cost"] += sh * entry
        else:
            a["unsized_entry"] = entry
        a["ids"].append(str(p.get("id") or ""))
        o = _time(p.get("opened"))
        if o and (a["opened"] is None or o < _time(a["opened"])):
            a["opened"] = _stamp(o)
    for a in out.values():
        a["avg"] = a["cost"] / a["shares"] if a["shares"] else a["unsized_entry"]
        a["cost"] = round(a["cost"], 6)
        a.pop("unsized_entry")
    return out


def _fill(at: str, ticker: str, side: str, shares, price: float, estimated: bool, note: str,
          ids: list[str] | None = None) -> dict:
    return {"id": uuid.uuid4().hex[:10], "at": at, "ticker": ticker, "side": side,
            "shares": round(shares, 6) if shares else None, "price": round(price, 4),
            "estimated": bool(estimated), "note": note, "pos_ids": ids or []}


# ---------------------------------------------------------------- recording (pure: journal in, journal out)
def diff(journal: dict, positions: list[dict], prices: dict, now: dt.datetime,
         exit_prices: dict | None = None) -> list[dict]:
    """New fills for the change from the journal's snapshot to `positions`.

    prices: {TICKER: latest price} for valuing sells (falls back to the journal's last price,
    then the average cost). exit_prices: {TICKER: price you sold at} (not estimated)."""
    stamp = _stamp(now)
    new = totals(positions)
    exit_prices = {k.upper(): v for k, v in (exit_prices or {}).items() if _num(v)}
    first = journal.get("snapshot") is None
    old = {} if first else journal["snapshot"]
    fills: list[dict] = []

    def sell_price(t: str, avg: float | None) -> tuple[float, bool]:
        if t in exit_prices:
            return float(exit_prices[t]), False
        for v in (prices.get(t), (journal.get("last_price") or {}).get(t, [None])[0]):
            if _num(v) and v > 0:
                return float(v), True
        return float(avg or 0), True

    for t in sorted(set(old) | set(new)):
        o, n = old.get(t), new.get(t)
        if n and not o:
            at = n["opened"] if first and n["opened"] else stamp
            note = "already held when the journal started" if first else "opened"
            fills.append(_fill(at, t, "buy", n["shares"], n["avg"], False, note, n["ids"]))
        elif o and not n:
            px, est = sell_price(t, o.get("avg"))
            fills.append(_fill(stamp, t, "sell", o.get("shares"), px, est, "closed", o.get("ids")))
        elif o and n:
            osh, nsh = o.get("shares"), n["shares"]
            if osh is None and nsh is None:
                if abs((o.get("avg") or 0) - (n["avg"] or 0)) > EPS:     # one unsized entry swapped for another
                    px, est = sell_price(t, o.get("avg"))
                    fills.append(_fill(stamp, t, "sell", None, px, est, "closed", o.get("ids")))
                    fills.append(_fill(stamp, t, "buy", None, n["avg"], False, "opened", n["ids"]))
                continue
            osh, nsh = osh or 0.0, nsh or 0.0
            d = nsh - osh
            if abs(d) < 1e-6:
                continue
            added = [i for i in n["ids"] if i not in (o.get("ids") or [])]
            if d > 0:
                px = (n["cost"] - (o.get("cost") or 0.0)) / d
                if not (n["avg"] * 0.5 <= px <= n["avg"] * 2):           # cost basis moved oddly: use the average
                    px = n["avg"]
                fills.append(_fill(stamp, t, "buy", d, px, False, "added", added))
            else:
                px, est = sell_price(t, o.get("avg"))
                fills.append(_fill(stamp, t, "sell", -d, px, est, "reduced",
                                   [i for i in (o.get("ids") or []) if i not in n["ids"]]))
    return fills


def apply(journal: dict, positions: list[dict], prices: dict, now: dt.datetime,
          exit_prices: dict | None = None) -> tuple[dict, list[dict]]:
    """(updated journal, the new fills): records the change and remembers `positions` and prices."""
    fills = diff(journal, positions, prices, now, exit_prices)
    last = dict(journal.get("last_price") or {})
    stamp = _stamp(now)
    for t, v in {**(prices or {}), **(exit_prices or {})}.items():
        if _num(v) and v > 0:
            last[t.upper()] = [float(v), stamp]
    return {"snapshot": totals(positions), "last_price": last, "fills": journal["fills"] + fills}, fills


def record(positions: list[dict], prices: dict | None = None, now: dt.datetime | None = None,
           exit_prices: dict | None = None, path: Path | None = None) -> list[dict]:
    """Read the journal, record changes since last time, save. Returns the new fills."""
    now = now or dt.datetime.now(tz=ET)
    j = load(path)
    j, fills = apply(j, positions, {k.upper(): v for k, v in (prices or {}).items()}, now, exit_prices)
    save(j, path)
    return fills


def forget(position_id: str, positions: list[dict], path: Path | None = None) -> int:
    """A position removed as a mistake: drop the buy it caused and re-snapshot without a sale.
    Returns how many fills were dropped."""
    j = load(path)
    keep = [f for f in j["fills"] if not (f.get("side") == "buy" and f.get("pos_ids") == [position_id])]
    dropped = len(j["fills"]) - len(keep)
    save({**j, "fills": keep, "snapshot": totals(positions)}, path)
    return dropped


# ---------------------------------------------------------------- P&L (pure)
def _held(a: str | None, b: str | None) -> float | None:
    ta, tb = _time(a), _time(b)
    return round((tb - ta).total_seconds() / 3600, 2) if ta and tb else None


def round_trips(fills: list[dict]) -> tuple[list[dict], dict[str, dict], dict[str, float]]:
    """(closed round trips oldest first, open round trip per ticker, realized $ per ticker).

    Average-cost accounting per ticker: a sell realizes (price - average cost) x shares. A round
    trip runs from the first buy while flat to the sell that makes it flat again. Fills without a
    share count are counted as one unit, and their trips show % only ($ is None)."""
    book: dict[str, dict] = {}
    trips: list[dict] = []
    realized: dict[str, float] = {}
    for f in sorted(fills, key=lambda f: (_time(f.get("at")) or dt.datetime.min.replace(tzinfo=ET))):
        t, px = f.get("ticker"), _num(f.get("price"))
        if not t or not px:
            continue
        sized = _num(f.get("shares")) is not None
        b = book.setdefault(t, {"qty": 0.0, "cost": 0.0, "trip": None})
        if f.get("side") == "buy":
            q = _num(f.get("shares")) or 1.0
            if b["qty"] <= EPS:
                b["qty"], b["cost"] = 0.0, 0.0
                b["trip"] = {"ticker": t, "opened": f.get("at"), "buy_qty": 0.0, "buy_value": 0.0, "sold_qty": 0.0,
                             "sold_value": 0.0, "pnl": 0.0, "sized": True, "estimated": False, "fills": []}
            tr = b["trip"]
            tr["sized"] &= sized
            tr["buy_qty"] += q
            tr["buy_value"] += q * px
            tr["fills"].append(f.get("id"))
            b["qty"] += q
            b["cost"] += q * px
        elif f.get("side") == "sell":
            if b["qty"] <= EPS:
                continue                                 # nothing held: a stray sell
            q = min(_num(f.get("shares")) or b["qty"], b["qty"])
            avg = b["cost"] / b["qty"]
            pnl = (px - avg) * q
            tr = b["trip"]
            tr["sized"] &= sized
            tr["estimated"] |= bool(f.get("estimated"))
            tr["sold_qty"] += q
            tr["sold_value"] += q * px
            tr["pnl"] += pnl
            tr["fills"].append(f.get("id"))
            b["cost"] -= avg * q
            b["qty"] -= q
            if tr["sized"]:
                realized[t] = realized.get(t, 0.0) + pnl
            if b["qty"] <= 1e-6:
                b["qty"], b["cost"] = 0.0, 0.0
                trips.append(_finish(tr, f.get("at")))
                b["trip"] = None
    open_trips = {t: _finish(b["trip"], None) for t, b in book.items() if b["trip"] and b["qty"] > EPS}
    return trips, open_trips, realized


def _finish(tr: dict, closed: str | None) -> dict:
    entry = tr["buy_value"] / tr["buy_qty"] if tr["buy_qty"] else None
    exit_px = tr["sold_value"] / tr["sold_qty"] if tr["sold_qty"] else None
    out = {"ticker": tr["ticker"], "opened": tr["opened"], "closed": closed, "entry": round(entry, 4) if entry else None,
           "exit": round(exit_px, 4) if exit_px else None,
           "shares": round(tr["buy_qty"], 6) if tr["sized"] else None,
           "pnl": round(tr["pnl"], 2) if tr["sized"] else None,
           "pct": round((exit_px / entry - 1) * 100, 2) if entry and exit_px else None,
           "estimated": tr["estimated"], "hours": _held(tr["opened"], closed), "fills": tr["fills"]}
    return out


def summarize(fills: list[dict], positions: list[dict], now: dt.datetime | None = None) -> dict:
    """Per-asset P&L for the dashboard. positions: web_dashboard.position_rows() (ticker, shares,
    entry, price, pnl, market_value, cost_value) for what's open now."""
    now = now or dt.datetime.now(tz=ET)
    trips, open_trips, realized = round_trips(fills)
    today = now.astimezone(ET).date()
    assets: dict[str, dict] = {}

    def asset(t: str) -> dict:
        return assets.setdefault(t, {"ticker": t, "shares": None, "avg_cost": None, "price": None, "market_value": None,
                                     "unrealized": None, "unrealized_pct": None, "realized": 0.0, "realized_today": 0.0,
                                     "trades": 0, "wins": 0, "losses": 0, "win_rate": None, "avg_win_pct": None,
                                     "avg_loss_pct": None, "best_pct": None, "worst_pct": None, "estimated": False,
                                     "opened": None, "last_at": None})

    for t, v in realized.items():
        asset(t)["realized"] = round(v, 2)
    for tr in trips:
        a = asset(tr["ticker"])
        a["trades"] += 1
        a["estimated"] |= tr["estimated"]
        a["last_at"] = max(filter(None, [a["last_at"], tr["closed"]]), default=None)
        if tr["pct"] is not None:
            a["wins" if tr["pct"] > 0 else "losses"] += 1
        c = _time(tr["closed"])
        if c and c.astimezone(ET).date() == today and tr["pnl"] is not None:
            a["realized_today"] = round(a["realized_today"] + tr["pnl"], 2)
    for t, a in assets.items():
        pcts = [tr["pct"] for tr in trips if tr["ticker"] == t and tr["pct"] is not None]
        wins, losses = [p for p in pcts if p > 0], [p for p in pcts if p <= 0]
        if pcts:
            a.update(win_rate=round(len(wins) / len(pcts) * 100, 1), best_pct=max(pcts), worst_pct=min(pcts),
                     avg_win_pct=round(sum(wins) / len(wins), 2) if wins else None,
                     avg_loss_pct=round(sum(losses) / len(losses), 2) if losses else None)
    held = totals(positions)
    for p in positions or []:
        t = str(p.get("ticker") or "").upper()
        if t not in held:
            continue
        a = asset(t)
        pnl, mv = _num(p.get("pnl")), _num(p.get("market_value"))
        if pnl is not None:
            a["unrealized"] = round((a["unrealized"] or 0.0) + pnl, 2)
        if mv is not None:
            a["market_value"] = round((a["market_value"] or 0.0) + mv, 2)
        if _num(p.get("price")):
            a["price"] = _num(p.get("price"))
    for t, h in held.items():
        a = asset(t)
        a["shares"], a["avg_cost"] = h["shares"], round(h["avg"], 4) if h["avg"] else None
        if a["price"] and a["avg_cost"]:
            a["unrealized_pct"] = round((a["price"] / a["avg_cost"] - 1) * 100, 2)
        a["opened"] = (open_trips.get(t) or {}).get("opened") or h["opened"]
    rows = []
    for a in assets.values():
        a["total"] = round(a["realized"] + (a["unrealized"] or 0.0), 2)
        a["open"] = a["ticker"] in held
        rows.append(a)
    rows.sort(key=lambda a: (not a["open"], -(abs(a["total"]))))
    closed = [tr for tr in trips]
    pcts = [tr["pct"] for tr in closed if tr["pct"] is not None]
    unreal = [a["unrealized"] for a in rows if a["unrealized"] is not None]
    total = {"realized": round(sum(a["realized"] for a in rows), 2),
             "realized_today": round(sum(a["realized_today"] for a in rows), 2),
             "unrealized": round(sum(unreal), 2) if unreal else None,
             "trades": len(closed), "wins": sum(1 for p in pcts if p > 0),
             "win_rate": round(sum(1 for p in pcts if p > 0) / len(pcts) * 100, 1) if pcts else None,
             "estimated": any(tr["estimated"] for tr in closed)}
    total["total"] = round(total["realized"] + (total["unrealized"] or 0.0), 2)
    return {"assets": rows, "total": total,
            "trades": list(reversed(closed))[:300],
            "open": list(open_trips.values()),
            "fills": [{k: f.get(k) for k in ("id", "at", "ticker", "side", "shares", "price", "estimated", "note")}
                      for f in fills[-1000:]],
            "started": fills[0].get("at") if fills else None}
