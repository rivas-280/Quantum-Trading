#!/usr/bin/env python3
"""Walk-forward backtest of the scanner's signals on historical candles.

For every ETF in config.yaml and every timeframe, candles are fed in oldest
first, one at a time. After each new candle the scanner's own rule code
(scan.evaluate_direction) judges it, seeing only that candle and the ones
before it, exactly as the live scanner would at that candle's close. A
SIGNAL (4/4) or WATCH (3/4) that is new on that candle becomes a trade: buy
the leveraged fund the alert points to (e.g. SOXL / SOXS) at the open of the
next candle, then exit by each rule being compared.

Indicators (EMA, Wilder RSI, rolling bands) only look backwards, so they are
computed once over the whole history and read up to each candle; --verify
proves this gives the same answers as recomputing everything from the
truncated history at random points.

Data: Yahoo Finance, regular-hours candles. Yahoo serves hourly candles for
the last 730 days only, so 1h/2h/4h cover ~2 years; daily covers --years.

    python backtest.py                       # all ETFs, writes CSVs + summary to ../../../../analysis/backtest/
    python backtest.py --tickers SOXX,SPY --years 3 --verify 25
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scan  # noqa: E402

ET = scan.ET
REPO = Path(__file__).resolve().parents[4]
OUT_DIR = REPO / "analysis" / "backtest"          # git-ignored
CACHE_DIR = OUT_DIR / "cache"
LOOKBACK = 80          # rows handed to the rule code; it only reads the last few, indicators are precomputed
RANK = {None: 0, "WATCH": 1, "SIGNAL": 2}
STOP = 0.10            # the position alert level, tested as a stop
DEFAULT_COST_BPS = 10  # round-trip spread + slippage per trade, in basis points (0.10%); --cost-bps
TIME_LIMIT = {"hourly": 21, "daily": 3}     # "3 days": 21 regular-hours 1h candles (7 a day) / 3 daily candles
HORIZONS = {"hourly": {"4 h": 4, "1 day": 7, "3 days": 21}, "daily": {"1 day": 1, "3 days": 3, "5 days": 5, "10 days": 10}}


# ---------------------------------------------------------------- data
def fetch(ticker: str, interval: str, period: str, refresh: bool) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{ticker}_{interval}_{period}.pkl"
    if path.exists() and not refresh and time.time() - path.stat().st_mtime < 12 * 3600:
        return pd.read_pickle(path)
    for attempt in range(3):
        try:
            bars = scan.clean_bars(scan.fetch_yfinance(ticker, interval, period, False))
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(3 * (attempt + 1))
    bars.to_pickle(path)
    time.sleep(0.3)
    return bars


def candles(ticker: str, years: float, refresh: bool) -> dict[str, pd.DataFrame]:
    hourly = fetch(ticker, "60m", "730d", refresh)
    daily = fetch(ticker, "1d", "10y" if years > 4 else "5y", refresh)
    return {"1h": hourly,
            "2h": scan.resample_session(hourly, 120),
            "4h": scan.resample_session(hourly, 240),
            "1d": daily}


# ---------------------------------------------------------------- walk forward
def walk(cfg: dict, bars: pd.DataFrame, tf: str, start: pd.Timestamp | None) -> tuple[list[dict], pd.Series]:
    """Feed candles one at a time; return (new triggers, 4h-style lean per candle)."""
    ind = scan.compute_indicators(bars, cfg["indicators"])
    ends = [scan.bar_end(t, tf) for t in ind.index]
    need = scan.min_bars_needed(cfg["indicators"])
    prev = {"bull": None, "bear": None}
    triggers, lean = [], {}
    for i in range(need, len(ind)):
        view = ind.iloc[max(0, i - LOOKBACK): i + 1]
        ev = {d: scan.evaluate_direction(view, d, cfg) for d in ("bull", "bear")}
        lean[ind.index[i]] = int(np.sign(ev["bull"]["met"] - ev["bear"]["met"]))
        for d in ("bull", "bear"):
            lvl = ev[d]["level"]
            if lvl and RANK[lvl] > RANK[prev[d]] and (start is None or ind.index[i] >= start):
                triggers.append({"tf": tf, "direction": d, "level": lvl, "met": ev[d]["met"],
                                 "candle": ind.index[i], "signal_time": ends[i], "price": float(ind.close.iloc[i]),
                                 "rsi14": float(ind.rsi14.iloc[i]), "stoch_k": float(ind.stoch_k.iloc[i])})
            prev[d] = lvl
    return triggers, pd.Series(lean, dtype="int64")


def verify_no_lookahead(cfg: dict, bars: pd.DataFrame, tf: str, samples: int, rng) -> int:
    """Recompute from only the candles up to random points and compare with the walk."""
    need = scan.min_bars_needed(cfg["indicators"])
    if len(bars) <= need + 1:
        return 0
    ind = scan.compute_indicators(bars, cfg["indicators"])
    for i in rng.choice(np.arange(need, len(bars)), size=min(samples, len(bars) - need), replace=False):
        fresh = scan.compute_indicators(bars.iloc[: i + 1], cfg["indicators"])
        for d in ("bull", "bear"):
            a = scan.evaluate_direction(ind.iloc[max(0, i - LOOKBACK): i + 1], d, cfg)
            b = scan.evaluate_direction(fresh.iloc[max(0, i - LOOKBACK):], d, cfg)
            if (a["level"], a["met"], a["conditions"]) != (b["level"], b["met"], b["conditions"]):
                raise AssertionError(f"look-ahead mismatch {tf} at {bars.index[i]}: {a} vs {b}")
    return min(samples, len(bars) - need)


# ---------------------------------------------------------------- trades
def simulate(fund: pd.DataFrame, after: pd.Timestamp, horizons: dict[str, int], time_limit: int,
             cost: float = 0.0) -> dict | None:
    """Buy at the open of the first fund candle starting at/after `after`; returns per exit rule,
    after a round-trip `cost` (fraction, e.g. 0.001), with each rule's exit time.

    Exits are at a candle's close, never an intrabar price: the stop is checked on
    closes and the trade is sold at that close, so a gap through -10% shows its
    full loss (it is not assumed to fill at exactly -10%)."""
    j = fund.index.searchsorted(after)
    if j >= len(fund):
        return None
    entry = float(fund.open.iloc[j])
    if not entry > 0:
        return None
    closes = fund.close.to_numpy()[j:]
    times = fund.index[j:]
    out = {"entry_time": fund.index[j], "entry": entry}
    for name, h in horizons.items():
        ok = len(closes) >= h
        out[f"ret {name}"] = closes[h - 1] / entry - 1 - cost if ok else np.nan
        out[f"exit_time {name}"] = times[h - 1] if ok else pd.NaT
    # the -10% alert used as a stop, plus the 3-day limit
    if len(closes) < time_limit:
        out["ret stop/3d"], out["exit"], out["exit_time stop/3d"] = np.nan, "", pd.NaT
    else:
        hit = np.flatnonzero(closes[:time_limit] <= entry * (1 - STOP))
        k = hit[0] if len(hit) else time_limit - 1
        out["ret stop/3d"], out["exit"] = closes[k] / entry - 1 - cost, "stop -10%" if len(hit) else "3 days"
        out["exit_time stop/3d"] = times[k]
    return out


def baseline(fund: pd.DataFrame, horizons: dict[str, int], since: pd.Timestamp, cost: float = 0.0) -> dict:
    """What the fund did from every candle, signal or not: the same basis as
    simulate() (buy at a candle's open, sell at the close h candles later, minus cost)."""
    f = fund[fund.index >= since]
    out = {}
    for name, h in horizons.items():
        r = (f.close.shift(-(h - 1)) / f.open - 1 - cost).dropna()
        out[f"ret {name}"] = r
    return out


def fund_for(target: dict, direction: str) -> tuple[str | None, float | None]:
    funds = target["trade_bull"] if direction == "bull" else target["trade_bear"]
    return (funds[0]["ticker"], funds[0]["leverage"]) if funds else (None, None)


# ---------------------------------------------------------------- report
def non_overlapping(trades: pd.DataFrame, col: str) -> pd.DataFrame:
    """Only trades you could actually take one at a time: per fund, skip any
    signal that arrives while the previous kept trade (for this exit rule) is open."""
    exit_col = col.replace("ret ", "exit_time ")
    if trades.empty or exit_col not in trades:
        return trades.iloc[0:0]
    keep = []
    for _, g in trades.dropna(subset=[col]).sort_values("entry_time").groupby("fund"):
        busy_until = None
        for i, row in g.iterrows():
            if busy_until is None or row["entry_time"] > busy_until:
                keep.append(i)
                busy_until = row[exit_col]
    return trades.loc[keep]


def summarise(trades: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for col in cols:
        for label, sub in (("all signals", trades), ("one at a time", non_overlapping(trades, col))):
            r = sub[col].dropna() if col in sub else pd.Series(dtype=float)
            if r.empty:
                continue
            rows.append({"exit rule": col.replace("ret ", "hold " if "stop" not in col else ""), "counted": label,
                         "trades": len(r), "win rate": (r > 0).mean(), "avg": r.mean(), "median": r.median(),
                         "worst": r.min(), "best": r.max(), "$ per $1k/trade": 1000 * r.mean()})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tickers", help="comma-separated subset of the config's ETFs (default: all)")
    p.add_argument("--years", type=float, default=3.0, help="daily-candle test length (hourly is limited to ~2 years)")
    p.add_argument("--verify", type=int, default=10, help="random look-ahead checks per ETF and timeframe (0 = skip)")
    p.add_argument("--refresh", action="store_true", help="download again instead of using today's cache")
    p.add_argument("--cost-bps", type=float, default=DEFAULT_COST_BPS,
                   help=f"round-trip trading cost per trade in basis points (default {DEFAULT_COST_BPS} = 0.10%%)")
    args = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    cfg = scan.load_config(scan.DEFAULT_CONFIG)
    cfg["data"]["include_prepost"] = False
    only = {t.strip().upper() for t in args.tickers.split(",")} if args.tickers else None
    targets = [t for t in scan.build_targets(cfg, None) if not only or t["ticker"] in only]
    daily_start = pd.Timestamp(dt.datetime.now(tz=ET) - dt.timedelta(days=round(365.25 * args.years))).normalize()
    rng = np.random.default_rng(7)
    cost = max(0.0, args.cost_bps) / 10_000
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    trades, base, errors, verified, span = [], {"hourly": {}, "daily": {}}, [], 0, {}
    fund_cache: dict[tuple[str, str], pd.DataFrame] = {}

    def fund_bars(ticker, kind):
        key = (ticker, kind)
        if key not in fund_cache:
            fund_cache[key] = fetch(ticker, "60m" if kind == "hourly" else "1d",
                                    "730d" if kind == "hourly" else ("10y" if args.years > 4 else "5y"), args.refresh)
        return fund_cache[key]

    for n, target in enumerate(targets, 1):
        u = target["ticker"]
        print(f"[{n}/{len(targets)}] {u}", file=sys.stderr, flush=True)
        try:
            tfs = candles(u, args.years, args.refresh)
        except Exception as exc:
            errors.append(f"{u}: {exc}")
            continue
        hourly_start = tfs["1h"].index[0] + pd.Timedelta(days=30)    # first month = indicator warm-up
        leans4h = None
        for tf in ("4h", "1h", "2h", "1d"):                          # 4h first: its lean filters the others
            bars = tfs[tf]
            start = daily_start if tf == "1d" else hourly_start
            trig, lean = walk(cfg, bars, tf, start)
            if tf == "4h":
                leans4h = lean
                ends4 = pd.DatetimeIndex([scan.bar_end(x, "4h") for x in lean.index])
            if args.verify:
                verified += verify_no_lookahead(cfg, bars, tf, args.verify, rng)
            span[tf] = (min(span.get(tf, (bars.index[-1],))[0], max(bars.index[0], start)), bars.index[-1])
            kind = "daily" if tf == "1d" else "hourly"
            for t in trig:
                fund, lev = fund_for(target, t["direction"])
                rec = {"etf": u, **t, "fund": fund, "leverage": lev}
                # the 4h lean on the last completed 4h candle at signal time
                k = ends4.searchsorted(t["signal_time"], side="right")
                side = int(leans4h.iloc[k - 1]) if k else 0
                rec["4h lean"] = "with" if side == (1 if t["direction"] == "bull" else -1) else ("neutral" if side == 0 else "against")
                if fund:
                    try:
                        fb = fund_bars(fund, kind)
                        sim = simulate(fb, t["signal_time"], HORIZONS[kind], TIME_LIMIT[kind], cost)
                        if sim:
                            rec.update(sim)
                            if fund not in base[kind]:
                                base[kind][fund] = baseline(fb, HORIZONS[kind], start, cost)
                    except Exception as exc:
                        errors.append(f"{fund} ({kind}): {exc}")
                trades.append(rec)

    df = pd.DataFrame(trades)
    stamp = dt.datetime.now(tz=ET).strftime("%Y%m%d-%H%M")
    df.to_csv(OUT_DIR / f"trades-{stamp}.csv", index=False)

    lines = [f"Walk-forward backtest, {dt.datetime.now(tz=ET):%Y-%m-%d %H:%M} ET",
             f"ETFs: {len(targets)}   look-ahead checks passed: {verified}   errors: {len(errors)}   "
             f"cost per trade: {args.cost_bps:g} bps round trip",
             "'stop/3d' = sell at the first close 10% below entry, otherwise after 3 trading days "
             f"({TIME_LIMIT['hourly']} hourly / {TIME_LIMIT['daily']} daily candles). "
             "'one at a time' = per fund, signals while a trade is open are skipped."]
    for tf, (a, b) in sorted(span.items()):
        lines.append(f"  {tf}: {a:%Y-%m-%d} -> {b:%Y-%m-%d}")
    out = {"generated": stamp, "verified": verified, "errors": errors, "span": {k: [str(a), str(b)] for k, (a, b) in span.items()},
           "groups": []}
    if df.empty or "entry" not in df:
        lines += ["", "No trades: no signal fired (or no fund prices) in the tested period."]
    for kind, tf_list in (("hourly", ["1h", "2h", "4h"]), ("daily", ["1d"])):
        if df.empty or "entry" not in df:
            break
        cols = [f"ret {h}" for h in HORIZONS[kind]] + ["ret stop/3d"]
        b = {}
        for c in cols:
            parts = [v[c] for v in base[kind].values() if c in v and len(v[c])]
            if c != "ret stop/3d" and parts:
                b[c] = pd.concat(parts)
        for tf in tf_list:
            for level in ("SIGNAL", "WATCH"):
                for lean_filter in (None, "with"):
                    sel = df[(df.tf == tf) & (df.level == level) & df.fund.notna() & df["entry"].notna()]
                    if lean_filter:
                        sel = sel[sel["4h lean"] == lean_filter]
                    if sel.empty:
                        continue
                    s = summarise(sel, cols)
                    title = f"{tf} {level}" + (" + 4h leaning your way" if lean_filter else "")
                    lines += ["", f"== {title}: {len(sel)} trades "
                                  f"({(sel.direction == 'bull').sum()} long / {(sel.direction == 'bear').sum()} short)"]
                    lines.append(s.to_string(index=False, formatters={
                        "win rate": "{:.0%}".format, "avg": "{:+.2%}".format, "median": "{:+.2%}".format,
                        "worst": "{:+.1%}".format, "best": "{:+.1%}".format, "$ per $1k/trade": "{:+,.1f}".format}))
                    out["groups"].append({"title": title, "tf": tf, "level": level, "lean": lean_filter,
                                          "rows": json.loads(s.to_json(orient="records"))})
        lines += ["", f"-- {kind} baseline (same funds, every candle, no signal, same cost):"]
        for c, r in b.items():
            lines.append(f"   {c.replace('ret ', 'hold '):<14} n={len(r):>7}  win {(r > 0).mean():.0%}  avg {r.mean():+.2%}  median {r.median():+.2%}")
            out.setdefault("baseline", {}).setdefault(kind, {})[c] = {"n": len(r), "win": (r > 0).mean(), "avg": r.mean(), "median": r.median()}
    if errors:
        lines += ["", "Errors:"] + [f"  {e}" for e in errors]
    text = "\n".join(lines)
    (OUT_DIR / f"summary-{stamp}.txt").write_text(text)
    (OUT_DIR / f"summary-{stamp}.json").write_text(json.dumps(out, indent=1, default=str))
    print(text)
    print(f"\nTrades: {OUT_DIR / f'trades-{stamp}.csv'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
