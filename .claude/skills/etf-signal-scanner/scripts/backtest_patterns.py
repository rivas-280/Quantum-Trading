#!/usr/bin/env python3
"""Back-test chart-pattern breakouts (patterns.py) and use them as confirmation
for the daily long method.

Part 1 -- every breakout on 1h / 2h / 4h (Yahoo hourly, regular hours, ~2.9
years) and daily (last --days), on config.yaml's ETFs:
  ret +3/+5/+10   % move N candles after the breakout close, in its direction
  win+5           share with a positive move 5 candles later
  target          share reaching the measured-move target within 20 candles
  failed          share closing back through the breakout level within 3 candles
  base+5          the same 5-candle move for an average candle (signed the same way)
Part 2 -- the daily long method's trades (logs/backtest_exits/trades.csv, run
backtest_exits.py first), split by whether a bullish breakout (daily or 4h) came
in the 5 trading days before the entry, or a bearish one did.
Then rebuilds the scanner's EDGE / NO EDGE table (edges.py).

    python backtest_patterns.py [--days 1000] [--workers 6] [--out DIR]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import patterns as pt  # noqa: E402
import scan  # noqa: E402

TFS = ("1h", "2h", "4h", "1d")
KINDS = ("range", "flag", "pennant", "triangle", "rising_wedge", "falling_wedge", "double_bottom", "double_top",
         "falling_channel", "rising_channel", "small_channel_up", "small_channel_down")


def known_at(t: pd.Timestamp, tf: str) -> pd.Timestamp:
    """When a candle's close is known: a daily candle (stamped at midnight) at 16:00 that day; an
    intraday candle (stamped at its start) when it ends, at the latest at the 16:00 close."""
    close = t.normalize() + pd.Timedelta(hours=16)
    if tf == "1d":
        return close
    return min(t + pd.Timedelta(hours=int(tf[:-1])), close)


def run_ticker(args):
    ticker, cfg, days = args
    dc = dict(cfg["data"], source="yfinance", include_prepost=False,
              history_range={"60m": "729d", "1d": f"{int(days * 1.5) + 200}d"})
    try:
        bars = scan.load_bars(ticker, list(TFS), dc, None)
    except Exception as exc:
        return [], [], [f"{ticker}: {exc}"]
    events, base = [], []
    for tf in TFS:
        df = bars[tf]
        if df is None or len(df) < 120:
            continue
        start = len(df) - days if tf == "1d" else 60
        h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
        n = len(df)
        for sign, d in ((1, "bull"), (-1, "bear")):
            fwd = np.full(n, np.nan)
            fwd[:n - 5] = (c[5:] / c[:n - 5] - 1) * 100 * sign
            base.append({"ticker": ticker, "tf": tf, "direction": d, "n": int(np.isfinite(fwd[start:]).sum()),
                         "ret5": float(np.nanmean(fwd[start:]))})
        # detect from the start of the data (so the memory of earlier breakouts is what it was live),
        # then keep the test window
        for e in pt.detect(df, start=40):
            if e["i"] < max(start, 60):
                continue
            i, sign = e["i"], 1 if e["direction"] == "bull" else -1
            r = {"ticker": ticker, "tf": tf, "kind": e["kind"], "direction": e["direction"], "time": e["time"],
                 "known": known_at(e["time"], tf), "vol_dry": e["vol_dry"]}
            for k in (3, 5, 10):
                r[f"ret{k}"] = (c[i + k] / c[i] - 1) * 100 * sign if i + k < n else np.nan
            w = slice(i + 1, min(n, i + 21))
            r["target"] = bool((h[w] >= e["target"]).any()) if sign > 0 else bool((l[w] <= e["target"]).any())
            r["target"] = r["target"] if i + 20 < n or r["target"] else np.nan
            f3 = c[i + 1:min(n, i + 4)]
            r["failed"] = bool(((f3 - e["level"]) * sign < 0).any()) if len(f3) == 3 else np.nan
            events.append(r)
    return events, base, []


def part1(ev: pd.DataFrame, base: pd.DataFrame) -> list[str]:
    out = ["Part 1: pattern breakouts on their own (% = underlying, in the breakout's direction, no costs)",
           f"  {'tf':<4}{'pattern':<20}{'side':<6}{'n':>6}{'/ETF/yr':>8}{'ret+3':>8}{'ret+5':>8}{'ret+10':>8}{'win+5':>7}"
           f"{'target':>8}{'failed':>8}{'base+5':>8}   {'ret+5 1st | 2nd half':>22}"]
    n_etf = max(1, ev.ticker.nunique())
    for tf in TFS:
        years = {"1h": 2.9, "2h": 2.9, "4h": 2.9, "1d": 1000 / 252}[tf]
        for kind in KINDS:
            for d in ("bull", "bear"):
                g = ev[(ev.tf == tf) & (ev.kind == kind) & (ev.direction == d)]
                if len(g) < 8:
                    if len(g):
                        out.append(f"  {tf:<4}{kind:<20}{d:<6}{len(g):>6}  (too few)")
                    continue
                b = base[(base.tf == tf) & (base.direction == d)]
                b5 = np.average(b.ret5, weights=b.n)
                mid = g.time.min() + (g.time.max() - g.time.min()) / 2
                a, z = g[g.time < mid], g[g.time >= mid]
                out.append(f"  {tf:<4}{kind:<20}{d:<6}{len(g):>6}{len(g) / n_etf / years:>8.1f}{g.ret3.mean():>7.2f}%"
                           f"{g.ret5.mean():>7.2f}%{g.ret10.mean():>7.2f}%{(g.ret5.dropna() > 0).mean():>7.0%}"
                           f"{g.target.dropna().astype(float).mean():>8.0%}{g.failed.dropna().astype(float).mean():>8.0%}"
                           f"{b5:>7.2f}%   {a.ret5.mean():>+7.2f}% | {z.ret5.mean():>+6.2f}%")
        out.append("")
    return out


LOOKBACK = pd.Timedelta(days=7)        # ~5 trading days before the entry


def tag_trades(ev: pd.DataFrame, trades_csv: Path) -> pd.DataFrame:
    """The daily long method's trades (long, macd-back / d-ob-turn exits), each tagged with whether a
    bullish (bull_pat) or bearish (bear_pat) daily / 4h breakout was known in the week before its entry."""
    tr = pd.read_csv(trades_csv, parse_dates=["entry_time", "signal_day"])
    tr["entry_time"] = pd.to_datetime(tr["entry_time"], utc=True)
    tr = tr[(tr.side == "long") & tr.exit.isin(["macd-back", "d-ob-turn"])].copy()
    ev = ev.copy()
    ev["known"] = pd.to_datetime(ev["known"], utc=True)
    # small channels are left out: this warning was tested on the other patterns, and adding a kind
    # would quietly change which trades count as "after a bullish breakout"
    ev = ev[~ev.kind.astype(str).str.startswith("small_channel")]
    pats = {k: g for k, g in ev[ev.tf.isin(["1d", "4h"])].groupby("ticker")}

    def tag(row, direction):
        g = pats.get(row.ticker)
        if g is None:
            return False
        # only breakouts whose candle had closed by the entry (a daily breakout is known at 16:00, not
        # at the midnight its candle is stamped with -- an open entry that day can't have seen it)
        m = (g.direction == direction) & (g.known <= row.entry_time) & (g.known > row.entry_time - LOOKBACK)
        return bool(m.any())
    tr["bull_pat"] = [tag(r, "bull") for r in tr.itertuples()]
    tr["bear_pat"] = [tag(r, "bear") for r in tr.itertuples()]
    return tr


def part2(ev: pd.DataFrame, trades_csv: Path) -> list[str]:
    if not trades_csv.exists():
        return [f"Part 2 skipped: {trades_csv} not found (run backtest_exits.py first)."]
    tr = tag_trades(ev, trades_csv)
    out = ["Part 2: daily long method trades, split by chart patterns (daily or 4h) in the week before entry",
           f"  {'bias':<6}{'entry':<9}{'exit':<11}{'group':<22}{'trades':>7}{'win':>6}{'avg':>8}{'avg win':>9}{'avg loss':>9}"]
    for bias in ("full", "cross"):
        for entry in ("open", "4h-conf"):
            for ex in ("macd-back", "d-ob-turn"):
                g = tr[(tr.bias == bias) & (tr.entry == entry) & (tr.exit == ex)]
                if entry == "open":
                    g = g[g.intraday_period]           # same period as the 4h patterns
                for name, m in (("all", g.index == g.index), ("bullish pattern", g.bull_pat),
                                ("no bullish pattern", ~g.bull_pat), ("bearish pattern", g.bear_pat)):
                    s = g[m]
                    if len(s) < 5:
                        out.append(f"  {bias:<6}{entry:<9}{ex:<11}{name:<22}{len(s):>7}  (too few)")
                        continue
                    w, lo = s[s.ret > 0], s[s.ret <= 0]
                    out.append(f"  {bias:<6}{entry:<9}{ex:<11}{name:<22}{len(s):>7}{(s.ret > 0).mean():>6.0%}"
                               f"{s.ret.mean():>7.2f}%{(w.ret.mean() if len(w) else 0):>8.2f}%"
                               f"{(lo.ret.mean() if len(lo) else 0):>8.2f}%")
            out.append("")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=scan.SKILL_DIR / "logs" / "backtest_patterns")
    a = ap.parse_args(argv)
    cfg = scan.load_config(scan.DEFAULT_CONFIG)
    tickers = [e["underlying"] for e in cfg["universe"]]
    events, base, notes = [], [], []
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for e, b, nt in pool.map(run_ticker, [(t, cfg, a.days) for t in tickers]):
            events += e
            base += b
            notes += nt
    ev, bs = pd.DataFrame(events), pd.DataFrame(base)
    a.out.mkdir(parents=True, exist_ok=True)
    ev.to_csv(a.out / "pattern_events.csv", index=False)
    bs.to_csv(a.out / "pattern_base.csv", index=False)          # the average candle, for edges.py
    ev["time"] = pd.to_datetime(ev["time"], utc=True)
    lines = part1(ev, bs) + part2(ev, scan.SKILL_DIR / "logs" / "backtest_exits" / "trades.csv")
    if notes:
        lines.append("Notes: " + "; ".join(notes))
    text = "\n".join(lines)
    (a.out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    import edges
    edges.rebuild_quietly()                 # refresh the scanner's EDGE / NO EDGE flags
    return 0


if __name__ == "__main__":
    sys.exit(main())
