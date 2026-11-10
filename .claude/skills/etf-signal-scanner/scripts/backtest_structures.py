#!/usr/bin/env python3
"""Back-test swing structures: higher-low / lower-high retests and head &
shoulders legs (setups.py), weekly channels / wedges (trendlines.py), and all of
them as confirmation for the daily long method.

Part A -- each setup on 1h / 2h / 4h (Yahoo hourly, regular hours, ~2.9 years)
and daily (last --days) as a bracket trade (target / stop / 30 candles), against
a random entry in the same ETF and timeframe with the same % distances
(the 'random' columns): does the pattern beat chance?
Part B -- every week of the last 4 years: the best weekly channel and wedge from
the 7 years before (no look-ahead), where the close sat in the channel, and the
ETF's move over the next 3 / 4 / 8 / 13 weeks.
Part C -- the daily long method's trades (logs/backtest_exits/trades.csv from
backtest_exits.py), split by the setups above in the week before entry and by the
weekly channel position.

    python backtest_structures.py [--days 1000] [--workers 6] [--out DIR]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scan  # noqa: E402
import setups  # noqa: E402
from backtest_patterns import known_at  # noqa: E402
import trendlines as tl  # noqa: E402

TFS = ("1h", "2h", "4h", "1d")
WEEKS_TESTED, WEEKS_FIT = 208, 364


def run_ticker(args):
    ticker, cfg, days = args
    dc = dict(cfg["data"], source="yfinance", include_prepost=False,
              history_range={"60m": "729d", "1d": "4000d"})
    try:
        bars = scan.load_bars(ticker, list(TFS), dc, None)
    except Exception as exc:
        return [], [], [f"{ticker}: {exc}"]
    rng = np.random.default_rng(sum(map(ord, ticker)))
    trades = []
    for tf in TFS:
        df = bars[tf]
        if df is None or len(df) < 200:
            continue
        ind = scan.compute_indicators(df.tail(days + 300) if tf == "1d" else df, cfg["indicators"])
        n = len(ind)
        first = n - days if tf == "1d" else 60
        c = ind["close"].to_numpy(float)
        for s in setups.find(ind):
            if s["i"] < first:
                continue
            res = setups.simulate(ind, s["i"], s["direction"], s["entry"], s["target"], s["stop"])
            r = int(rng.integers(max(60, first), max(61, n - 31)))
            k = c[r] / s["entry"]
            base = setups.simulate(ind, r, s["direction"], c[r], s["target"] * k, s["stop"] * k)
            trades.append({"ticker": ticker, "tf": tf, "kind": s["kind"], "leg": s["leg"], "direction": s["direction"],
                           "time": s["time"], "reward_pct": abs(s["target"] / s["entry"] - 1) * 100,
                           "risk_pct": abs(s["stop"] / s["entry"] - 1) * 100,
                           "exit": res["exit"], "ret": res["ret"], "bars": res["bars"],
                           "rand_exit": base["exit"], "rand_ret": base["ret"]})
    # weekly structures, week by week
    d = bars["1d"]
    wk = d.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                  "volume": "sum"}).dropna()
    weeks = []
    cw = wk["close"].to_numpy(float)
    for t in range(max(60, len(wk) - WEEKS_TESTED - 13), len(wk)):
        part = wk.iloc[max(0, t - WEEKS_FIT):t + 1]
        try:
            ch = tl.channels(part, top=1)
            wd = tl.wedges(part, top=1)
        except Exception:
            continue
        row = {"ticker": ticker, "week": wk.index[t],
               "ch_where": ch[0]["where"] if ch else np.nan,
               "ch_slope": ("up" if ch[0]["upper"][0] > 0 else "down") if ch else "",
               "wedge": wd[0]["kind"] if wd else "", "wedge_where": wd[0]["where"] if wd else np.nan}
        for k in (3, 4, 8, 13):
            row[f"fwd{k}"] = (cw[t + k] / cw[t] - 1) * 100 if t + k < len(cw) else np.nan
        weeks.append(row)
    return trades, weeks, []


def part_a(tr: pd.DataFrame) -> list[str]:
    out = ["Part A: setups as bracket trades (target / stop / 30 candles), vs random entries with the same distances.",
           "  % = underlying, in the trade's direction, no costs. 'target' = share reaching the target first.",
           f"  {'tf':<4}{'setup':<12}{'leg':<15}{'dir':<6}{'n':>5}{'target':>8}{'stop':>6}{'avg':>8}{'random tgt':>11}"
           f"{'random avg':>11}{'edge':>8}   {'avg 1st | 2nd half':>20}{'reward/risk':>12}"]
    order = [("higher_low", "retest"), ("lower_high", "retest"), ("hs_bottom", "1 head"), ("hs_bottom", "2 to shoulder"),
             ("hs_bottom", "3 breakout"), ("hs_top", "1 head"), ("hs_top", "2 to shoulder"), ("hs_top", "3 breakout")]
    for tf in TFS:
        for kind, leg in order:
            g = tr[(tr.tf == tf) & (tr.kind == kind) & (tr.leg == leg)].dropna(subset=["ret"])
            if len(g) < 10:
                continue
            mid = g.time.min() + (g.time.max() - g.time.min()) / 2
            a, b = g[g.time < mid], g[g.time >= mid]
            out.append(f"  {tf:<4}{kind:<12}{leg:<15}{g.direction.iloc[0]:<6}{len(g):>5}{(g.exit == 'target').mean():>8.0%}"
                       f"{(g.exit == 'stop').mean():>6.0%}{g.ret.mean():>7.2f}%{(g.rand_exit == 'target').mean():>11.0%}"
                       f"{g.rand_ret.mean():>10.2f}%{g.ret.mean() - g.rand_ret.mean():>7.2f}%   "
                       f"{a.ret.mean():>+6.2f}% | {b.ret.mean():>+6.2f}%{(g.reward_pct / g.risk_pct).median():>10.2f}")
        out.append("")
    return out


def part_b(wk: pd.DataFrame) -> list[str]:
    out = ["Part B: weekly channel / wedge (fitted on the 7 years before each week) -> the ETF's move next",
           f"  {'group':<38}{'weeks':>6}{'+4 wks':>8}{'+8 wks':>8}{'+13 wks':>9}{'13w up':>8}"]
    w = wk.dropna(subset=["fwd13"])

    def row(name, m):
        g = w[m]
        if len(g) >= 20:
            out.append(f"  {name:<38}{len(g):>6}{g.fwd4.mean():>7.2f}%{g.fwd8.mean():>7.2f}%{g.fwd13.mean():>8.2f}%"
                       f"{(g.fwd13 > 0).mean():>8.0%}")
    row("all weeks", w.index == w.index)
    for lo, hi, name in ((-9, 0, "below the channel"), (0, 0.25, "channel bottom quarter"), (0.25, 0.75, "channel middle"),
                         (0.75, 1.0, "channel top quarter"), (1.0, 9, "above the channel")):
        for sl in ("up", "down"):
            row(f"{name} ({sl} channel)", (w.ch_where >= lo) & (w.ch_where < hi) & (w.ch_slope == sl))
    row("in a rising wedge", (w.wedge == "rising_wedge") & (w.wedge_where >= 0) & (w.wedge_where <= 1))
    row("broke below a rising wedge", (w.wedge == "rising_wedge") & (w.wedge_where < 0))
    row("in a falling wedge", (w.wedge == "falling_wedge") & (w.wedge_where >= 0) & (w.wedge_where <= 1))
    row("broke above a falling wedge", (w.wedge == "falling_wedge") & (w.wedge_where > 1))
    return out + [""]


def part_c(tr: pd.DataFrame, wk: pd.DataFrame, trades_csv: Path) -> list[str]:
    if not trades_csv.exists():
        return [f"Part C skipped: {trades_csv} not found (run backtest_exits.py first)."]
    t = pd.read_csv(trades_csv)
    t["entry_time"] = pd.to_datetime(t["entry_time"], utc=True)
    t = t[(t.side == "long") & t.exit.isin(["macd-back", "d-ob-turn"])]
    ev = tr[tr.tf.isin(["1d", "4h"])].copy()
    # when each setup's candle had closed: a daily candle is stamped at midnight but known at 16:00
    ev["known"] = [known_at(pd.Timestamp(x).tz_convert("America/New_York"), tf) for x, tf in zip(ev["time"], ev["tf"])]
    ev["known"] = pd.to_datetime(ev["known"], utc=True)
    by = {k: g for k, g in ev.groupby("ticker")}
    look = pd.Timedelta(days=7)

    def had(row, kinds, direction):
        g = by.get(row.ticker)
        if g is None:
            return False
        m = g.kind.isin(kinds) & (g.direction == direction) & (g.known <= row.entry_time) & \
            (g.known > row.entry_time - look)
        if "hs_bottom" in kinds:
            m &= g.leg.isin(["1 head", "3 breakout"]) | ~g.kind.str.startswith("hs")
        return bool(m.any())
    t["higher_low"] = [had(r, ["higher_low"], "long") for r in t.itertuples()]
    t["inv_hs"] = [had(r, ["hs_bottom"], "long") for r in t.itertuples()]
    t["bearish"] = [had(r, ["lower_high", "hs_top"], "short") for r in t.itertuples()]
    wk = wk.copy()
    wk["week"] = pd.to_datetime(wk["week"], utc=True)
    wks = {k: g.sort_values("week") for k, g in wk.groupby("ticker")}

    def where(row):
        g = wks.get(row.ticker)
        if g is None:
            return np.nan
        g = g[g.week < row.entry_time - pd.Timedelta(days=2)]
        return float(g.ch_where.iloc[-1]) if len(g) else np.nan
    t["ch_where"] = [where(r) for r in t.itertuples()]
    out = ["Part C: daily long method trades by structure in the week before entry (daily / 4h) and weekly channel position",
           f"  {'bias':<6}{'entry':<9}{'exit':<11}{'group':<30}{'trades':>7}{'win':>6}{'avg':>8}{'avg win':>9}{'avg loss':>9}"]
    for bias in ("full", "cross"):
        for entry in ("open", "4h-conf"):
            for ex in ("macd-back", "d-ob-turn"):
                g = t[(t.bias == bias) & (t.entry == entry) & (t.exit == ex)]
                if entry == "open":
                    g = g[g.intraday_period]
                groups = [("all", g.index == g.index), ("higher low before", g.higher_low),
                          ("no higher low", ~g.higher_low), ("inverse H&S before", g.inv_hs),
                          ("bearish structure before", g.bearish),
                          ("weekly channel bottom half", g.ch_where < 0.5),
                          ("weekly channel top half", (g.ch_where >= 0.5) & (g.ch_where <= 1)),
                          ("above the weekly channel", g.ch_where > 1)]
                for name, m in groups:
                    s = g[m]
                    if len(s) < 8:
                        out.append(f"  {bias:<6}{entry:<9}{ex:<11}{name:<30}{len(s):>7}  (too few)")
                        continue
                    w, lo = s[s.ret > 0], s[s.ret <= 0]
                    out.append(f"  {bias:<6}{entry:<9}{ex:<11}{name:<30}{len(s):>7}{(s.ret > 0).mean():>6.0%}"
                               f"{s.ret.mean():>7.2f}%{(w.ret.mean() if len(w) else 0):>8.2f}%"
                               f"{(lo.ret.mean() if len(lo) else 0):>8.2f}%")
                out.append("")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tickers")
    ap.add_argument("--out", type=Path, default=scan.SKILL_DIR / "logs" / "backtest_structures")
    a = ap.parse_args(argv)
    cfg = scan.load_config(scan.DEFAULT_CONFIG)
    tickers = a.tickers.upper().split(",") if a.tickers else [e["underlying"] for e in cfg["universe"]]
    trades, weeks, notes = [], [], []
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for tr, wk, nt in pool.map(run_ticker, [(t, cfg, a.days) for t in tickers]):
            trades += tr
            weeks += wk
            notes += nt
            print(f"  {len({x['ticker'] for x in trades})}/{len(tickers)} ETFs", file=sys.stderr, flush=True)
    tr, wk = pd.DataFrame(trades), pd.DataFrame(weeks)
    a.out.mkdir(parents=True, exist_ok=True)
    tr.to_csv(a.out / "setup_trades.csv", index=False)
    wk.to_csv(a.out / "weekly_structures.csv", index=False)
    tr["time"] = pd.to_datetime(tr["time"], utc=True)
    lines = part_a(tr) + part_b(wk) + part_c(tr, wk, scan.SKILL_DIR / "logs" / "backtest_exits" / "trades.csv")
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
