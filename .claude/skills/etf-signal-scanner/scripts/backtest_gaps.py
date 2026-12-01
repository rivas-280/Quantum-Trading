#!/usr/bin/env python3
"""Back-test gaps as targets (gaps.py) on config.yaml's ETFs.

G1 -- every daily gap (>= 0.5%) in the last --days: how often it's filled (price
      trades back through it) within 5 / 20 / 60 days, vs how often price reaches a
      level the same % away in the same direction from a random day.
G2 -- falling channel / falling wedge / triangle breakouts up (daily and 4h): how
      often price reaches the top of the nearest unfilled gap above within 20 / 40
      candles, vs random entries aiming the same % up; the mirror for breakdowns
      (rising channel / rising wedge / triangle down -> bottom of the gap below).
G3 -- falling days (daily close below its 20-day MA with the daily MACD histogram
      negative): how often price reaches the nearest unfilled gap below (its top =
      "meets the gap", its bottom = "closes the gap") within 20 / 40 days, split by
      the weekly RSI 14 at the last finished week -- "the weekly RSI 14 still isn't
      oversold, so I expect the gap to close".

    python backtest_gaps.py [--days 1000] [--workers 6] [--out DIR]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gaps as gp  # noqa: E402
import patterns as pt  # noqa: E402
import scan  # noqa: E402


def _reach(h, l, i, level, up: bool, k: int) -> float:
    """1 if price reaches `level` within k candles after i, 0 if not, nan if not enough data."""
    w = slice(i + 1, i + 1 + k)
    if i + k >= len(h):
        hit = (h[w] >= level).any() if up else (l[w] <= level).any()
        return 1.0 if hit else np.nan
    return float((h[w] >= level).any() if up else (l[w] <= level).any())


def run_ticker(args):
    ticker, cfg, days = args
    dc = dict(cfg["data"], source="yfinance", include_prepost=False, history_range={"60m": "729d", "1d": "2200d"})
    try:
        bars = scan.load_bars(ticker, ["4h", "1d"], dc, None)
    except Exception as exc:
        return [], [], [], [f"{ticker}: {exc}"]
    rng = np.random.default_rng(sum(map(ord, ticker)) + 7)
    d = scan.compute_indicators(bars["1d"], cfg["indicators"])
    dh, dl, dcl = (d[k].to_numpy(float) for k in ("high", "low", "close"))
    n = len(d)
    first = n - days
    gaps = gp.find(d)
    # ---- G1
    g1 = []
    for g in gaps:
        i = g["i"]
        if i < first:
            continue
        up = g["dir"] == "down"                       # a gap down fills by going up
        level = g["top"] if up else g["bottom"]
        dist = level / dcl[i] - 1
        r = int(rng.integers(first, n - 2))
        row = {"ticker": ticker, "time": d.index[i], "dir": g["dir"], "size": (g["top"] / g["bottom"] - 1) * 100,
               "dist": abs(dist) * 100}
        for k in (5, 20, 60):
            row[f"fill{k}"] = _reach(dh, dl, i, level, up, k)
            row[f"rand{k}"] = _reach(dh, dl, r, dcl[r] * (1 + dist), up, k)
        g1.append(row)
    # ---- G2 (daily and 4h breakouts; gaps as known at the previous daily close for 4h)
    g2 = []
    dday = pd.DatetimeIndex(d.index.tz_localize(None).normalize()) if d.index.tz else d.index.normalize()
    for tf in ("1d", "4h"):
        x = bars[tf] if tf == "4h" else bars["1d"]
        if x is None or len(x) < 100:
            continue
        xh, xl, xc = (x[k].to_numpy(float) for k in ("high", "low", "close"))
        start = n - days if tf == "1d" else 60
        # detect from the start of the data (the memory of earlier breakouts as it was live), keep the window
        for e in pt.detect(x, start=40, kinds=("channel", "wedge", "triangle")):
            i = e["i"]
            if i < start:
                continue
            if tf == "1d":
                di = i
            else:
                day = x.index[i].tz_localize(None).normalize() if x.index.tz else x.index[i].normalize()
                di = int(dday.searchsorted(day, side="left")) - 1
            if di < 1:
                continue
            up = e["direction"] == "bull"
            tgt = gp.nearest_target(gaps, di, xc[i], "up" if up else "down", edge="far")
            if tgt is None:
                continue
            r = int(rng.integers(start, len(xc) - 2))
            k_ = tgt["level"] / xc[i]
            row = {"ticker": ticker, "tf": tf, "kind": e["kind"], "direction": e["direction"], "time": x.index[i],
                   "dist": abs(k_ - 1) * 100}
            for k in (20, 40):
                row[f"gap{k}"] = _reach(xh, xl, i, tgt["level"], up, k)
                row[f"rand{k}"] = _reach(xh, xl, r, xc[r] * k_, up, k)
                row[f"meas{k}"] = _reach(xh, xl, i, e["target"], up, k)
            g2.append(row)
    # ---- G3
    wk = d[["open", "high", "low", "close", "volume"]].resample("W-FRI").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    wrsi = scan.compute_indicators(wk, cfg["indicators"])["rsi14"]
    wdays = pd.DatetimeIndex(wrsi.index.tz_localize(None).normalize()) if wrsi.index.tz else wrsi.index.normalize()
    falling = (d["close"] < d["bb_mid"]) & (d["macd_hist"] < 0)
    g3 = []
    for i in range(first, n - 1):
        if not falling.iloc[i]:
            continue
        tgt = gp.nearest_target(gaps, i, dcl[i], "down", edge="near")
        if tgt is None:
            continue
        g = tgt
        wpos = int(wdays.searchsorted(dday[i], side="left")) - 1      # last week that ended before today
        if wpos < 0:
            continue
        r = int(rng.integers(first, n - 2))
        row = {"ticker": ticker, "time": d.index[i], "w_rsi14": float(wrsi.iloc[wpos]),
               "d_rsi14": float(d["rsi14"].iloc[i]), "dist_top": (1 - g["top"] / dcl[i]) * 100,
               "dist_bottom": (1 - g["bottom"] / dcl[i]) * 100}
        for k in (20, 40):
            row[f"meet{k}"] = _reach(dh, dl, i, g["top"], False, k)
            row[f"close{k}"] = _reach(dh, dl, i, g["bottom"], False, k)
            row[f"rand{k}"] = _reach(dh, dl, r, dcl[r] * g["top"] / dcl[i], False, k)
        g3.append(row)
    return g1, g2, g3, []


def report(g1, g2, g3) -> str:
    out = ["G1: daily gaps -- share filled (price back through the gap) within 5 / 20 / 60 days, vs a random day "
           "reaching a level the same % away",
           f"  {'gap':<8}{'size':<10}{'gaps':>6}{'fill 5d':>9}{'rand':>6}{'fill 20d':>10}{'rand':>6}{'fill 60d':>10}{'rand':>6}"
           f"{'median dist':>13}"]
    for dr in ("up", "down"):
        for lo, hi, name in ((0.5, 1, "0.5-1%"), (1, 2, "1-2%"), (2, 99, "> 2%")):
            g = g1[(g1.dir == dr) & (g1["size"] >= lo) & (g1["size"] < hi)]
            if len(g) < 10:
                continue
            out.append(f"  {dr:<8}{name:<10}{len(g):>6}" + "".join(
                f"{g[f'fill{k}'].mean():>{9 if k == 5 else 10}.0%}{g[f'rand{k}'].mean():>6.0%}" for k in (5, 20, 60))
                + f"{g.dist.median():>12.1f}%")
    out += ["", "G2: breakouts -> the nearest unfilled gap (top of a gap above for breakouts up, bottom of one below "
            "for breakdowns); 'measured' = the pattern's own target",
            f"  {'tf':<4}{'pattern':<17}{'dir':<6}{'n':>5}{'gap 20':>8}{'rand':>6}{'gap 40':>8}{'rand':>6}{'measured 40':>13}"
            f"{'median dist':>13}"]
    for tf in ("4h", "1d"):
        for kind in ("falling_channel", "falling_wedge", "triangle", "rising_channel", "rising_wedge"):
            for dr in ("bull", "bear"):
                g = g2[(g2.tf == tf) & (g2.kind == kind) & (g2.direction == dr)]
                if len(g) < 10:
                    continue
                out.append(f"  {tf:<4}{kind:<17}{dr:<6}{len(g):>5}{g.gap20.mean():>8.0%}{g.rand20.mean():>6.0%}"
                           f"{g.gap40.mean():>8.0%}{g.rand40.mean():>6.0%}{g.meas40.mean():>13.0%}{g.dist.median():>12.1f}%")
    out += ["", "G3: falling days (below the 20-day MA, MACD histogram < 0) -> reaching the nearest unfilled gap below, "
            "by weekly RSI 14 (last finished week)",
            "  'meet' = reaches the gap's top edge; 'close' = trades through to its bottom; 'rand' = a random day "
            "reaching the same % lower",
            f"  {'weekly RSI 14':<16}{'days':>6}{'meet 20d':>10}{'close 20d':>11}{'rand':>6}{'meet 40d':>10}{'close 40d':>11}"
            f"{'rand':>6}{'median dist':>13}"]
    for lo, hi, name in ((0, 30, "< 30 oversold"), (30, 40, "30-40"), (40, 50, "40-50"), (50, 101, ">= 50")):
        g = g3[(g3.w_rsi14 >= lo) & (g3.w_rsi14 < hi)]
        if len(g) < 20:
            continue
        out.append(f"  {name:<16}{len(g):>6}{g.meet20.mean():>10.0%}{g.close20.mean():>11.0%}{g.rand20.mean():>6.0%}"
                   f"{g.meet40.mean():>10.0%}{g.close40.mean():>11.0%}{g.rand40.mean():>6.0%}{g.dist_top.median():>12.1f}%")
    out.append("  same, only gaps 5-20% below:")
    near = g3[(g3.dist_top >= 5) & (g3.dist_top <= 20)]
    for lo, hi, name in ((0, 30, "< 30 oversold"), (30, 40, "30-40"), (40, 50, "40-50"), (50, 101, ">= 50")):
        g = near[(near.w_rsi14 >= lo) & (near.w_rsi14 < hi)]
        if len(g) < 20:
            continue
        out.append(f"  {name:<16}{len(g):>6}{g.meet20.mean():>10.0%}{g.close20.mean():>11.0%}{g.rand20.mean():>6.0%}"
                   f"{g.meet40.mean():>10.0%}{g.close40.mean():>11.0%}{g.rand40.mean():>6.0%}{g.dist_top.median():>12.1f}%")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=scan.SKILL_DIR / "logs" / "backtest_gaps")
    a = ap.parse_args(argv)
    cfg = scan.load_config(scan.DEFAULT_CONFIG)
    tickers = [e["underlying"] for e in cfg["universe"]]
    g1, g2, g3, notes = [], [], [], []
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for x1, x2, x3, nt in pool.map(run_ticker, [(t, cfg, a.days) for t in tickers]):
            g1 += x1
            g2 += x2
            g3 += x3
            notes += nt
    g1, g2, g3 = pd.DataFrame(g1), pd.DataFrame(g2), pd.DataFrame(g3)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, df in (("gaps", g1), ("breakouts_to_gaps", g2), ("falling_days", g3)):
        df.to_csv(a.out / f"{name}.csv", index=False)
    text = report(g1, g2, g3) + ("\nNotes: " + "; ".join(notes) if notes else "")
    (a.out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    import edges
    edges.rebuild_quietly()                 # refresh the scanner's EDGE / NO EDGE flags
    return 0


if __name__ == "__main__":
    sys.exit(main())
