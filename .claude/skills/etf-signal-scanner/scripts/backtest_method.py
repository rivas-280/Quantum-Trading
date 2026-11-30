#!/usr/bin/env python3
"""Back-test the user's own method: daily MACD bias, intraday Bollinger-band
touch entry, 20 MA target.

Daily bias, judged each morning on daily candles up to the previous close:
  long  = daily MACD about to cross up or just crossed (the scanner's MACD rule)
  short = the mirror
  validated, three versions reported side by side:
    macd      MACD only
    cross     + RSI 7 crossed above RSI 14 and StochRSI K crossed above D in
              the last 3 days, both still above (short: below)
    full      + RSI oversold (rules.rsi) and StochRSI K & D below 30 within the
              last 3 days (short: overbought / above 70)
Entry on 1h / 2h / 4h, only in the bias direction:
  touch     a candle's low reaches the previous candle's lower band (short:
            high reaches the upper band); filled at that band, or at the open if
            it opened beyond it
  close     a candle closes below the lower band (short: above the upper);
            filled at the close
Exit, whichever comes first:
  target    a later candle reaches its 20 MA (Bollinger middle): filled there
  RSI       (reported separately) RSI 7 on that timeframe reaches 70 (short: 30)
  bias flip the daily MACD rule fires the other way: out at the next candle's open
  time      10 candles after entry: out at that close
One trade at a time per ETF and timeframe. 'none' = the same entries with no
daily bias (any day, both directions) to show what the daily filter adds.
Moves are the underlying ETF's, % in the trade's direction, no costs.

    python backtest_method.py [--workers 6] [--out DIR]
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

MAX_BARS = 10


from daily_method import daily_bias  # noqa: E402  (the rule lives with the scanner)


def as_of_previous_close(daily: pd.DataFrame, when: pd.DatetimeIndex) -> pd.DataFrame:
    """Each intraday candle gets the daily row of the last day before its date."""
    di = pd.DatetimeIndex(daily.index.tz_localize(None).normalize()) if daily.index.tz else daily.index.normalize()
    days = pd.DatetimeIndex(when.tz_localize(None).normalize()) if when.tz else when.normalize()
    pos = di.searchsorted(days, side="left") - 1
    rows = daily.to_numpy()
    res = np.where(pos[:, None] >= 0, rows[np.clip(pos, 0, len(rows) - 1)], False)
    return pd.DataFrame(res.astype(bool), index=when, columns=daily.columns)


def trades(x: pd.DataFrame, allowed: np.ndarray, flip: np.ndarray, side: int, entry: str) -> list[dict]:
    """Simulate one-at-a-time trades on one timeframe. side 1 = long, -1 = short."""
    o, h, l, c = (x[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    up, mid, lo = (x[k].to_numpy(float) for k in ("bb_upper", "bb_mid", "bb_lower"))
    r7 = x["rsi7"].to_numpy(float)
    n, out, i = len(x), [], 21
    while i < n - 1:
        if not allowed[i]:
            i += 1
            continue
        band = lo[i - 1] if side > 0 else up[i - 1]
        if entry == "touch":
            hit = (l[i] <= band) if side > 0 else (h[i] >= band)
            px = (min(o[i], band) if side > 0 else max(o[i], band)) if hit else None
        else:
            hit = (c[i] < lo[i]) if side > 0 else (c[i] > up[i])
            px = c[i] if hit else None
        if not hit or np.isnan(band) or np.isnan(mid[i]):
            i += 1
            continue
        if (side > 0 and px >= mid[i]) or (side < 0 and px <= mid[i]):
            i += 1
            continue
        res = {"time": x.index[i], "entry": px, "dist": abs(mid[i] / px - 1) * 100}
        worst, exit_px, why, held = 0.0, None, None, 0
        rsi_ret = None
        for j in range(i + 1, min(n, i + 1 + MAX_BARS)):
            held = j - i
            adverse = (l[j] / px - 1) * 100 if side > 0 else (1 - h[j] / px) * 100
            if flip[j] and not flip[j - 1]:              # new day after the daily MACD turned against
                exit_px, why = o[j], "bias flip"
                break
            worst = min(worst, adverse)
            if (side > 0 and h[j] >= mid[j]) or (side < 0 and l[j] <= mid[j]):
                exit_px = max(o[j], mid[j]) if side > 0 else min(o[j], mid[j])
                why = "20 MA"
                break
        if exit_px is None:
            j = min(n - 1, i + MAX_BARS)
            held, exit_px, why = j - i, c[j], "10 candles"
        ret = (exit_px / px - 1) * 100 * side
        # alternative: skip the 20 MA target and hold until RSI 7 reaches 70 (short: 30),
        # same bias-flip and 10-candle exits
        for k in range(i + 1, min(n, i + 1 + MAX_BARS)):
            if flip[k] and not flip[k - 1]:
                rsi_ret = (o[k] / px - 1) * 100 * side
                break
            if (side > 0 and r7[k] >= 70) or (side < 0 and r7[k] <= 30):
                rsi_ret = (c[k] / px - 1) * 100 * side
                break
        if rsi_ret is None:
            rsi_ret = (c[min(n - 1, i + MAX_BARS)] / px - 1) * 100 * side
        res.update(exit=why, held=held, ret=ret, worst=worst, rsi_exit_ret=rsi_ret)
        out.append(res)
        i = j + 1
    return out


def run_ticker(args):
    ticker, cfg = args
    data_cfg = dict(cfg["data"], source="yfinance", include_prepost=False,
                    history_range={"60m": "729d", "1d": "2000d"})
    try:
        bars = scan.load_bars(ticker, ["1h", "2h", "4h", "1d"], data_cfg, None)
    except Exception as exc:
        return [], [f"{ticker}: {exc}"]
    ind = {tf: scan.compute_indicators(df, cfg["indicators"]) for tf, df in bars.items()}
    bias = daily_bias(ind["1d"], cfg)
    rows = []
    for tf in ("1h", "2h", "4h"):
        x = ind[tf]
        b = as_of_previous_close(bias, x.index)
        for side, name in ((1, "long"), (-1, "short")):
            flip = b["short_macd" if side > 0 else "long_macd"].to_numpy()
            for version in ("none", "macd", "cross", "full"):
                allowed = np.ones(len(x), bool) if version == "none" else b[f"{name}_{version}"].to_numpy()
                for entry in ("touch", "close"):
                    for t in trades(x, allowed, flip if version != "none" else np.zeros(len(x), bool), side, entry):
                        rows.append({"ticker": ticker, "tf": tf, "side": name, "bias": version, "entry_rule": entry, **t})
    days = {name: int(bias[f"{name}_{v}"].tail(700).sum()) for name in ("long", "short") for v in ("macd",)}
    return rows, [f"{ticker}: bias days (last 700) long {days['long']} short {days['short']}"]


def summarize(ev: pd.DataFrame) -> str:
    years = (ev["time"].max() - ev["time"].min()).days / 365.25
    n_etf = ev["ticker"].nunique()
    lines = [f"Your method on {n_etf} ETFs, {ev['time'].min():%Y-%m-%d} to {ev['time'].max():%Y-%m-%d} "
             f"(~{years:.1f} years, regular hours, Yahoo). % = underlying ETF, in the trade's direction, no costs.",
             "bias: none = no daily filter (both directions any day); macd = daily MACD about to cross / just crossed; "
             "cross = + RSI 7 x RSI 14 and StochRSI K x D crossovers; full = + oversold / overbought.", ""]
    hdr = (f"  {'bias':<6}{'entry':<7}{'trades':>7}{'/ETF/yr':>8}{'20MA hit':>9}{'avg ret':>9}{'win':>6}"
           f"{'avg win':>9}{'avg loss':>9}{'worst dip':>10}{'candles':>8}{'RSI-exit ret':>13}")
    for tf in ("1h", "2h", "4h"):
        for side in ("long", "short"):
            lines.append(f"{tf} {side}")
            lines.append(hdr)
            for bias in ("none", "macd", "cross", "full"):
                for entry in ("touch", "close"):
                    g = ev[(ev.tf == tf) & (ev.side == side) & (ev.bias == bias) & (ev.entry_rule == entry)]
                    if len(g) < 5:
                        lines.append(f"  {bias:<6}{entry:<7}{len(g):>7}  (too few)")
                        continue
                    w, lo = g[g.ret > 0], g[g.ret <= 0]
                    lines.append(f"  {bias:<6}{entry:<7}{len(g):>7}{len(g) / n_etf / years:>8.1f}"
                                 f"{(g.exit == '20 MA').mean():>9.0%}{g.ret.mean():>8.2f}%{(g.ret > 0).mean():>6.0%}"
                                 f"{(w.ret.mean() if len(w) else 0):>8.2f}%{(lo.ret.mean() if len(lo) else 0):>8.2f}%"
                                 f"{g.worst.mean():>9.2f}%{g.held.mean():>8.1f}{g.rsi_exit_ret.mean():>12.2f}%")
            lines.append("")
    # halves for the main version
    lines.append("Stability (touch entries): avg ret per trade, first half | second half")
    mid = ev["time"].min() + (ev["time"].max() - ev["time"].min()) / 2
    for tf in ("1h", "2h", "4h"):
        for side in ("long", "short"):
            cells = []
            for bias in ("none", "macd", "cross", "full"):
                g = ev[(ev.tf == tf) & (ev.side == side) & (ev.bias == bias) & (ev.entry_rule == "touch")]
                a, b = g[g.time < mid], g[g.time >= mid]
                f = lambda s: f"{s.ret.mean():+.2f}% ({len(s)})" if len(s) >= 5 else f"  –   ({len(s)})"
                cells.append(f"{bias} {f(a)} | {f(b)}")
            lines.append(f"  {tf} {side:<5}  " + "   ".join(cells))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tickers")
    ap.add_argument("--out", type=Path, default=scan.SKILL_DIR / "logs" / "backtest_method")
    a = ap.parse_args(argv)
    cfg = scan.load_config(scan.DEFAULT_CONFIG)
    tickers = a.tickers.upper().split(",") if a.tickers else [e["underlying"] for e in cfg["universe"]]
    rows, notes = [], []
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r, n in pool.map(run_ticker, [(t, cfg) for t in tickers]):
            rows += r
            notes += n
    ev = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    ev.to_csv(a.out / "trades.csv", index=False)
    ev["time"] = pd.to_datetime(ev["time"], utc=True)
    text = summarize(ev)
    (a.out / "summary.txt").write_text(text + "\n\n" + "\n".join(notes), encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
