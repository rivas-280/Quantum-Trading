#!/usr/bin/env python3
"""Back-test the intraday signal rules (scan.py) bar by bar on Yahoo history.

For every ETF in config.yaml's universe and every timeframe, each closed candle
is judged with the scanner's own rules (RSI / StochRSI / MACD / Bollinger,
SIGNAL = 4/4, WATCH = 3/4), once with rules.rsi.require = lead (RSI 7 leads)
and once with = all (both RSIs past 30/70). A *new* setup is a candle at that
level after one that wasn't. Then it measures what the underlying did next,
signed so that a move in the setup's direction is positive (up for bullish,
down for bearish):

  ret +N   close N candles later vs the signal candle's close
  win      share of setups with a positive ret +5
  best / worst   furthest move for / against within 10 candles
  MA hit   share that reached the 20 MA (Bollinger middle) within 10 candles

Baseline = the same numbers for every candle, to show whether a setup beats
picking a candle at random.

Limits: Yahoo keeps hourly bars for ~730 days, so 1h/2h/4h cover ~500 trading
days (regular hours; with extended hours the scanner uses 15m bars, only 60 days
back); daily covers --days. The live scanner also judges the unfinished candle
every 15 minutes; this uses finished candles and their close as the entry.

    python backtest_signals.py [--days 1000] [--workers 6] [--out DIR]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scan  # noqa: E402

HORIZONS = [1, 3, 5, 10]
LOOK = 10


def macd_met(hist: np.ndarray, direction: str, rules: dict) -> np.ndarray:
    """macd_cross_state for every candle (it only looks at the last few)."""
    out = np.zeros(len(hist), dtype=bool)
    s = pd.Series(hist)
    for i in range(len(hist)):
        if i < 12:
            continue
        out[i] = scan.macd_cross_state(s.iloc[i - 12:i + 1], direction, rules)["met"]
    return out


def levels(ind: pd.DataFrame, direction: str, cfg: dict, macd: np.ndarray | None = None) -> np.ndarray:
    """Per-candle level (2 = SIGNAL, 1 = WATCH, 0 = none), same rules as evaluate_direction."""
    rules = cfg["rules"]
    window = max(1, int(rules.get("window_bars", 3)))
    bull = direction == "bull"
    recent = lambda m: m.fillna(False).astype(bool).rolling(window, min_periods=1).max().astype(bool).to_numpy()
    lens = [int(x) for x in cfg["indicators"]["rsi"]["lengths"]]
    conds = []
    if rules["rsi"].get("enabled", True):
        conds.append(recent(pd.Series(scan.rsi_extreme({n: ind[f"rsi{n}"] for n in lens}, bull, rules["rsi"]))))
    s = rules["stochrsi"]
    if s.get("enabled", True):
        lvl = float(s["oversold"] if bull else s["overbought"])
        cmp = (lambda c: ind[c] < lvl) if bull else (lambda c: ind[c] > lvl)
        line = s.get("line", "both")
        mask = cmp("stoch_k") if line == "k" else cmp("stoch_d") if line == "d" else cmp("stoch_k") & cmp("stoch_d")
        conds.append(recent(mask))
    if rules["macd"].get("enabled", True):
        conds.append(macd if macd is not None else macd_met(ind["macd_hist"].to_numpy(dtype=float), direction, rules["macd"]))
    b = rules["bollinger"]
    if b.get("enabled", True):
        mode = b.get("mode", "touch")
        if bull:
            mask = (ind["close"] < ind["bb_lower"]) if mode == "close" else (
                (ind["close"] < ind["bb_lower"]) & (ind["close"].shift() >= ind["bb_lower"].shift())
                if mode == "cross" else ind["low"] < ind["bb_lower"])
        else:
            mask = (ind["close"] > ind["bb_upper"]) if mode == "close" else (
                (ind["close"] > ind["bb_upper"]) & (ind["close"].shift() <= ind["bb_upper"].shift())
                if mode == "cross" else ind["high"] > ind["bb_upper"])
        conds.append(recent(mask))
    met = np.sum(conds, axis=0)
    enabled = len(conds)
    sig_min = min(int(rules.get("signal_min_conditions", 4)), enabled)
    watch_min = int(rules.get("watch_min_conditions", 3))
    return np.where(met >= sig_min, 2, np.where(met >= watch_min, 1, 0))


def outcomes(ind: pd.DataFrame, sign: int) -> pd.DataFrame:
    c, h, l, mid = (ind[k].to_numpy(dtype=float) for k in ("close", "high", "low", "bb_mid"))
    n = len(c)
    out = {}
    for k in HORIZONS:
        fwd = np.full(n, np.nan)
        fwd[:n - k] = (c[k:] / c[:n - k] - 1) * 100 * sign
        out[f"ret{k}"] = fwd
    best, worst, hit = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n - LOOK):
        hi, lo = h[i + 1:i + 1 + LOOK], l[i + 1:i + 1 + LOOK]
        if sign > 0:
            best[i], worst[i] = (hi.max() / c[i] - 1) * 100, (lo.min() / c[i] - 1) * 100
            hit[i] = float((hi >= mid[i + 1:i + 1 + LOOK]).any()) if c[i] < mid[i] else np.nan
        else:
            best[i], worst[i] = (1 - lo.min() / c[i]) * 100, (1 - hi.max() / c[i]) * 100
            hit[i] = float((lo <= mid[i + 1:i + 1 + LOOK]).any()) if c[i] > mid[i] else np.nan
    out.update(best=best, worst=worst, ma_hit=hit)
    return pd.DataFrame(out, index=ind.index)


def run_ticker(args) -> tuple[list[dict], list[dict], list[str]]:
    ticker, cfg, days = args
    events, base, notes = [], [], []
    data_cfg = dict(cfg["data"], source="yfinance", include_prepost=False,
                    history_range={"60m": "729d", "1d": f"{int(days * 1.5) + 120}d"})
    try:
        bars = scan.load_bars(ticker, ["1h", "2h", "4h", "1d"], data_cfg, None)
    except Exception as exc:
        return [], [], [f"{ticker}: {type(exc).__name__}: {exc}"]
    modes = {}
    for mode in ("lead", "all"):
        c = copy.deepcopy(cfg)
        c["rules"]["rsi"]["require"] = mode
        modes[mode] = c
    for tf, df in bars.items():
        if df is None or len(df) < 200:
            notes.append(f"{ticker} {tf}: only {0 if df is None else len(df)} candles")
            continue
        if tf == "1d":
            df = df.tail(days + 150)
        ind = scan.compute_indicators(df, cfg["indicators"])
        warm = scan.min_bars_needed(cfg["indicators"])
        for direction, sign in (("bull", 1), ("bear", -1)):
            out = outcomes(ind, sign)
            keep = out.iloc[warm:]
            if tf == "1d":
                keep = keep.tail(days)
            base.append({"ticker": ticker, "tf": tf, "direction": direction, "candles": len(keep),
                         **{k: float(np.nanmean(keep[k])) for k in keep.columns},
                         "win": float((keep["ret5"].dropna() > 0).mean())})
            macd = macd_met(ind["macd_hist"].to_numpy(dtype=float), direction, cfg["rules"]["macd"])
            for mode, c in modes.items():
                lv = levels(ind, direction, c, macd)
                # self-check against the scanner on the last candle
                ref = scan.evaluate_direction(ind, direction, c)["level"]
                if {2: "SIGNAL", 1: "WATCH", 0: None}[int(lv[-1])] != ref:
                    notes.append(f"{ticker} {tf} {direction} {mode}: last-candle level {lv[-1]} != scanner {ref}")
                prev = np.concatenate([[0], lv[:-1]])
                for name, code in (("SIGNAL", 2), ("WATCH", 1)):
                    new = np.where((lv == code) & (prev < code))[0]
                    for i in new:
                        if i < warm or i not in range(len(ind) - len(keep), len(ind)):
                            continue
                        row = out.iloc[i]
                        events.append({"ticker": ticker, "tf": tf, "direction": direction, "mode": mode,
                                       "level": name, "time": ind.index[i], "close": float(ind["close"].iloc[i]),
                                       **{k: float(row[k]) for k in out.columns}})
    return events, base, notes


def table(ev: pd.DataFrame, base: pd.DataFrame, mode: str, level: str) -> list[str]:
    lines = [f"{level} setups, RSI rule = {mode}  (underlying, % in the setup's direction; baseline = any candle)",
             f"  {'tf':<4}{'side':<6}{'setups':>7}{'per ETF/yr':>11}{'ret+1':>7}{'ret+3':>7}{'ret+5':>7}{'ret+10':>8}"
             f"{'win+5':>7}{'best10':>8}{'worst10':>9}{'MA hit':>8}   {'base+5':>7}{'base win':>9}"]
    for tf in ("1h", "2h", "4h", "1d"):
        for d in ("bull", "bear"):
            g = ev[(ev.tf == tf) & (ev.direction == d) & (ev["mode"] == mode) & (ev.level == level)]
            b = base[(base.tf == tf) & (base.direction == d)]
            if b.empty:
                continue
            bw = np.average(b["ret5"], weights=b["candles"])
            bwin = np.average(b["win"], weights=b["candles"])
            years = b["candles"].sum() / {"1h": 6.5 * 252, "2h": 4 * 252, "4h": 2 * 252, "1d": 252}[tf] / max(1, len(b))
            if g.empty:
                lines.append(f"  {tf:<4}{d:<6}{0:>7}{'':>11}{'':>7}{'':>7}{'':>7}{'':>8}{'':>7}{'':>8}{'':>9}{'':>8}"
                             f"   {bw:>6.2f}%{bwin:>8.0%}")
                continue
            per = len(g) / len(b) / max(years, 1e-9)
            lines.append(f"  {tf:<4}{d:<6}{len(g):>7}{per:>11.1f}{g.ret1.mean():>6.2f}%{g.ret3.mean():>6.2f}%"
                         f"{g.ret5.mean():>6.2f}%{g.ret10.mean():>7.2f}%{(g.ret5.dropna() > 0).mean():>7.0%}"
                         f"{g.best.mean():>7.2f}%{g.worst.mean():>8.2f}%{g.ma_hit.mean():>8.0%}"
                         f"   {bw:>6.2f}%{bwin:>8.0%}")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tickers", help="comma list (default: every underlying in config.yaml)")
    ap.add_argument("--out", type=Path, default=scan.SKILL_DIR / "logs" / "backtest_signals")
    a = ap.parse_args(argv)
    cfg = scan.load_config(scan.DEFAULT_CONFIG)
    tickers = a.tickers.upper().split(",") if a.tickers else [e["underlying"] for e in cfg["universe"]]
    events, base, notes = [], [], []
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for ev, b, nt in pool.map(run_ticker, [(t, cfg, a.days) for t in tickers]):
            events += ev
            base += b
            notes += nt
            print(f"  {len(base) // 8}/{len(tickers)} ETFs done", file=sys.stderr, flush=True)
    ev, bs = pd.DataFrame(events), pd.DataFrame(base)
    a.out.mkdir(parents=True, exist_ok=True)
    ev.to_csv(a.out / "signal_events.csv", index=False)
    bs.to_csv(a.out / "baseline.csv", index=False)
    span = {tf: (ev[ev.tf == tf]["time"].min(), ev[ev.tf == tf]["time"].max()) for tf in ("1h", "1d")} if len(ev) else {}
    lines = [f"Intraday rules back-test: {len(tickers)} ETFs. 1h/2h/4h from Yahoo hourly bars (regular hours, ~2 years); "
             f"1d over the last {a.days} trading days."]
    for tf, (s, e) in span.items():
        lines.append(f"  {tf} setups from {pd.Timestamp(s):%Y-%m-%d} to {pd.Timestamp(e):%Y-%m-%d}")
    lines.append("")
    for mode in ("lead", "all"):
        for level in ("SIGNAL", "WATCH"):
            lines += table(ev, bs, mode, level) + [""]
    if notes:
        lines.append("Notes: " + "; ".join(notes[:20]))
    text = "\n".join(lines)
    (a.out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
