#!/usr/bin/env python3
"""Test filters on the intraday setups (see backtest_signals.py).

Every new WATCH / SIGNAL setup (RSI rule = lead, the scanner's setting) is
tagged with filters known before it fired -- daily values are from the
previous day's close, 4h from the last finished 4h candle:

  d20      daily close vs its 20-day MA      (bull: above, bear: below)
  d200     daily close vs its 200-day MA     (bull: above, bear: below)
  dsetup   a daily setup in the same direction in the last 3 days
  h4       (1h/2h only) a 4h setup in the same direction on the last 4h candle
  spy200   SPY vs its 200-day MA             (bull: above, bear: below)

and reports each filter's results, split into the first and second half of
the period to see whether it holds up in both.

    python backtest_filters.py [--workers 6] [--out DIR]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_signals as bt  # noqa: E402
import scan  # noqa: E402

FILTERS = ["d20", "d200", "dsetup", "h4", "spy200"]


def _prev_day(series: pd.Series, when: pd.DatetimeIndex) -> np.ndarray:
    """Value of a daily series as of the close before each timestamp's date."""
    s = series.copy()
    s.index = pd.DatetimeIndex(s.index.tz_localize(None).normalize()) if s.index.tz else s.index.normalize()
    days = pd.DatetimeIndex(when.tz_localize(None).normalize()) if when.tz else when.normalize()
    pos = s.index.searchsorted(days, side="left") - 1          # last day strictly before
    vals = s.to_numpy()
    return np.where(pos >= 0, vals[np.clip(pos, 0, len(vals) - 1)], np.nan)


def run_ticker(args):
    ticker, cfg, spy_above = args
    data_cfg = dict(cfg["data"], source="yfinance", include_prepost=False,
                    history_range={"60m": "729d", "1d": "2000d"})
    try:
        bars = scan.load_bars(ticker, ["1h", "2h", "4h", "1d"], data_cfg, None)
    except Exception as exc:
        return [], [f"{ticker}: {exc}"]
    ind = {tf: scan.compute_indicators(df, cfg["indicators"]) for tf, df in bars.items()}
    warm = scan.min_bars_needed(cfg["indicators"])
    d = ind["1d"]
    sma200 = d["close"].rolling(200).mean()
    rows = []
    for direction, sign in (("bull", 1), ("bear", -1)):
        lv = {tf: bt.levels(x, direction, cfg) for tf, x in ind.items()}
        dset = pd.Series(lv["1d"] >= 1, index=d.index).astype(int).rolling(3, min_periods=1).max().astype(bool)
        h4 = pd.Series(lv["4h"] >= 1, index=ind["4h"].index)
        for tf in ("1h", "2h", "4h", "1d"):
            x, l = ind[tf], lv[tf]
            out = bt.outcomes(x, sign)
            prev = np.concatenate([[0], l[:-1]])
            new = np.where((l >= 1) & (prev < l))[0]
            new = new[new >= warm]
            if tf == "1d":
                new = new[new >= len(x) - 1000]
                # same-day daily values are known at the daily close the setup is judged on
                d20 = (x["close"] > x["bb_mid"]).to_numpy()
                d200 = (x["close"] > sma200).to_numpy()
                dsu = np.ones(len(x), dtype=bool)
            else:
                d20 = _prev_day(d["close"] > d["bb_mid"], x.index).astype(bool)
                d200 = _prev_day((d["close"] > sma200).astype(float), x.index) == 1
                dsu = _prev_day(dset.astype(float), x.index) == 1
            if tf in ("1h", "2h"):
                # last 4h candle that had finished when this candle closed
                pos = h4.index.searchsorted(x.index, side="right") - 2
                h4ok = np.where(pos >= 0, h4.to_numpy()[np.clip(pos, 0, len(h4) - 1)], False)
            else:
                h4ok = np.ones(len(x), dtype=bool)
            spy = _prev_day(spy_above.astype(float), x.index) == 1 if tf != "1d" else \
                spy_above.reindex(x.index.tz_localize(None).normalize() if x.index.tz else x.index).to_numpy() == 1
            for i in new:
                r = out.iloc[i]
                bull = direction == "bull"
                rows.append({"ticker": ticker, "tf": tf, "direction": direction,
                             "level": "SIGNAL" if l[i] == 2 else "WATCH", "time": x.index[i],
                             "ret5": r["ret5"], "ret10": r["ret10"], "best": r["best"], "worst": r["worst"],
                             "d20": bool(d20[i]) == bull, "d200": bool(d200[i]) == bull, "dsetup": bool(dsu[i]),
                             "h4": bool(h4ok[i]), "spy200": bool(spy[i]) == bull})
            if tf == "1d":
                pass
    return rows, []


def stats(g: pd.DataFrame) -> str:
    if len(g) < 5:
        return f"{len(g):>6}  (too few)"
    return (f"{len(g):>6}{g.ret5.mean():>8.2f}%{(g.ret5.dropna() > 0).mean():>6.0%}"
            f"{g.ret10.mean():>8.2f}%{(g.ret10.dropna() > 0).mean():>6.0%}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=scan.SKILL_DIR / "logs" / "backtest_filters")
    a = ap.parse_args(argv)
    cfg = scan.load_config(scan.DEFAULT_CONFIG)
    spy = scan.fetch_yfinance("SPY", "1d", "max", False)
    spy.index = pd.DatetimeIndex(spy.index.tz_localize(None).normalize())
    spy_above = (spy["close"] > spy["close"].rolling(200).mean()).astype(float)
    tickers = [e["underlying"] for e in cfg["universe"]]
    rows, notes = [], []
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r, n in pool.map(run_ticker, [(t, cfg, spy_above) for t in tickers]):
            rows += r
            notes += n
    ev = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    ev.to_csv(a.out / "filtered_events.csv", index=False)
    ev["time"] = pd.to_datetime(ev["time"], utc=True)
    lines = ["Filters on new WATCH + SIGNAL setups (RSI rule = lead). Columns: setups, avg move 5 candles later "
             "(in the setup's direction), win rate, then the same 10 candles later. 'all' = no filter.",
             "Each block: whole period | first half | second half (split at each timeframe's middle date).", ""]
    for tf in ("1h", "2h", "4h", "1d"):
        for side in ("bull", "bear"):
            g = ev[(ev.tf == tf) & (ev.direction == side)]
            if g.empty:
                continue
            mid = g["time"].min() + (g["time"].max() - g["time"].min()) / 2
            lines.append(f"{tf} {side}   {'n':>6}{'ret5':>9}{'win':>6}{'ret10':>9}{'win':>6}   |"
                         f"{'n':>6}{'ret5':>9}{'win':>6}{'ret10':>9}{'win':>6}   |"
                         f"{'n':>6}{'ret5':>9}{'win':>6}{'ret10':>9}{'win':>6}")
            tests = [("all", g.index == g.index)] + [(f, g[f]) for f in FILTERS if not (f == "h4" and tf in ("4h", "1d"))
                                                       and not (f == "dsetup" and tf == "1d")]
            tests += [("not " + f, ~g[f]) for f in ("d20", "d200", "spy200")]
            tests += [("d20+spy200", g["d20"] & g["spy200"])]
            if tf in ("1h", "2h"):
                tests += [("h4+d20", g["h4"] & g["d20"])]
            for name, m in tests:
                sub = g[m]
                lines.append(f"  {name:<11}{stats(sub)}   |{stats(sub[sub.time < mid])}   |{stats(sub[sub.time >= mid])}")
            lines.append("")
    if notes:
        lines.append("Notes: " + "; ".join(notes))
    text = "\n".join(lines)
    (a.out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
