#!/usr/bin/env python3
"""Daily signal -> exit by RSI / StochRSI, daily and intraday (1h / 2h / 4h).

Entries (long; shorts mirror), from the daily bias in backtest_method.py
(macd / cross / full), judged on the finished daily candle:
  open      the next morning's open
  4h-conf   wait (up to 3 trading days) for a 4h candle where StochRSI K crosses
            above D while 1h RSI 7 is above RSI 14; enter at that 4h close
Exits (first one that fires; out at that candle's close):
  macd-back   daily MACD crosses back (the old rule; also the backstop for all)
  d-rsi       daily RSI 7 crosses below RSI 14
  d-stoch     daily StochRSI K crosses below D
  d-ob-turn   daily RSI 7 >= 70 or StochRSI K >= 80 since entry, then K crosses below D
  4h-ob+1h    4h K crosses below D from >= 80, with 1h RSI 7 below RSI 14
  4h-ob+2h    the same, with 2h RSI 7 below RSI 14
  4h-rsi+2h   4h RSI 7 crosses below RSI 14, with 2h RSI 7 below RSI 14
  mix         first of d-ob-turn and 4h-ob+1h
Backstops for every exit: the MACD crossing back, no MACD cross within 5 days
(failed signal), 40 days. Peak = best price from entry to the macd-back exit.

    python backtest_exits.py [--workers 6] [--out DIR]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_method as bm  # noqa: E402
import scan  # noqa: E402

DAYS, FAIL_DAYS, MAX_DAYS, CONFIRM_DAYS = 1000, 5, 40, 3
EXITS = ["macd-back", "d-rsi", "d-stoch", "d-ob-turn", "4h-ob+1h", "4h-ob+2h", "4h-rsi+2h", "mix"]
INTRADAY_EXITS = {"4h-ob+1h", "4h-ob+2h", "4h-rsi+2h", "mix"}


def _cross_down(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.zeros(len(a), bool)
    out[1:] = (a[1:] < b[1:]) & (a[:-1] >= b[:-1])
    return out


def _flip(arr_long: np.ndarray, side: int, a, b):
    """Return the cross-down of a/b for longs, cross-up for shorts."""
    return _cross_down(a, b) if side > 0 else _cross_down(b, a)


def _close_times(x: pd.DataFrame, minutes: int) -> pd.DatetimeIndex:
    """When each candle closes: start + its length, but never after the 16:00 session close."""
    end = x.index + pd.Timedelta(minutes=minutes)
    day_close = x.index.normalize() + pd.Timedelta(hours=16)
    return end.where(end <= day_close, day_close)


def run_ticker(args):
    ticker, cfg = args
    data_cfg = dict(cfg["data"], source="yfinance", include_prepost=False,
                    history_range={"60m": "729d", "1d": "2000d"})
    try:
        bars = scan.load_bars(ticker, ["1h", "2h", "4h", "1d"], data_cfg, None)
    except Exception as exc:
        return [], [f"{ticker}: {exc}"]
    ind = {tf: scan.compute_indicators(df, cfg["indicators"]) for tf, df in bars.items()}
    d = ind["1d"]
    bias = bm.daily_bias(d, cfg)
    dd = {k: d[k].to_numpy(float) for k in ("open", "high", "low", "close", "macd_hist", "rsi7", "rsi14",
                                             "stoch_k", "stoch_d")}
    dday = pd.DatetimeIndex(d.index.tz_localize(None).normalize()) if d.index.tz else d.index.normalize()
    n = len(d)
    # intraday arrays + close times
    tfmin = {"1h": 60, "2h": 120, "4h": 240}
    it = {}
    for tf, m in tfmin.items():
        x = ind[tf]
        it[tf] = {"x": x, "close_t": _close_times(x, m),
                  **{k: x[k].to_numpy(float) for k in ("close", "high", "low", "rsi7", "rsi14", "stoch_k", "stoch_d")}}
    h4 = it["4h"]
    intraday_start = h4["x"].index[60] if len(h4["x"]) > 60 else None

    def last_before(tf, t):
        """Index of the last `tf` candle that had closed by time t."""
        return int(it[tf]["close_t"].searchsorted(t, side="right")) - 1

    rows = []
    for side, name in ((1, "long"), (-1, "short")):
        # daily exit flags (per daily candle, at its close)
        d_rsi = _flip(None, side, dd["rsi7"], dd["rsi14"])
        d_stoch = _flip(None, side, dd["stoch_k"], dd["stoch_d"])
        d_ext = (dd["rsi7"] >= 70) | (dd["stoch_k"] >= 80) if side > 0 else (dd["rsi7"] <= 30) | (dd["stoch_k"] <= 20)
        # 4h exit flags
        k4, d4 = h4["stoch_k"], h4["stoch_d"]
        ob4 = _flip(None, side, k4, d4) & ((np.roll(d4, 1) >= 80) if side > 0 else (np.roll(d4, 1) <= 20))
        r4 = _flip(None, side, h4["rsi7"], h4["rsi14"])
        conf_up4 = _flip(None, -side, k4, d4)         # K crosses above D for longs
        for v in ("macd", "cross", "full"):
            sig = bias[f"{name}_{v}"].to_numpy()
            prev = np.concatenate([[False], sig[:-1]])
            for i in np.where(sig & ~prev)[0]:
                if i < n - DAYS or i + 2 >= n:
                    continue
                for entry in ("open", "4h-conf"):
                    s_day = i + 1
                    if entry == "open":
                        e_px = dd["open"][s_day]
                        e_time = d.index[s_day] + pd.Timedelta(hours=9, minutes=30)
                        e_bar4 = None
                    else:
                        if intraday_start is None or d.index[i] < intraday_start:
                            continue
                        t0 = d.index[i] + pd.Timedelta(hours=16)               # after the signal day's close
                        t1 = d.index[min(n - 1, i + CONFIRM_DAYS)] + pd.Timedelta(hours=16)
                        j0 = last_before("4h", t0) + 1
                        e_bar4 = None
                        for j in range(max(j0, 1), len(k4)):
                            if h4["close_t"][j] > t1:
                                break
                            if conf_up4[j]:
                                k1 = last_before("1h", h4["close_t"][j])
                                if k1 >= 0 and (it["1h"]["rsi7"][k1] - it["1h"]["rsi14"][k1]) * side > 0:
                                    e_bar4 = j
                                    break
                        if e_bar4 is None:
                            continue
                        e_px, e_time = h4["close"][e_bar4], h4["close_t"][e_bar4]
                        s_day = int(dday.searchsorted(pd.Timestamp(e_time).tz_localize(None).normalize()
                                                      if pd.Timestamp(e_time).tz else pd.Timestamp(e_time).normalize()))
                    # --- backstop (macd-back / no cross / 40 days) on daily closes
                    crossed = dd["macd_hist"][i] * side > 0
                    j, back_why = s_day, None
                    while j < n - 1 and j - s_day < MAX_DAYS:
                        if not crossed:
                            if dd["macd_hist"][j] * side > 0:
                                crossed = True
                            elif j - s_day + 1 >= FAIL_DAYS:
                                back_why = "no cross"
                                break
                        elif dd["macd_hist"][j] * side < 0:
                            back_why = "macd-back"
                            break
                        j += 1
                    back_day = j
                    back_t = d.index[back_day] + pd.Timedelta(hours=16)
                    back_px = dd["close"][back_day]
                    seg_h, seg_l = dd["high"][s_day:back_day + 1], dd["low"][s_day:back_day + 1]
                    peak = ((seg_h.max() / e_px - 1) if side > 0 else (1 - seg_l.min() / e_px)) * 100
                    # --- each exit rule: first time it fires after entry and before the backstop
                    found = {"macd-back": (back_t, back_px)}
                    ext_seen = False
                    for jd in range(s_day, back_day + 1):
                        t_close = d.index[jd] + pd.Timedelta(hours=16)
                        if t_close <= e_time:
                            continue
                        if "d-rsi" not in found and d_rsi[jd]:
                            found["d-rsi"] = (t_close, dd["close"][jd])
                        if "d-stoch" not in found and d_stoch[jd]:
                            found["d-stoch"] = (t_close, dd["close"][jd])
                        if ext_seen and "d-ob-turn" not in found and d_stoch[jd]:
                            found["d-ob-turn"] = (t_close, dd["close"][jd])
                        ext_seen = ext_seen or bool(d_ext[jd])
                    have_intraday = intraday_start is not None and e_time >= intraday_start
                    if have_intraday:
                        j4 = last_before("4h", e_time) + 1
                        while j4 < len(k4) and h4["close_t"][j4] <= back_t:
                            t4 = h4["close_t"][j4]
                            k1, k2 = last_before("1h", t4), last_before("2h", t4)
                            fade1 = k1 >= 0 and (it["1h"]["rsi7"][k1] - it["1h"]["rsi14"][k1]) * side < 0
                            fade2 = k2 >= 0 and (it["2h"]["rsi7"][k2] - it["2h"]["rsi14"][k2]) * side < 0
                            if "4h-ob+1h" not in found and ob4[j4] and fade1:
                                found["4h-ob+1h"] = (t4, h4["close"][j4])
                            if "4h-ob+2h" not in found and ob4[j4] and fade2:
                                found["4h-ob+2h"] = (t4, h4["close"][j4])
                            if "4h-rsi+2h" not in found and r4[j4] and fade2:
                                found["4h-rsi+2h"] = (t4, h4["close"][j4])
                            j4 += 1
                    cands = [found[k] for k in ("d-ob-turn", "4h-ob+1h") if k in found]
                    if cands:
                        found["mix"] = min(cands, key=lambda tp: tp[0])
                    for ex in EXITS:
                        if ex in INTRADAY_EXITS and not have_intraday:
                            continue
                        t_x, px = found.get(ex, (back_t, back_px))
                        why = ex if ex in found else (back_why or "40 days")
                        rows.append({"ticker": ticker, "side": name, "bias": v, "entry": entry, "exit": ex,
                                     "signal_day": d.index[i], "entry_time": e_time, "exit_time": t_x,
                                     "why": why, "ret": (px / e_px - 1) * 100 * side,
                                     "days": (pd.Timestamp(t_x) - pd.Timestamp(e_time)).total_seconds() / 86400,
                                     "peak": peak, "intraday_period": bool(have_intraday)})
    return rows, []


def report(ev: pd.DataFrame) -> str:
    out = []

    def block(g: pd.DataFrame, title: str):
        out.append(title)
        out.append(f"  {'exit':<11}{'trades':>7}{'win':>6}{'avg':>8}{'median':>8}{'avg win':>9}{'avg loss':>9}"
                   f"{'days':>6}{'kept of peak':>13}   {'avg 1st half | 2nd half':>24}")
        mid = g.signal_day.min() + (g.signal_day.max() - g.signal_day.min()) / 2
        for ex in EXITS:
            s = g[g.exit == ex]
            if len(s) < 5:
                continue
            w, lo = s[s.ret > 0], s[s.ret <= 0]
            a, b = s[s.signal_day < mid], s[s.signal_day >= mid]
            out.append(f"  {ex:<11}{len(s):>7}{(s.ret > 0).mean():>6.0%}{s.ret.mean():>7.2f}%{s.ret.median():>7.2f}%"
                       f"{(w.ret.mean() if len(w) else 0):>8.2f}%{(lo.ret.mean() if len(lo) else 0):>8.2f}%"
                       f"{s.days.mean():>6.1f}{s.ret.mean() / s.peak.mean():>12.0%}   "
                       f"{a.ret.mean():>+7.2f}% ({len(a)}) | {b.ret.mean():>+6.2f}% ({len(b)})")
        out.append(f"  (avg peak of these moves: {g[g.exit == 'macd-back'].peak.mean():+.2f}%)")
        out.append("")

    for side in ("long", "short"):
        for v in ("full", "cross"):
            g = ev[(ev.side == side) & (ev.bias == v)]
            if g.empty:
                continue
            block(g[(g.entry == "open")], f"{side} / {v} bias, entry next open, all {DAYS} days (daily exits only before Dec 2023)")
            gi = g[g.intraday_period]
            block(gi[gi.entry == "open"], f"{side} / {v} bias, entry next open, intraday period only")
            block(gi[gi.entry == "4h-conf"], f"{side} / {v} bias, entry when the 4h confirms (1h agrees), intraday period")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tickers")
    ap.add_argument("--out", type=Path, default=scan.SKILL_DIR / "logs" / "backtest_exits")
    a = ap.parse_args(argv)
    cfg = scan.load_config(scan.DEFAULT_CONFIG)
    tickers = a.tickers.upper().split(",") if a.tickers else [e["underlying"] for e in cfg["universe"]]
    rows, notes = [], []
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r, nt in pool.map(run_ticker, [(t, cfg) for t in tickers]):
            rows += r
            notes += nt
    ev = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    ev.to_csv(a.out / "trades.csv", index=False)
    for c in ("signal_day", "entry_time", "exit_time"):
        ev[c] = pd.to_datetime(ev[c], utc=True)
    text = (f"Daily signal -> RSI / StochRSI exits, {len(tickers)} ETFs. % = underlying, in the trade's direction, "
            "no costs. 'kept of peak' = avg result / avg best move before the MACD turned back.\n\n" + report(ev))
    if notes:
        text += "\nNotes: " + "; ".join(notes)
    (a.out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
