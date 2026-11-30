#!/usr/bin/env python3
"""Back-check the morning market outlook (market_outlook.py) on history.

For every trading day it rebuilds the outlook exactly as it would have read
that morning: monthly and weekly candles resampled from daily Yahoo data up to
the previous close (the current month / week partial, as live), VIX and VIX3M
from the previous close, HYG/IEF weekly. Then it measures what SPY and QQQ did
next: the deepest drop below that morning's price within 1 / 3 / 6 months, and
the return 3 / 6 months later.

    python backtest_outlook.py [--start 2013-11-01] [--out DIR]

Writes outlook_history.csv (one row per day) and backtest_chart.png to --out,
and prints the summary.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import market_outlook as mo  # noqa: E402
import scan  # noqa: E402

HORIZONS = {"1m": 21, "3m": 63, "6m": 126}


def daily(ticker: str) -> pd.DataFrame:
    df = scan.fetch_yfinance(ticker, "1d", "max", False)
    df.index = pd.DatetimeIndex(df.index.tz_localize(None).normalize())
    return df[~df.index.duplicated(keep="last")]


def resample(d: pd.DataFrame, rule: str) -> pd.DataFrame:
    return d.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                 "volume": "sum"}).dropna(subset=["close"])


def forward(close: pd.Series, low: pd.Series) -> pd.DataFrame:
    """Per day D (morning): deepest low within h days from D vs the previous close, and return after h."""
    ref = close.shift(1)                       # what was known that morning
    out = {}
    lows = low.to_numpy()
    for name, h in HORIZONS.items():
        mins = pd.Series([lows[i:i + h].min() if i + h <= len(lows) else np.nan for i in range(len(lows))],
                         index=close.index)
        out[f"dd_{name}"] = (mins / ref - 1) * 100
        out[f"ret_{name}"] = (close.shift(-(h - 1)) / ref - 1) * 100
    return pd.DataFrame(out)


def run(start: str, cfg: dict) -> tuple[pd.DataFrame, dict]:
    o = mo.settings(cfg)
    rsi_lens = [int(v) for v in cfg["indicators"]["rsi"]["lengths"]]
    names = o["tickers"]
    print("Downloading daily history…", file=sys.stderr)
    data = {t: daily(t) for t in names + [o["vix"], o["vix3m"]] + o["credit"][:2]}
    spy = data["SPY"]
    days = spy.index[spy.index >= pd.Timestamp(start)]
    vix, vix3m = data[o["vix"]]["close"], data[o["vix3m"]]["close"]
    credit_ratio = (data[o["credit"][0]]["close"] / data[o["credit"][1]]["close"]).dropna()
    rows = []
    for n, day in enumerate(days):
        if n % 250 == 0:
            print(f"  {day:%Y-%m-%d} ({n}/{len(days)})", file=sys.stderr)
        indexes = []
        for t in names:
            hist = data[t][data[t].index < day]
            if len(hist) < 400:
                continue
            m = scan.compute_indicators(resample(hist, "MS"), cfg["indicators"])
            w = scan.compute_indicators(resample(hist, "W-FRI"), cfg["indicators"])
            indexes.append({"ticker": t, "top": mo.monthly_setup(m, rsi_lens, o, "top"),
                            "bottom": mo.monthly_setup(m, rsi_lens, o, "bottom"),
                            "w_top": mo.weekly_confirm(w, "top", o), "w_bottom": mo.weekly_confirm(w, "bottom", o),
                            "trend": mo.trend_rule(m)})
        v = vix[vix.index < day]
        v3 = vix3m[vix3m.index < day]
        vs = mo.vix_state(float(v.iloc[-1]) if len(v) else None, float(v3.iloc[-1]) if len(v3) else None,
                          float(v.tail(20).mean()) if len(v) >= 20 else None, o["vix_high"], o["vix_jump"])
        cr = credit_ratio[credit_ratio.index < day]
        cs = mo.credit_state(cr.resample("W-FRI").last().dropna()) if len(cr) > 80 else {"ok": False}
        verdict = mo.assess(indexes, vs, cs, o["trend_min"])
        rows.append({"date": day, "risk": verdict["risk"], "bottom": verdict["bottom"] or "",
                     "score": verdict["score"], **{f"sign_{k}": v_ for k, v_ in verdict["signs"].items()},
                     "overbought": " ".join(verdict["overbought"]),
                     "trend_broke": " ".join(verdict["trend_broke"]),
                     "weekly_bear": len(verdict["weekly_bear"]),
                     "max_top": max((x["top"]["met"] for x in indexes), default=0),
                     "max_bottom": max((x["bottom"]["met"] for x in indexes), default=0),
                     "vix": vs.get("vix"), "vix_inverted": bool(vs.get("inverted")), "vix_stress": bool(vs.get("stress")),
                     "credit_tight": bool(cs.get("tightening"))})
    hist = pd.DataFrame(rows).set_index("date")
    for t in ("SPY", "QQQ"):
        f = forward(data[t]["close"], data[t]["low"]).add_prefix(f"{t}_")
        hist = hist.join(f, how="left")
    return hist, data


# ---------------------------------------------------------------- scoring
def corrections(close: pd.Series, low: pd.Series, depth: float = 10.0) -> list[dict]:
    """Peak-to-trough drops of at least `depth` % (a new peak resets)."""
    events, peak_i, peak = [], close.index[0], close.iloc[0]
    trough_i, trough = peak_i, peak
    in_dd = False
    for d, c, lo in zip(close.index, close.to_numpy(), low.to_numpy()):
        if c > peak:
            if in_dd:
                events.append({"peak": peak_i, "peak_px": peak, "trough": trough_i, "trough_px": trough,
                               "depth": (trough / peak - 1) * 100})
            peak_i, peak, trough_i, trough, in_dd = d, c, d, c, False
            continue
        if lo < trough:
            trough_i, trough = d, lo
        if (trough / peak - 1) * 100 <= -depth:
            in_dd = True
    if in_dd:
        events.append({"peak": peak_i, "peak_px": peak, "trough": trough_i, "trough_px": trough,
                       "depth": (trough / peak - 1) * 100, "ongoing": True})
    return events


def summary(hist: pd.DataFrame, data: dict, start: str) -> str:
    out = []
    p = lambda s: f"{s:.0%}" if pd.notna(s) else "–"
    out.append(f"Back-check of the morning outlook, {hist.index[0]:%Y-%m-%d} to {hist.index[-1]:%Y-%m-%d} "
               f"({len(hist)} trading days). Forward moves are SPY unless noted; 'drop' = deepest low below "
               "that morning's price.\n")
    out.append("By pullback-risk level")
    out.append(f"  {'level':<9}{'days':>6}{'share':>7}{'avg 1m drop':>12}{'avg 3m drop':>12}"
               f"{'P(3m drop>=5%)':>15}{'P(3m drop>=10%)':>16}{'avg 3m ret':>11}{'avg 6m ret':>11}")
    base = hist.dropna(subset=["SPY_dd_3m"])
    for lvl in ("LOW", "ELEVATED", "HIGH", "ALL"):
        g = base if lvl == "ALL" else base[base["risk"] == lvl]
        if g.empty:
            out.append(f"  {lvl:<9}{0:>6}")
            continue
        out.append(f"  {lvl:<9}{len(g):>6}{len(g) / len(base):>7.0%}{g['SPY_dd_1m'].mean():>11.1f}%"
                   f"{g['SPY_dd_3m'].mean():>11.1f}%{(g['SPY_dd_3m'] <= -5).mean():>15.0%}"
                   f"{(g['SPY_dd_3m'] <= -10).mean():>16.0%}{g['SPY_ret_3m'].mean():>10.1f}%"
                   f"{g['SPY_ret_6m'].mean():>10.1f}%")
    if "score" in base:
        out.append("")
        out.append("By number of warning signs on (trend, VIX stress, credit, weekly all bearish)")
        for n in range(5):
            g = base[base["score"] == n]
            if len(g):
                out.append(f"  {n} signs  {len(g):>5} days {len(g) / len(base):>4.0%}  P(3m drop>=10%) "
                           f"{(g['SPY_dd_3m'] <= -10).mean():>4.0%}  P(3m drop>=5%) {(g['SPY_dd_3m'] <= -5).mean():>4.0%}"
                           f"  avg 3m drop {g['SPY_dd_3m'].mean():5.1f}%  avg 6m ret {g['SPY_ret_6m'].mean():5.1f}%")
    out.append("")
    out.append("By bottom level (forward SPY returns)")
    for lvl in ("WATCH", "STRONG", ""):
        g = base[base["bottom"] == lvl]
        name = lvl or "none"
        if g.empty:
            out.append(f"  {name:<9}{0:>6}")
            continue
        out.append(f"  {name:<9}{len(g):>6} days  avg 3m ret {g['SPY_ret_3m'].mean():5.1f}%  "
                   f"avg 6m ret {g['SPY_ret_6m'].mean():5.1f}%  P(6m up) {(g['SPY_ret_6m'] > 0).mean():.0%}  "
                   f"avg 3m drop {g['SPY_dd_3m'].mean():5.1f}%")
    out.append("")
    for t in ("SPY", "QQQ"):
        d = data[t][data[t].index >= pd.Timestamp(start) - pd.Timedelta(days=30)]
        ev = corrections(d["close"], d["low"], 10.0)
        out.append(f"{t} drops of 10%+ and what the outlook said before the trough")
        out.append(f"  {'peak':<11}{'trough':<11}{'depth':>7}  {'first ELEVATED+':<26}{'first HIGH':<26}")
        for e in ev:
            win = hist[(hist.index >= e["peak"] - pd.Timedelta(days=90)) & (hist.index <= e["trough"])]
            def first(levels):
                w = win[win["risk"].isin(levels)]
                if w.empty:
                    return "none"
                d0 = w.index[0]
                lead = (d0 - e["peak"]).days
                px = data[t]["close"].asof(d0 - pd.Timedelta(days=1))
                return f"{d0:%Y-%m-%d} ({'+' if lead >= 0 else ''}{lead}d, {(px / e['peak_px'] - 1) * 100:+.0f}%)"
            out.append(f"  {e['peak']:%Y-%m-%d} {e['trough']:%Y-%m-%d} {e['depth']:6.1f}%  "
                       f"{first(['ELEVATED', 'HIGH']):<26}{first(['HIGH']):<26}" + ("  (ongoing)" if e.get("ongoing") else ""))
        out.append("  (days are vs the peak: negative = before it; % = where the price was vs the peak)")
        out.append("")
    # false alarms: HIGH episodes not followed by a 5%+ SPY drop within 3 months
    h = base["risk"].eq("HIGH")
    starts = base.index[h & ~h.shift(1, fill_value=False)]
    misses = [d for d in starts if base.loc[d, "SPY_dd_3m"] > -5]
    out.append(f"HIGH episodes: {len(starts)}; followed by a 5%+ SPY drop within 3 months: "
               f"{len(starts) - len(misses)}; not: {len(misses)}"
               + (f" ({', '.join(f'{d:%Y-%m-%d}' for d in misses[:12])})" if misses else ""))
    return "\n".join(out)


def chart(hist: pd.DataFrame, data: dict, path: Path) -> None:
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    spy = data["SPY"]["close"].reindex(hist.index)
    fig = Figure(figsize=(14, 6.5), dpi=110)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.plot(spy.index, spy.values, color="#222", linewidth=1)
    ax.set_yscale("log")
    colors = {"ELEVATED": "#f0b429", "HIGH": "#e5484d"}
    for lvl, col in colors.items():
        mask = hist["risk"].eq(lvl)
        ax.fill_between(hist.index, 0, 1, where=mask, transform=ax.get_xaxis_transform(), color=col, alpha=0.35,
                        linewidth=0, label=f"pullback risk {lvl}")
    for lvl, col in (("WATCH", "#5b9cf6"), ("STRONG", "#1f6feb")):
        mask = hist["bottom"].eq(lvl)
        ax.scatter(hist.index[mask], spy[mask] * 0.97, marker="^", s=14, color=col, label=f"bottom {lvl}", zorder=3)
    ax.set_title("SPY (log) with the morning outlook's readings, point in time")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2013-11-01")
    ap.add_argument("--out", type=Path, default=scan.SKILL_DIR / "logs" / "backtest")
    a = ap.parse_args(argv)
    cfg = scan.load_config(scan.DEFAULT_CONFIG)
    hist, data = run(a.start, cfg)
    a.out.mkdir(parents=True, exist_ok=True)
    hist.to_csv(a.out / "outlook_history.csv")
    chart(hist, data, a.out / "backtest_chart.png")
    text = summary(hist, data, a.start)
    (a.out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\nWrote {a.out / 'outlook_history.csv'}, {a.out / 'backtest_chart.png'}, {a.out / 'summary.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
