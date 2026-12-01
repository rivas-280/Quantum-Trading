#!/usr/bin/env python3
"""Gallery of pattern detections for one ETF, with what happened next.

For each pattern kind / direction, the most recent N breakouts are drawn: the
pattern lines (blue), the breakout candle (orange dashed), the pattern's own
target (purple dotted), the nearest unfilled gap in the breakout's direction
(yellow band, daily gaps), and the next `--after` candles. The title says how
far price went in the breakout's direction and whether it reached each target.

    python pattern_gallery.py SOXX [--tf 1d] [--per-kind 2] [--after 20] [--out FILE]
    python pattern_gallery.py SOXX --split     # one bigger chart per file: logs/gallery/SOXX_1d/01_....png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gaps as gp  # noqa: E402
import patterns as pt  # noqa: E402
import scan  # noqa: E402
import snapshot as sn  # noqa: E402

ORDER = ["falling_channel", "rising_channel", "falling_wedge", "rising_wedge", "triangle", "flag", "pennant",
         "double_bottom", "double_top", "range"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ticker")
    ap.add_argument("--tf", default="1d")
    ap.add_argument("--per-kind", type=int, default=2)
    ap.add_argument("--after", type=int, default=20)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--split", action="store_true", help="one larger chart per file, numbered, in a folder")
    ap.add_argument("--kind", help="only this pattern kind (e.g. triangle)")
    ap.add_argument("--on", help="only breakouts on this date (YYYY-MM-DD)")
    a = ap.parse_args(argv)
    cfg = scan.load_config(scan.DEFAULT_CONFIG)
    dc = dict(cfg["data"], source="yfinance", include_prepost=False, history_range={"60m": "729d", "1d": "1500d"})
    bars = scan.load_bars(a.ticker, sorted({a.tf, "1d"}), dc, None)
    df, daily = bars[a.tf], bars["1d"]
    gaps = gp.find(daily)
    dday = pd.DatetimeIndex(daily.index.tz_localize(None).normalize())
    ev = pt.detect(df, kinds=("range", "flag", "triangle", "wedge", "double", "channel"))
    picks = []
    for kind in ORDER:
        for d in ("bull", "bear"):
            got = [e for e in ev if e["kind"] == kind and e["direction"] == d]
            picks += got[-a.per_kind:]
    if a.kind or a.on:
        picks = [e for e in ev if (not a.kind or e["kind"] == a.kind) and (not a.on or str(e["time"])[:10] == a.on)]
    picks.sort(key=lambda e: (ORDER.index(e["kind"]), e["direction"], e["i"]))
    fmt = "%b %d %Y" if a.tf == "1d" else "%b %d %H:%M"
    ctx = dict(df=df, gaps=gaps, dday=dday, tf=a.tf, after=a.after, fmt=fmt, cfg=cfg)
    if a.split:
        folder = a.out or scan.SKILL_DIR / "logs" / "gallery" / f"{a.ticker}_{a.tf}"
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.png"):
            old.unlink()
        ctx["ind"] = scan.compute_indicators(df, cfg["indicators"])
        # the next timeframe up, for the bigger picture: weekly beside daily charts, daily beside 4h
        htf = "1wk" if a.tf == "1d" else "1d"
        hdf = daily if htf == "1d" else daily[["open", "high", "low", "close", "volume"]].resample("W-FRI").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
        hind = scan.compute_indicators(hdf, cfg["indicators"])
        for n, e in enumerate(picks, 1):
            fig = Figure(figsize=(19, 10), dpi=85, facecolor=DARK)
            FigureCanvasAgg(fig)
            gs = fig.add_gridspec(4, 2, height_ratios=[3.4, 1, 1, 1.1], width_ratios=[2.3, 1], hspace=0.06,
                                  wspace=0.07, left=0.02, right=0.96, top=0.95, bottom=0.04)
            axes = [fig.add_subplot(gs[k, 0]) for k in range(4)]
            for ax_ in axes[1:]:
                ax_.sharex(axes[0])
            line, ttl = draw(axes[0], e, ctx, before=40, dark=True)
            i = e["i"]
            lo, hi = max(0, e["start"] - 40), min(len(df), i + a.after + 1)
            indicator_panes(axes, ctx["ind"], lo, hi, i, cfg)
            axes[0].set_title(f"#{n}  {a.ticker} {a.tf}  {ttl}", fontsize=11, color=FG)
            haxes = [fig.add_subplot(gs[k, 1]) for k in range(4)]
            for ax_ in haxes[1:]:
                ax_.sharex(haxes[0])
            higher_panel(haxes, hind, df.index[i], htf, cfg, a.ticker)
            p = folder / f"{n:02d}_{e['kind']}_{'up' if e['direction'] == 'bull' else 'down'}.png"
            fig.savefig(p, facecolor=DARK)
            print(f"#{n:<3}{line}")
        print(folder)
        return 0
    cols = 2
    rows = (len(picks) + cols - 1) // cols
    fig = Figure(figsize=(16, 3.6 * rows), dpi=75)
    FigureCanvasAgg(fig)
    lines_out = []
    for n, e in enumerate(picks):
        ax = fig.add_subplot(rows, cols, n + 1)
        line, ttl = draw(ax, e, ctx)
        ax.set_title(ttl, fontsize=9)
        lines_out.append(line)
    fig.suptitle(f"{a.ticker} {a.tf}: latest pattern breakouts (blue lines, orange = breakout, purple = target, "
                 f"yellow = nearest open gap)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out = a.out or scan.SKILL_DIR / "logs" / "gallery" / f"{a.ticker}_{a.tf}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print("\n".join(lines_out))
    print(out)
    return 0


# Channels give direction and the breakout point; no measured target is drawn for them
# (user: "I wouldn't have set a target for this").
NO_TARGET = {"falling_channel", "rising_channel"}
DARK, FG, GRID = "#131722", "#d1d4dc", "#2a2e39"


def higher_panel(axes, ind, t, tf: str, cfg, ticker: str, before: int = 40, after: int = 12) -> None:
    """The next timeframe up around time t: candles, Bollinger Bands, RSI, StochRSI, MACD; the candle
    holding t is marked, and the indicator values shown are at that candle (it may not be finished yet)."""
    idx = ind.index.tz_localize(None) if ind.index.tz is not None else ind.index
    tt = t.tz_localize(None) if t.tzinfo is not None else t
    i = min(int(idx.searchsorted(tt.normalize(), side="left")), len(ind) - 1)    # the candle containing t
    lo, hi = max(0, i - before), min(len(ind), i + after + 1)
    ax = axes[0]
    ax.set_facecolor(DARK)
    ax.grid(color=GRID, linewidth=0.6)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.tick_params(colors=FG, labelsize=8)
    ax.yaxis.tick_right()
    o, h, l, c = (ind[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    x = np.arange(lo, hi)
    col = ["#26a69a" if cc >= oo else "#ef5350" for oo, cc in zip(o[lo:hi], c[lo:hi])]
    ax.vlines(x, l[lo:hi], h[lo:hi], colors=col, linewidth=0.9)
    ax.bar(x, np.maximum(abs(c[lo:hi] - o[lo:hi]), 1e-6), bottom=np.minimum(o[lo:hi], c[lo:hi]), color=col, width=0.6)
    for col_, color_ in (("bb_upper", sn.BB_BAND), ("bb_lower", sn.BB_BAND), ("bb_mid", sn.BB_MID)):
        ax.plot(x, ind[col_].to_numpy(float)[lo:hi], color=color_, linewidth=0.9, alpha=0.8)
    ax.fill_between(x, ind["bb_lower"].to_numpy(float)[lo:hi], ind["bb_upper"].to_numpy(float)[lo:hi],
                    color=sn.BB_BAND, alpha=0.06)
    ax.axvline(i, color="#f0b429", linestyle="--", linewidth=1)
    name = {"1wk": "weekly", "1d": "daily"}.get(tf, tf)
    ax.set_title(f"{ticker} {name} (bigger picture; orange = breakout {dict(weekly='week', daily='day').get(name, name)})",
                 fontsize=10, color=FG)
    indicator_panes(axes, ind, lo, hi, i, cfg)
    ticks = list(range(lo, hi, max(1, (hi - lo) // 5)))
    axes[-1].set_xticks(ticks)
    axes[-1].set_xticklabels([f"{ind.index[k]:%b %d %y}" for k in ticks], fontsize=8)


def indicator_panes(axes, ind, lo, hi, i, cfg) -> None:
    """RSI, StochRSI and MACD under a price chart (candles lo..hi-1), with their values at candle i."""
    x = np.arange(lo, hi)
    d = ind.iloc[lo:hi]
    at = ind.iloc[i]
    rules = cfg.get("rules") or {}
    rsi_lens = [int(v) for v in cfg["indicators"]["rsi"]["lengths"]]
    m, s = cfg["indicators"]["macd"], cfg["indicators"]["stochrsi"]
    box = dict(facecolor=DARK, edgecolor="none", alpha=0.85, pad=2)
    for ax in axes[1:]:
        ax.set_facecolor(DARK)
        ax.grid(color=GRID, linewidth=0.6)
        ax.tick_params(colors=FG, labelsize=8)
        ax.yaxis.tick_right()
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.axvline(i, color="#f0b429", linestyle="--", linewidth=1)
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    ax = axes[1]
    for k, ln in enumerate(rsi_lens):
        ax.plot(x, d[f"rsi{ln}"].to_numpy(float), color=sn.RSI_COLORS[k % len(sn.RSI_COLORS)], linewidth=1.1)
    sn._levels(ax, rules.get("rsi", {}).get("oversold", 30), rules.get("rsi", {}).get("overbought", 70))
    ax.text(0.005, 0.95, "RSI " + "  ".join(f"{ln}: {at[f'rsi{ln}']:.1f}" for ln in rsi_lens) + "  (at breakout)",
            transform=ax.transAxes, va="top", color=FG, fontsize=8.5, family="monospace", bbox=box)
    ax = axes[2]
    ax.plot(x, d["stoch_k"].to_numpy(float), color=sn.K_COLOR, linewidth=1.1)
    ax.plot(x, d["stoch_d"].to_numpy(float), color=sn.D_COLOR, linewidth=1.1)
    sn._levels(ax, rules.get("stochrsi", {}).get("oversold", 30), rules.get("stochrsi", {}).get("overbought", 70))
    ax.text(0.005, 0.95, f"StochRSI ({s['smooth_k']}, {s['smooth_d']}, {s['rsi_length']}, {s['stoch_length']})  "
            f"K {at['stoch_k']:.1f}  D {at['stoch_d']:.1f}", transform=ax.transAxes, va="top", color=FG,
            fontsize=8.5, family="monospace", bbox=box)
    ax = axes[3]
    hist = d["macd_hist"].to_numpy(float)
    prev = np.concatenate([[np.nan], hist[:-1]])
    cols = [("#26a69a" if hv >= 0 else "#ef5350") if (np.isnan(pv) or abs(hv) >= abs(pv)) else
            ("#b2dfdb" if hv >= 0 else "#ffcdd2") for hv, pv in zip(hist, prev)]
    ax.bar(x, np.nan_to_num(hist), color=cols, width=0.65)
    ax.plot(x, d["macd"].to_numpy(float), color=sn.K_COLOR, linewidth=1.1)
    ax.plot(x, d["macd_signal"].to_numpy(float), color=sn.D_COLOR, linewidth=1.1)
    ax.axhline(0, color="#787b86", linewidth=0.6)
    ax.text(0.005, 0.95, f"MACD ({m['fast']}, {m['slow']}, {m['signal']})  MACD {at['macd']:.2f}  "
            f"signal {at['macd_signal']:.2f}  hist {at['macd_hist']:.2f}", transform=ax.transAxes, va="top",
            color=FG, fontsize=8.5, family="monospace", bbox=box)


def draw(ax, e, ctx, before: int = 8, dark: bool = False):
    """Draw one detection on `ax`; returns (summary line, title)."""
    df, tf, after_n, fmt = ctx["df"], ctx["tf"], ctx["after"], ctx["fmt"]
    h, l, c, o = (df[k].to_numpy(float) for k in ("high", "low", "close", "open"))
    i, sgn = e["i"], (1 if e["direction"] == "bull" else -1)
    day = df.index[i].tz_localize(None).normalize()
    di = i if tf == "1d" else int(ctx["dday"].searchsorted(day, side="left")) - 1
    gap = gp.nearest_target(ctx["gaps"], di, c[i], "up" if sgn > 0 else "down", edge="far")
    lo, hi = max(0, e["start"] - before), min(len(df), i + after_n + 1)
    after = slice(i + 1, min(len(df), i + 1 + after_n))
    has_after = hi > i + 1
    best = ((h[after].max() / c[i] - 1) if sgn > 0 else (1 - l[after].min() / c[i])) * 100 if has_after else np.nan
    end = (c[min(len(df) - 1, i + after_n)] / c[i] - 1) * 100 * sgn
    no_tgt = e["kind"] in NO_TARGET
    hit_t = has_after and ((h[after] >= e["target"]).any() if sgn > 0 else (l[after] <= e["target"]).any())
    hit_g = None if gap is None else has_after and ((h[after] >= gap["level"]).any() if sgn > 0
                                                    else (l[after] <= gap["level"]).any())
    if dark:
        ax.set_facecolor(DARK)
        ax.grid(color=GRID, linewidth=0.6)
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.tick_params(colors=FG)
        ax.yaxis.tick_right()
    x = np.arange(lo, hi)
    col = ["#26a69a" if cc >= oo else "#ef5350" for oo, cc in zip(o[lo:hi], c[lo:hi])]
    ax.vlines(x, l[lo:hi], h[lo:hi], colors=col, linewidth=0.9)
    ax.bar(x, np.maximum(abs(c[lo:hi] - o[lo:hi]), 1e-6), bottom=np.minimum(o[lo:hi], c[lo:hi]), color=col, width=0.6)
    # channels run across the whole chart (retests show up); other patterns' lines stop a little past the break
    x_end = hi - 1 if "channel" in e["kind"] else (min(hi - 1, i + 5) if e["kind"] in ("triangle", "rising_wedge", "falling_wedge") else -1)  # others: as detected
    if e["kind"] in ("triangle", "rising_wedge", "falling_wedge") and len(e["lines"]) == 2:
        (a0, b0, a1, b1), (c0, d0, c1, d1) = e["lines"]
        m1, m2 = (b1 - b0) / (a1 - a0), (d1 - d0) / (c1 - c0)
        if m1 != m2:
            apex = (d0 - b0 + m1 * a0 - m2 * c0) / (m1 - m2)
            x_end = min(x_end, max(apex, e["i"]))                  # converging lines stop where they meet
    for x0, y0, x1, y1 in e["lines"]:
        # drawn continuously past the breakout (retests of the broken line show up), not as a segment
        x2 = max(x1, x_end)
        y2 = y0 + (y1 - y0) * (x2 - x0) / (x1 - x0) if x1 != x0 else y1
        ax.plot([x0, x2], [y0, y2], color="#4c8dff" if dark else "#1f6feb", linewidth=1.8)
    ax.axvline(i, color="#f0b429", linestyle="--", linewidth=1, label=f"breakout {df.index[i]:{fmt}} close {c[i]:.2f}")
    if not no_tgt:
        ax.axhline(e["target"], color="#b083f0" if dark else "#8250df", linestyle=":", linewidth=1.2,
                   label=f"pattern target {e['target']:.2f}")
    if gap is not None:
        ax.axhspan(gap["bottom"], gap["top"], color="#f0b429", alpha=0.2,
                   label=f"open gap {gap['time']:%b %d} {gap['bottom']:.2f}-{gap['top']:.2f}")
    ind = ctx.get("ind")
    if dark and ind is not None:
        bx = np.arange(lo, hi)
        for col_, color_, w_ in (("bb_upper", sn.BB_BAND, 0.9), ("bb_lower", sn.BB_BAND, 0.9), ("bb_mid", sn.BB_MID, 0.9)):
            ax.plot(bx, ind[col_].to_numpy(float)[lo:hi], color=color_, linewidth=w_, alpha=0.8, zorder=1)
        ax.fill_between(bx, ind["bb_lower"].to_numpy(float)[lo:hi], ind["bb_upper"].to_numpy(float)[lo:hi],
                        color=sn.BB_BAND, alpha=0.06, zorder=0)
    if dark:
        ax.legend(loc="best", fontsize=9, facecolor=DARK, edgecolor=GRID, labelcolor=FG)
    ylo, yhi = l[lo:hi].min(), h[lo:hi].max()
    pad = (yhi - ylo) * 0.08
    span = [ylo - pad, yhi + pad] + ([] if no_tgt else [e["target"]]) + ([gap["level"]] if gap is not None else [])
    ax.set_ylim(min(span) - pad, max(span) + pad)
    ax.set_xlim(lo - 1, hi + (2 if hi < len(df) else after_n // 2))
    ttl = (f"{(e.get('shape', '') + ' ') if e.get('shape') else ''}{e['kind'].replace('_', ' ')} {'up' if sgn > 0 else 'down'} {df.index[i]:{fmt}}: best {best:+.1f}%, "
           f"{after_n} later {end:+.1f}%" + ("" if no_tgt else f" | target {'HIT' if hit_t else 'missed'}")
           + ("" if gap is None else f" | gap {'HIT' if hit_g else 'missed'}"))
    ticks = list(range(lo, hi, max(1, (hi - lo) // (10 if dark else 6))))
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{df.index[k]:%b %d}" for k in ticks], fontsize=8 if dark else 7)
    ax.tick_params(axis="y", labelsize=8 if dark else 7)
    line = (f"{e['kind']:<16}{'up' if sgn > 0 else 'down':<5}{df.index[i]:{fmt}}  best {best:+6.1f}%  "
            f"after {after_n}: {end:+6.1f}%" + ("" if no_tgt else f"  target {'HIT ' if hit_t else 'miss'}")
            + ("" if gap is None else f"  gap {gap['level']:.2f} {'HIT' if hit_g else 'miss'}"))
    return line, ttl


if __name__ == "__main__":
    sys.exit(main())
