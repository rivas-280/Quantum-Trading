"""Chart snapshot (PNG) of one ETF on one timeframe, for Slack signal alerts.

The background scanner has no screen, so it can't screenshot the dashboard's
chart window; this draws the same chart straight to a file with matplotlib:
candles with Bollinger Bands and volume, then RSI, StochRSI and MACD panels,
with the signal candle highlighted and the current values in each panel.
It uses the indicator frame the scan already computed, so the picture shows
exactly what the scanner judged.
"""

from __future__ import annotations

import datetime as dt
import math
import time
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parent.parent
CHART_DIR = SKILL_DIR / "state" / "charts"
KEEP_DAYS = 3                 # snapshots older than this are deleted

BG, PANEL, GRID = "#131722", "#1e222d", "#2a2e39"
TEXT, MUTED = "#d1d4dc", "#787b86"
UP, DOWN, UP_VOL, DOWN_VOL = "#26a69a", "#ef5350", "#1d4b48", "#5a2a2d"
BB_BAND, BB_MID = "#5b9cf6", "#f6c85f"
RSI_COLORS = ["#f6c85f", "#c77dff", "#5b9cf6"]
K_COLOR, D_COLOR = "#5b9cf6", "#ff9800"
HIGHLIGHT = "#f0b429"
LINE, TARGET = "#4c8dff", "#b083f0"            # pattern lines, targets (pattern alerts)
_BOX = {"facecolor": PANEL, "edgecolor": "none", "alpha": 0.85, "pad": 2}


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _fmt(v, nd=2) -> str:
    f = _num(v)
    return "–" if f is None else f"{f:,.{nd}f}"


def _labels(index, tf: str) -> list[str]:
    fmt = {"1mo": "%b %Y", "1wk": "%b %d %Y", "1d": "%b %d", "1D": "%b %d"}.get(tf, "%b %d %H:%M")
    return [ts.strftime(fmt) for ts in index]


def render(df, ticker: str, tf: str, cfg: dict, *, direction: str, level: str, name: str = "",
           funds: str = "", source: str = "", path: Path | None = None, bars: int = 90,
           overlay: dict | None = None, note: str = "signal candle", headline: str | None = None) -> Path:
    """Draw the last `bars` candles of `df` (an indicator frame from
    scan.compute_indicators) and save a PNG; returns its path.
    overlay (pattern alerts): {"lines": [[i0, y0, i1, y1], ...] in candle indexes of df,
    "hlines": [[price, "target" | "stop", label], ...], "zones": [[low, high, label], ...]}."""
    from matplotlib.figure import Figure               # no pyplot: no GUI backend, safe in the background
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    d = df.tail(bars)
    n = len(d)
    if n == 0:
        raise ValueError(f"no candles for {ticker} {tf}")
    x = list(range(n))
    bull = direction == "bull"
    rules = cfg.get("rules") or {}
    rsi_lo, rsi_hi = rules.get("rsi", {}).get("oversold", 30), rules.get("rsi", {}).get("overbought", 70)
    st_lo, st_hi = rules.get("stochrsi", {}).get("oversold", 30), rules.get("stochrsi", {}).get("overbought", 70)
    rsi_lens = [int(v) for v in cfg["indicators"]["rsi"]["lengths"]]
    m, b = cfg["indicators"]["macd"], cfg["indicators"]["bollinger"]
    s = cfg["indicators"]["stochrsi"]
    last = d.iloc[-1]

    fig = Figure(figsize=(11, 8.2), dpi=110, facecolor=BG)
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(4, 1, height_ratios=[3.2, 1, 1, 1.1], hspace=0.08,
                          left=0.06, right=0.92, top=0.895, bottom=0.08)
    axes = [fig.add_subplot(gs[i]) for i in range(4)]
    for ax in axes[1:]:
        ax.sharex(axes[0])
    for ax in axes:
        ax.set_facecolor(PANEL)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.yaxis.tick_right()
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.axvspan(n - 1.5, n - 0.5, color=HIGHLIGHT, alpha=0.12, zorder=0)   # the signal candle
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)

    # price: candles, Bollinger Bands, volume underneath
    ax = axes[0]
    o, h, l, c = (d[k].astype(float).tolist() for k in ("open", "high", "low", "close"))
    colors = [UP if cc >= oo else DOWN for oo, cc in zip(o, c)]
    ax.vlines(x, l, h, colors=colors, linewidth=0.9, zorder=2)
    ax.bar(x, [max(abs(cc - oo), 1e-9) for oo, cc in zip(o, c)], bottom=[min(oo, cc) for oo, cc in zip(o, c)],
           color=colors, width=0.65, zorder=3)
    for col, color, width in (("bb_upper", BB_BAND, 1.0), ("bb_lower", BB_BAND, 1.0), ("bb_mid", BB_MID, 0.9)):
        ax.plot(x, d[col].astype(float).tolist(), color=color, linewidth=width, zorder=2)
    ax.fill_between(x, d["bb_lower"].astype(float).tolist(), d["bb_upper"].astype(float).tolist(),
                    color=BB_BAND, alpha=0.06, zorder=1)
    lo_, hi_ = min(l), max(h)
    if overlay:
        off = len(df) - n                              # df candle j is drawn at x = j - off
        near = lambda y: 0.75 * c[-1] <= y <= 1.25 * c[-1]
        for x0, y0, x1, y1 in overlay.get("lines") or []:
            a0, a1 = x0 - off, x1 - off
            if a1 < 0 or a1 == a0 and a0 < 0:
                continue
            if a0 < 0:                                 # starts before the chart: clip at its left edge
                y0, a0 = y0 + (y1 - y0) * (0 - a0) / (a1 - a0), 0
            ax.plot([a0, a1], [y0, y1], color=LINE, linewidth=1.8, zorder=5)
            lo_, hi_ = min(lo_, y0, y1), max(hi_, y0, y1)
        for y, kind, label in overlay.get("hlines") or []:
            color = DOWN if kind == "stop" else TARGET
            ax.axhline(y, color=color, linestyle=":", linewidth=1.3, zorder=4)
            ax.text(1, y, f" {label}", color=color, fontsize=8, va="bottom", zorder=6, bbox=_BOX)
            if near(y):
                lo_, hi_ = min(lo_, y), max(hi_, y)
        for y0, y1, label in overlay.get("zones") or []:
            ax.axhspan(y0, y1, color=HIGHLIGHT, alpha=0.16, zorder=1)
            ax.text(1, y1, f" {label} {_fmt(y0)}-{_fmt(y1)}", color=HIGHLIGHT, fontsize=8, va="bottom", zorder=6,
                    bbox=_BOX)
            if near(y0) and near(y1):
                lo_, hi_ = min(lo_, y0), max(hi_, y1)
    pad = (hi_ - lo_) * 0.06 or 1
    ax.set_ylim(lo_ - pad * 2.2, hi_ + pad)
    mark_y = l[-1] - pad if bull else h[-1] + pad
    ax.annotate("▲" if bull else "▼", (n - 1, mark_y), ha="center", va="top" if bull else "bottom",
                color=UP if bull else DOWN, fontsize=14, zorder=4)
    if "volume" in d:
        vol = ax.twinx()
        vol.bar(x, d["volume"].fillna(0).astype(float).tolist(), width=0.65, zorder=0,
                color=[UP_VOL if cc >= oo else DOWN_VOL for oo, cc in zip(o, c)])
        vmax = float(d["volume"].max() or 1)
        vol.set_ylim(0, vmax * 4.5)
        vol.axis("off")
        ax.set_zorder(vol.get_zorder() + 1)
        ax.patch.set_visible(False)
    ax.text(0.005, 0.98, f"O {_fmt(last['open'])}  H {_fmt(last['high'])}  L {_fmt(last['low'])}  "
            f"C {_fmt(last['close'])}    BB({b['length']}, {b['stddev']:g})  upper {_fmt(last['bb_upper'])}  "
            f"20 MA {_fmt(last['bb_mid'])}  lower {_fmt(last['bb_lower'])}",
            transform=ax.transAxes, va="top", color=TEXT, fontsize=8.5, family="monospace", bbox=_BOX)

    # RSI
    ax = axes[1]
    for i, ln in enumerate(rsi_lens):
        ax.plot(x, d[f"rsi{ln}"].astype(float).tolist(), color=RSI_COLORS[i % len(RSI_COLORS)], linewidth=1.1)
    _levels(ax, rsi_lo, rsi_hi)
    ax.text(0.005, 0.95, "RSI " + "  ".join(f"{ln}: {_fmt(last[f'rsi{ln}'], 1)}" for ln in rsi_lens),
            transform=ax.transAxes, va="top", color=TEXT, fontsize=8.5, family="monospace", bbox=_BOX)

    # StochRSI
    ax = axes[2]
    ax.plot(x, d["stoch_k"].astype(float).tolist(), color=K_COLOR, linewidth=1.1)
    ax.plot(x, d["stoch_d"].astype(float).tolist(), color=D_COLOR, linewidth=1.1)
    _levels(ax, st_lo, st_hi)
    ax.text(0.005, 0.95, f"StochRSI ({s['smooth_k']}, {s['smooth_d']}, {s['rsi_length']}, {s['stoch_length']})  "
            f"K {_fmt(last['stoch_k'], 1)}  D {_fmt(last['stoch_d'], 1)}",
            transform=ax.transAxes, va="top", color=TEXT, fontsize=8.5, family="monospace", bbox=_BOX)

    # MACD
    ax = axes[3]
    hist = d["macd_hist"].astype(float).tolist()
    prev = [math.nan] + hist[:-1]
    hist_colors = [(UP if hv >= 0 else DOWN) if (math.isnan(pv) or abs(hv) >= abs(pv)) else
                   ("#b2dfdb" if hv >= 0 else "#ffcdd2") for hv, pv in zip(hist, prev)]
    ax.bar(x, [0 if math.isnan(v) else v for v in hist], color=hist_colors, width=0.65)
    ax.plot(x, d["macd"].astype(float).tolist(), color=K_COLOR, linewidth=1.1)
    ax.plot(x, d["macd_signal"].astype(float).tolist(), color=D_COLOR, linewidth=1.1)
    ax.axhline(0, color=MUTED, linewidth=0.6)
    ax.text(0.005, 0.95, f"MACD ({m['fast']}, {m['slow']}, {m['signal']})  MACD {_fmt(last['macd'], 3)}  "
            f"signal {_fmt(last['macd_signal'], 3)}  hist {_fmt(last['macd_hist'], 3)}",
            transform=ax.transAxes, va="top", color=TEXT, fontsize=8.5, family="monospace", bbox=_BOX)

    labels = _labels(d.index, tf)
    step = max(1, n // 8)
    ticks = list(range(n - 1, -1, -step))[::-1]
    axes[3].set_xticks(ticks)
    axes[3].set_xticklabels([labels[i] for i in ticks], rotation=0)
    axes[0].set_xlim(-1, n + 1)

    word = "BULLISH" if bull else "BEARISH"
    fig.text(0.06, 0.965, f"{ticker}  {tf}" + (f"   {name}" if name else ""), color=TEXT, fontsize=16,
             fontweight="bold", va="center")
    fig.text(0.06, 0.928, f"{headline or word + ' ' + level}  ·  ${_fmt(last['close'])}", color=UP if bull else DOWN,
             fontsize=12, fontweight="bold", va="center")
    if funds:
        fig.text(0.92, 0.928, ("Leveraged: " if bull else "Inverse leveraged: ") + funds, color=TEXT,
                 fontsize=10, va="center", ha="right")
    when = d.index[-1].strftime({"1mo": "%b %Y", "1wk": "week of %b %d", "1d": "%a %b %d",
                                 "1D": "%a %b %d"}.get(tf, "%a %b %d %H:%M"))
    fig.text(0.06, 0.02, f"Highlighted = {note} ({when}{'' if tf in ('1mo', '1wk') else ' ET'})" + (f"  ·  data: {source}" if source else "")
             + "  ·  Screening alert from the ETF signal scanner, not financial advice.",
             color=MUTED, fontsize=8)

    path = path or CHART_DIR / f"{ticker}_{tf}_{dt.datetime.now():%Y%m%d_%H%M%S}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=BG)
    return path


def _levels(ax, lo, hi):
    ax.set_ylim(0, 100)
    for v in (lo, hi):
        ax.axhline(v, color=MUTED, linewidth=0.7, linestyle="--")
    ax.axhspan(lo, hi, color=MUTED, alpha=0.05)


def cleanup(now: float | None = None, keep_days: float = KEEP_DAYS, folder: Path | None = None) -> int:
    """Delete snapshots older than `keep_days`; returns how many were removed."""
    folder = folder or CHART_DIR
    cutoff = (now or time.time()) - keep_days * 86400
    removed = 0
    for p in folder.glob("*.png") if folder.exists() else []:
        try:
            if p.stat().st_mtime < cutoff:
                p.unlink()
                removed += 1
        except OSError:
            pass
    return removed
