"""Long trendline structures: channels and wedges (weekly or daily candles).

Lines are drawn through swing points (pivot highs / lows: the highest high or
lowest low within PIVOT_K candles either side), the way they're drawn by hand:

  channel  a line through two swing lows that price has respected since (closes
           at most `tol` below it, apart from the last few candles, which may be
           breaking it), plus a parallel line through the swing highs that the
           most highs touch; or the mirror (two swing highs + a parallel low line).
           Rising, falling or flat. Score = touches on both lines + its length.
  wedge    a line through two swing highs and a line through two swing lows,
           each respected the same way, that converge (the gap at the end is
           < 60% of the gap at the start). Rising wedge (both up, lower steeper)
           = usually bearish; falling wedge (both down, upper steeper) = bullish.

tol = 0.3 ATR (14 candles) at each candle. Each structure: {kind, upper: (slope,
intercept), lower: (slope, intercept), start, touches, where: position of the last
close in the structure (0 = lower line, 1 = upper line; < 0 below, > 1 above)}.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PIVOT_K = 4
TOL_ATR = 0.3
RECENT = 6           # the last candles may break a line (that's the signal)
MAX_VIOLATIONS = 2


def _atr(h, l, c, n=14):
    pc = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def pivots(h, l, k=PIVOT_K):
    n = len(h)
    hi = [j for j in range(k, n - k) if h[j] == h[j - k:j + k + 1].max()]
    lo = [j for j in range(k, n - k) if l[j] == l[j - k:j + k + 1].min()]
    return hi, lo


def _line(x0, y0, x1, y1):
    s = (y1 - y0) / (x1 - x0)
    return s, y0 - s * x0


def _respects(line, a, n, price, tol, side):
    """side=+1: price must stay above the line (support); -1: below (resistance)."""
    s, b = line
    x = np.arange(a, n - RECENT)
    if len(x) == 0:
        return False
    gap = (price[x] - (s * x + b)) * side
    return int((gap < -tol[x]).sum()) <= MAX_VIOLATIONS


def _touches(line, idx, price, tol):
    s, b = line
    return sum(1 for j in idx if abs(price[j] - (s * j + b)) <= tol[j])


def _where(upper, lower, i, c):
    u, d = upper[0] * i + upper[1], lower[0] * i + lower[1]
    return (c[i] - d) / (u - d) if u != d else np.nan


def channels(df: pd.DataFrame, min_span: int = 26, top: int = 3, k: int = PIVOT_K, min_other: int = 2) -> list[dict]:
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    n = len(c)
    tol = TOL_ATR * _atr(h, l, c)
    phi, plo = pivots(h, l, k)
    found = []
    for anchor, pts, other, side in (("low", plo, phi, 1), ("high", phi, plo, -1)):
        base_price, other_price = (l, h) if side > 0 else (h, l)
        for ai, a in enumerate(pts):
            for b in pts[ai + 1:]:
                if b - a < min_span:
                    continue
                line = _line(a, base_price[a], b, base_price[b])
                if not _respects(line, a, n, c if side > 0 else c, tol, side):
                    continue
                # parallel line: the offset through the swing points on the other side that the most touch
                best = None
                # the other side's swing points, plus the latest candle's extreme (it may be the newest touch)
                for j in [p for p in other if p >= a] + [n - 1]:
                    off = other_price[j] - (line[0] * j + line[1])
                    if off * side <= 0:
                        continue
                    par = (line[0], line[1] + off)
                    if not _respects(par, a, n, c, tol, -side):
                        continue
                    t = _touches(par, [p for p in other if p >= a] + [n - 1], other_price, tol)
                    if t >= min_other and (best is None or t > best[0]):
                        best = (t, par)
                if best is None:
                    continue
                t_base = _touches(line, [p for p in pts if p >= a], base_price, tol)
                upper, lower = (best[1], line) if side > 0 else (line, best[1])
                found.append({"kind": "channel", "anchor": anchor, "start": a, "upper": upper, "lower": lower,
                              "touches": t_base + best[0], "score": t_base + best[0] + (n - a) / 52,
                              "where": _where(upper, lower, n - 1, c)})
    found.sort(key=lambda s: -s["score"])
    return _distinct(found, top)


def wedges(df: pd.DataFrame, min_span: int = 20, top: int = 3) -> list[dict]:
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    n = len(c)
    tol = TOL_ATR * _atr(h, l, c)
    phi, plo = pivots(h, l)
    ups = [(a, b, _line(a, h[a], b, h[b])) for ai, a in enumerate(phi) for b in phi[ai + 1:] if b - a >= min_span]
    ups = [(a, b, ln) for a, b, ln in ups if _respects(ln, a, n, c, tol, -1)]
    los = [(a, b, _line(a, l[a], b, l[b])) for ai, a in enumerate(plo) for b in plo[ai + 1:] if b - a >= min_span]
    los = [(a, b, ln) for a, b, ln in los if _respects(ln, a, n, c, tol, 1)]
    found = []
    for ua, ub, up in ups:
        for la, lb, lo in los:
            start = min(ua, la)
            g0 = (up[0] - lo[0]) * start + (up[1] - lo[1])
            g1 = (up[0] - lo[0]) * (n - 1) + (up[1] - lo[1])
            if g0 <= 0 or not 0 < g1 < 0.6 * g0 and not g1 <= 0:
                continue
            if up[0] > 0 and lo[0] > up[0]:
                kind = "rising_wedge"
            elif up[0] < 0 and lo[0] < 0 and up[0] < lo[0]:
                kind = "falling_wedge"
            else:
                continue
            t = _touches(up, [p for p in phi if p >= start], h, tol) + _touches(lo, [p for p in plo if p >= start], l, tol)
            if t < 4:
                continue
            found.append({"kind": kind, "start": start, "upper": up, "lower": lo, "touches": t,
                          "score": t + (n - start) / 52, "where": _where(up, lo, n - 1, c)})
    found.sort(key=lambda s: -s["score"])
    return _distinct(found, top)


def _distinct(items: list[dict], top: int) -> list[dict]:
    """Drop near-duplicates (lines within ~2% of each other at the last candle)."""
    out = []
    for s in items:
        if all(abs(s["upper"][1] - o["upper"][1]) + abs(s["lower"][1] - o["lower"][1]) > 0 and
               not (abs(s["upper"][0] - o["upper"][0]) < 0.15 * max(abs(o["upper"][0]), 1e-9) and
                    abs(s["lower"][0] - o["lower"][0]) < 0.15 * max(abs(o["lower"][0]), 1e-9)) for o in out):
            out.append(s)
        if len(out) >= top:
            break
    return out
