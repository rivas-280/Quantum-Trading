"""Chart-pattern breakouts: ranges, flags, pennants, cup and handle.

Rule-based, measured in ATR (average true range, 14) so the same rules work on
daily and intraday candles and on calm or volatile ETFs. Everything is judged
on candles up to the breakout candle (no look-ahead). Bearish patterns are the
mirror images (except cup and handle, bullish only).

  range       N = 8-30 candles boxed in: high-to-low height <= 2.5 ATR, the top
              and the bottom each touched at least twice (within 0.25 ATR), and
              no clear slope. Breakout: a close above the top (below the bottom).
              Target: the box height added to the breakout level.
  flag        a pole: a rise of >= 4 ATR in 3-10 candles; then 3-15 candles
              drifting sideways-to-down in a channel (both trendlines sloping down
              or flat, roughly parallel) that gives back <= 50% of the pole.
              Breakout: a close above the upper trendline. Target: the pole height.
  pennant     the same pole; then 3-15 candles with converging trendlines (highs
              falling, lows rising). Breakout and target as for a flag.
  cup_handle  a left rim, a rounded (U-shaped: a parabola fits the closes, R^2 >= 0.6)
              bottom and a right rim within 20% of the cup's
              depth of each other, 15-120 candles apart, cup depth >= 3 ATR, the
              low in the middle half and >= 15% of the cup's candles in its lower
              third; then a 3-20 candle handle (<= 1/4 of the cup) that pulls back
              <= 50% of the depth and stays in the cup's upper half. Breakout: a
              close above the right rim / handle high. Target: the cup depth.

  triangle    ascending = flat top over rising lows (breaks up), descending =
              flat bottom under falling highs (breaks down), symmetrical = falling
              highs and rising lows at similar angles (either way). The flat side
              moves <= FLAT_ATR ATRs over the pattern; both lines start together at
              a mouth >= TRI_MOUTH_ATR ATRs, and the break comes 40-100% of the way
              to the apex. Lines through the last 2-3 swing highs and
              lows within 80 candles, every close inside, the gap now < 70% of
              the start. Breakout: a close outside either line. Target: the
              starting height. e["shape"] = "ascending" / "descending".
  rising_wedge / falling_wedge  the same, with both lines rising (lower steeper;
              breaks down) or both falling (upper steeper; breaks up).
  falling_channel / rising_channel  drawn by hand-style, no minimum touches: a line
              from the highest swing high through the latest lower high and a
              parallel line through the lowest low since (rising: the mirror).
              Breakout: a close above a falling channel / below a rising one.
              Target: the channel's width.
  small_channel_up / small_channel_down  a pause after a sharp run up / drop (the
              flag's pole): 5-15 candles between two parallel lines that ride the
              wicks, no taller than 40% of the run and clearly flatter than it; it
              may keep creeping the run's way (a flag may not). Breaks either way:
              a close above the upper line or below the lower one. Target: the
              channel's height. (_small_channel)
  double_bottom / double_top  two swing lows within 0.6 ATR, 8-60 candles apart,
              no lower low between, the peak between them (neckline) >= 2 ATR
              higher; breakout: a close above the neckline within 40 candles of
              the second low. Target: the same height again.

Each detection: {kind, direction, i (breakout candle), start, level (breakout
price level), target, lines: [(i0, y0, i1, y1), ...], vol_dry (volume lighter in
the consolidation than before it)}.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RANGE_LENS = (30, 25, 20, 16, 12, 10, 8)
RANGE_ATR, TOUCH_ATR = 2.5, 0.25
POLE_ATR, POLE_LENS, FLAG_LENS = 4.0, range(3, 11), range(3, 16)
CUP_MIN, CUP_MAX, HANDLE_LENS, PIVOT_K = 15, 120, range(3, 21), 3


def atr(df: pd.DataFrame, n: int = 14) -> np.ndarray:
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    pc = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def _fit(y: np.ndarray, x0: int) -> tuple[float, float]:
    """Least-squares line through y at x = x0, x0+1, ... -> (slope, intercept) in absolute x."""
    x = np.arange(x0, x0 + len(y), dtype=float)
    slope, icpt = np.polyfit(x, y, 1)
    return float(slope), float(icpt)


def _range(h, l, c, a, i, d):
    for n in RANGE_LENS:
        s = i - n
        if s < 1:
            continue
        top, bot = h[s:i].max(), l[s:i].min()
        height = top - bot
        if height <= 0 or height > RANGE_ATR * a[i - 1]:
            continue
        if (h[s:i] >= top - TOUCH_ATR * a[i - 1]).sum() < 2 or (l[s:i] <= bot + TOUCH_ATR * a[i - 1]).sum() < 2:
            continue
        slope, _ = _fit(c[s:i], s)
        if abs(slope) * n > 0.5 * height:
            continue
        level = top if d > 0 else bot
        if (c[i] - level) * d > 0 and (c[i - 1] - level) * d <= 0:
            return {"kind": "range", "start": s, "level": level, "target": level + d * height,
                    "lines": [(s, top, i, top), (s, bot, i, bot)]}
    return None


def _flag(h, l, c, a, i, d):
    hh, ll = (h, l) if d > 0 else (-l, -h)          # mirror bearish into bullish
    cc = c * d
    for f in FLAG_LENS:
        f0 = i - f                                   # first flag candle
        t = f0 - 1                                   # pole top
        if t < 12:
            break
        if hh[t] < hh[f0:i].max():                    # the pole top must be the highest point
            continue
        for p in POLE_LENS:
            s = t - p
            if s < 0:
                break
            rise = hh[t] - ll[s:t + 1].min()
            if rise < POLE_ATR * a[t]:
                continue
            if hh[s:t].max(initial=-np.inf) > hh[t]:
                continue                              # the pole ends at its own peak, not after a drift
            fh, fl = hh[f0:i], ll[f0:i]
            if hh[t] - fl.min() > 0.5 * rise or fh.max() - fl.min() > 0.5 * rise:
                continue
            su, iu = _fit(fh, f0)
            sl, il = _fit(fl, f0)
            tol = 0.15 * a[t]                         # "flat" = moves < 0.15 ATR per candle
            if su < 0 and sl > 0 and f >= 5 and (su - sl) * f <= -0.4 * ((su * f0 + iu) - (sl * f0 + il)):
                kind = "pennant"                      # >= 5 candles, the lines close at least 40% of the opening
            elif su <= tol and sl <= tol and abs(su - sl) <= 0.25 * a[t]:
                kind = "flag"
            else:
                continue
            upper_i, upper_prev = su * i + iu, su * (i - 1) + iu
            if cc[i] > upper_i and cc[i - 1] <= upper_prev:
                low_at = s + int(np.argmin(ll[s:t + 1]))
                lines = [(f0, su * f0 + iu, i, upper_i), (f0, sl * f0 + il, i, sl * i + il), (low_at, ll[low_at], t, hh[t])]
                if d < 0:
                    upper_i = -upper_i
                    lines = [(x0, -y0, x1, -y1) for x0, y0, x1, y1 in lines]
                return {"kind": kind, "start": s, "level": upper_i, "target": upper_i + d * rise, "lines": lines,
                        "pole": (s, t)}
    return None


SMALL_LENS = range(15, 4, -1)   # candles in a small channel: the longest stretch that fits, 5-15
SMALL_WIDTH = 0.4               # its height (line to line): at most this share of the run before it
SMALL_GIVE_BACK = 0.5           # ...and it gives back at most this share of the run
SMALL_SLOPE = 1 / 3             # its lines climb at most this fast, as a share of the run's own pace
SMALL_DRIFT = 0.5               # ...and over its whole length move at most this share of the run


def _small_channel(h, l, c, a, i, d, run, memo=None):
    """A small channel after a sharp run, breaking at candle i (SOXX 1h, Nov 9 2026: the user boxed the
    pause after a +7.5% morning in a tight channel that kept creeping up -- too short for the swing-based
    channels, and not a flag, whose highs must stay under the pole's top).
    run = 1: after a run up (the flag's pole: >= POLE_ATR ATRs in 3-10 candles, ending at its own peak);
    run = -1: after a drop (the mirror). Then 5-15 candles between two parallel lines: the slope is the
    best-fit line through the candles' midpoints, the upper line sits on the highest high and the lower
    on the lowest low (so every wick is inside), each line touched at least twice (within TOUCH_ATR).
    The channel is no taller than SMALL_WIDTH of the run, gives back <= SMALL_GIVE_BACK of it, and is
    clearly flatter than the run (SMALL_SLOPE, SMALL_DRIFT). The longest stretch that fits is the channel.
    Breakout (d = 1 up / -1 down): a close past the line. Target: the channel's height.
    memo: a dict kept for one detect() call, so the run at each candle and the channel before each
    candle are worked out once (they depend on earlier candles only)."""
    hh, ll, cc = (h, l, c) if run > 0 else (-l, -h, -c)     # mirror a drop into a run up
    memo = {} if memo is None else memo
    if ("shape", run, i) not in memo:
        memo["shape", run, i] = _small_shape(hh, ll, a, i, run, memo)
    shape = memo["shape", run, i]
    if shape is None:
        return None
    f0, t, s, low_at, m, top, bot = shape
    line = (top if d * run > 0 else bot) + m * i             # the line this close has to clear
    if (cc[i] - line) * d * run <= 0:
        return None                                          # still inside the channel
    lines = [(f0, m * f0 + top, i, m * i + top), (f0, m * f0 + bot, i, m * i + bot), (low_at, ll[low_at], t, hh[t])]
    if run < 0:
        line = -line
        lines = [(x0, -y0, x1, -y1) for x0, y0, x1, y1 in lines]
    return {"kind": "small_channel_up" if run > 0 else "small_channel_down", "start": s, "first": f0,
            "level": line, "target": line + d * (top - bot), "lines": lines, "pole": (s, t)}


def _small_shape(hh, ll, a, i, run, memo):
    """The small channel made of the candles before candle i (mirrored prices: the run is up), or None:
    (first candle, the run's top, the run's start, the run's low, slope, upper offset, lower offset)."""
    for f in SMALL_LENS:
        f0 = i - f                                           # first channel candle
        t = f0 - 1                                           # the run's top
        if t < 12:
            continue
        if ("run", run, t) not in memo:
            memo["run", run, t] = None
            for p in POLE_LENS:
                s = t - p
                if s < 0:
                    break
                rise = hh[t] - ll[s:t + 1].min()
                if rise >= POLE_ATR * a[t] and hh[s:t].max(initial=-np.inf) <= hh[t]:
                    memo["run", run, t] = (s, rise, s + int(np.argmin(ll[s:t + 1])))
                    break
        if memo["run", run, t] is None:
            continue
        s, rise, low_at = memo["run", run, t]
        fh, fl = hh[f0:i], ll[f0:i]
        if hh[t] - fl.min() > SMALL_GIVE_BACK * rise:
            continue
        x = np.arange(f0, i, dtype=float)
        m = float(np.polyfit(x, (fh + fl) / 2, 1)[0])
        top, bot = float((fh - m * x).max()), float((fl - m * x).min())
        width = top - bot
        steep = abs(m) * (f - 1) > SMALL_DRIFT * rise or abs(m) > SMALL_SLOPE * rise / max(1, t - low_at)
        if width <= 0 or width > SMALL_WIDTH * rise or steep:
            continue
        tol = TOUCH_ATR * a[t]
        if (fh - (m * x + top) >= -tol).sum() < 2 or (fl - (m * x + bot) <= tol).sum() < 2:
            continue
        return f0, t, s, low_at, m, top, bot
    return None


def pivots_high(h: np.ndarray, k: int = PIVOT_K) -> np.ndarray:
    out = np.zeros(len(h), bool)
    for j in range(k, len(h) - k):
        w = h[j - k:j + k + 1]
        out[j] = h[j] == w.max() and (w == h[j]).sum() == 1
    return out


def _rounded(closes: np.ndarray, min_r2: float = 0.6) -> bool:
    """A U shape: a parabola opening upward fits the closes (R^2 >= min_r2) with
    its low point in the middle half of the cup."""
    x = np.linspace(-1, 1, len(closes))
    coef = np.polyfit(x, closes, 2)
    if coef[0] <= 0:
        return False
    fit = np.polyval(coef, x)
    ss_res, ss_tot = ((closes - fit) ** 2).sum(), ((closes - closes.mean()) ** 2).sum()
    vertex = -coef[1] / (2 * coef[0])
    return ss_tot > 0 and 1 - ss_res / ss_tot >= min_r2 and -0.5 <= vertex <= 0.5


def _cup(h, l, c, a, i, ph):
    for hl in HANDLE_LENS:
        rc = i - hl - 1                               # right rim
        if rc < CUP_MIN + PIVOT_K or rc + PIVOT_K > i - 1 or not ph[rc]:
            continue
        hdl_l, hdl_h = l[rc + 1:i].min(), h[rc + 1:i].max()
        level = max(h[rc], hdl_h)
        if not (c[i] > level and c[i - 1] <= level):
            continue
        for lc in range(rc - CUP_MIN, max(-1, rc - CUP_MAX - 1), -1):
            if not ph[lc]:
                continue
            seg_l = l[lc:rc + 1]
            b = lc + int(np.argmin(seg_l))
            bot = seg_l.min()
            rim = max(h[lc], h[rc])
            depth = rim - bot
            if depth < 3 * a[rc] or abs(h[lc] - h[rc]) > 0.2 * depth:
                continue
            if h[lc + 1:rc].max() > rim + 0.1 * depth:
                continue
            pos = (b - lc) / (rc - lc)
            if not 0.25 <= pos <= 0.75:
                continue
            if (seg_l <= bot + depth / 3).mean() < 0.15:
                continue
            if not _rounded(c[lc:rc + 1]):
                continue
            if rim - hdl_l > 0.5 * depth or hdl_l < bot + 0.5 * depth or hl > (rc - lc) / 4:
                continue
            return {"kind": "cup_handle", "start": lc, "level": level, "target": level + depth,
                    "lines": [(lc, h[lc], rc, h[rc]), (lc, bot, rc, bot), (rc, level, i, level)], "cup": (lc, b, rc)}
    return None


def _swings(h, l, k=PIVOT_K):
    """Swing highs / lows (index lists); a swing at j is only known from candle j + k."""
    n = len(h)
    hi = [j for j in range(k, n - k) if h[j] == h[j - k:j + k + 1].max()]
    lo = [j for j in range(k, n - k) if l[j] == l[j - k:j + k + 1].min()]
    return np.array(hi, int), np.array(lo, int)


TRI_PULLBACK = 0.33   # the low after a triangle's high pulls back at least this share of the run up to it
TRI_MOUTH_ATR = 3.0   # a triangle's opening height, in ATRs
FLAT_ATR = 1.0        # a triangle's flat side moves at most this many ATRs over the whole pattern


def _converging(h, l, c, a, i, sh, sl_):
    """Triangle (one side nearly flat) / rising wedge / falling wedge breaking out at candle i.
    Lines are fitted through the last 2-3 known swing highs and lows (within 80
    candles); every close since the first of them must be inside (0.3 ATR slack,
    one miss allowed) and the lines must converge (gap now < 70% of the start)."""
    hs_all = sh[(sh >= i - 80) & (sh + PIVOT_K <= i - 1)][-3:]
    ls_all = sl_[(sl_ >= i - 80) & (sl_ + PIVOT_K <= i - 1)][-3:]
    if len(hs_all) < 2 or len(ls_all) < 2:
        return []
    for hs in (hs_all, hs_all[-2:]):                  # the last three swings, else the last two
        for ls in (ls_all, ls_all[-2:]):
            found = _converging_fit(h, l, c, a, i, hs, ls)
            if found:
                return found
    return []


def _converging_fit(h, l, c, a, i, hs, ls):
    s0 = int(min(hs[0], ls[0]))
    if i - s0 < 12:
        return []
    su, bu = np.polyfit(hs.astype(float), h[hs], 1)
    sl, bl = np.polyfit(ls.astype(float), l[ls], 1)
    up = lambda x: su * x + bu
    dn = lambda x: sl * x + bl
    w0, w1 = up(s0) - dn(s0), up(i) - dn(i)
    if w0 <= 0 or w1 <= 0:
        return []
    parallel = 0.8 <= w1 / w0 <= 1.25
    if w1 > 0.7 * w0 and not parallel:
        return []
    tol = 0.3 * a[i - 1]
    x = np.arange(s0, i)
    if ((c[x] > up(x) + tol) | (c[x] < dn(x) - tol)).sum() > 1:
        return []
    if np.abs(h[hs] - up(hs)).max() > 2 * tol or np.abs(l[ls] - dn(ls)).max() > 2 * tol:
        return []                                       # the swings don't line up
    flat = 0.05 * a[i - 1]                              # slope smaller than this per candle = flat
    if parallel:
        if su < -flat and sl < -flat:
            kind = "falling_channel"
        elif su > flat and sl > flat:
            kind = "rising_channel"
        else:
            return []
        lines = [(int(hs[0]), up(hs[0]), i, up(i)), (int(ls[0]), dn(ls[0]), i, dn(i))]
        out = []
        if c[i] > up(i) and c[i - 1] <= up(i - 1):
            out.append((1, {"kind": kind, "start": s0, "level": up(i), "target": up(i) + w1, "lines": lines}))
        if c[i] < dn(i) and c[i - 1] >= dn(i - 1):
            out.append((-1, {"kind": kind, "start": s0, "level": dn(i), "target": dn(i) - w1, "lines": lines}))
        return out
    span = i - s0
    shape = None
    if abs(su) * span <= FLAT_ATR * a[i - 1] and sl > flat:
        kind, shape = "triangle", "ascending"          # flat top, rising lows
    elif abs(sl) * span <= FLAT_ATR * a[i - 1] and su < -flat:
        kind, shape = "triangle", "descending"         # flat bottom, falling highs
    elif su < -flat and sl > flat and 1 / 3 <= -su / sl <= 3:
        kind, shape = "triangle", "symmetrical"        # falling highs, rising lows, at similar angles
    elif su < -flat and sl > flat:
        return []                                       # one side much steeper: not a clean triangle
    elif su > flat and sl > su:
        kind = "rising_wedge"
    elif sl < -flat and su < sl:
        kind = "falling_wedge"
    else:
        return []
    if kind == "triangle":
        # the textbook shape: both lines start together at a wide mouth (>= TRI_MOUTH_ATR), price swings
        # between them, and the break comes in the back part of the triangle, before the apex
        if abs(int(hs[0]) - int(ls[0])) > 0.4 * span or w0 < TRI_MOUTH_ATR * a[i - 1] or span < 15:
            return []
        apex = s0 + span * w0 / (w0 - w1)               # where the lines meet
        if not s0 + 0.4 * (apex - s0) <= i < apex:
            return []
    lines = [(int(hs[0]), up(hs[0]), i, up(i)), (int(ls[0]), dn(ls[0]), i, dn(i))]   # each from its first swing
    out = []
    extra = {"shape": shape} if shape else {}
    # ascending triangles break up through the flat top, descending ones down through the flat bottom;
    # symmetrical ones either way
    up_ok = kind == "falling_wedge" or (kind == "triangle" and shape != "descending")
    dn_ok = kind == "rising_wedge" or (kind == "triangle" and shape != "ascending")
    if c[i] > up(i) and c[i - 1] <= up(i - 1) and up_ok:
        out.append((1, {"kind": kind, "start": s0, "level": up(i), "target": up(i) + w0, "lines": lines, **extra}))
    if c[i] < dn(i) and c[i - 1] >= dn(i - 1) and dn_ok:
        out.append((-1, {"kind": kind, "start": s0, "level": dn(i), "target": dn(i) - w0, "lines": lines, **extra}))
    return out


BREAK_ATR = 0.5      # a drawn channel breaks on a close at least this many ATRs past the line
P1_GAP = 10           # the second point of a drawn channel line is at least this many candles after the first


def _channel_line(h, l, c, a, i, sh, sl_, d, ma=None):
    """The drawn channel's breakout line as of candle i (see _drawn_channel), in mirrored prices
    (d=-1 flips the sign, so 'up' is always the line price has to clear). None if there's no line."""
    hh, ll, cc = (h, l, c) if d > 0 else (-l, -h, -c)
    mm = None if ma is None else (ma if d > 0 else -ma)
    tops = sh if d > 0 else sl_
    pts = tops[(tops >= i - 80) & (tops + PIVOT_K <= i - 1)]
    if len(pts) < 2:
        return None
    p0 = pts[np.argmax(hh[pts])]                       # the highest swing high in the window
    if i - p0 < 10:
        return None
    # second point: a swing high at least P1_GAP candles later -- of those, the one giving the shallowest
    # line, so the line rides on top of the swing highs (a high right next to p0 may poke through)
    js = pts[pts >= p0 + P1_GAP]
    if len(js) == 0:
        return None
    slopes = (hh[js] - hh[p0]) / (js - p0)
    k = int(np.argmax(slopes))
    s, p1 = float(slopes[k]), int(js[k])
    if s > -0.05 * a[i - 1]:
        return None                                    # not falling
    up = lambda x: hh[p0] + s * (x - p0)
    mid = np.arange(p0 + 1, p1)
    if len(mid) and (hh[mid] - up(mid) > 0.3 * a[mid]).any():
        return None                                    # highs between the two points poke well through it
    # a clear close past the line -- and past the 20 MA: a rising channel that rode the upper band and
    # pulls back to the 20 MA is just pulling back, not breaking down (the mirror for falling channels)
    clear = lambda x: (cc[x] - up(x) >= BREAK_ATR * a[x - 1]) & (True if mm is None else cc[x] > mm[x])
    seg = np.arange(p1 + 1, i)
    hits = seg[clear(seg)] if len(seg) else seg
    return {"p0": int(p0), "p1": p1, "s": s, "up": up, "clear": clear, "hh": hh, "ll": ll, "cc": cc,
            "broke_before": bool(len(hits)), "first_break": int(hits[0]) if len(hits) else None}


def _inside_channel(h, l, c, a, i, sh, sl_, ma, s) -> bool:
    """True if a drawn channel (either way) that started before candle s is still intact at candle i:
    its line hasn't clearly broken before and doesn't clearly break now. A box inside it is just a
    stretch of the channel, not a range of its own (SOXX Aug 4-21 2026, inside the falling channel
    from the June high: "part of the channel").
    A counter-line that formed while a bigger, older channel the other way was still intact (the
    Jul 29 2026 rising line inside the June falling channel) isn't a channel, so it doesn't count."""
    lines = {d: _channel_line(h, l, c, a, i, sh, sl_, d, ma) for d in (1, -1)}
    for d, ln in lines.items():
        if ln is None or ln["p0"] >= s or ln["broke_before"] or ln["clear"](i):
            continue
        big = lines[-d]
        if big is not None and big["p0"] < ln["p0"] and (big["first_break"] is None or big["first_break"] > ln["p1"]):
            continue                                   # formed inside a bigger channel: not a channel
        return True
    return False


def _drawn_channel(h, l, c, a, i, sh, sl_, d, ma=None):
    """A channel drawn the way it's drawn by hand -- no minimum touches:
    falling (d=1, breaks up): a line from the highest swing high of the last 80
    candles to a swing high >= P1_GAP candles later (the one giving the shallowest
    line, so it rides on top of the swing highs), and a parallel line through the
    lowest low since; the breakout is a close above the upper line, by BREAK_ATR and
    on the far side of the 20 MA. detect() allows one breakout per anchor high: after
    that the channel is done and isn't redrawn.
    rising (d=-1, breaks down): the mirror (lowest swing low -> a later higher low,
    parallel through the highest high); the breakout is a close below the lower line.
    A channel running against a bigger, older channel that's still intact (a bounce
    inside a falling channel, a dip inside a rising one) isn't drawn."""
    ln = _channel_line(h, l, c, a, i, sh, sl_, d, ma)
    if ln is None or ln["broke_before"] or not ln["clear"](i):
        return None                                    # no line, already broke clearly, or just a poke
    big = _channel_line(h, l, c, a, i, sh, sl_, -d, ma)
    if big is not None and big["p0"] < ln["p0"] and not big["broke_before"] and not big["clear"](i):
        return None                                    # still inside a bigger channel going the other way
    p0, up, ll, s = ln["p0"], ln["up"], ln["ll"], ln["s"]
    low_i = p0 + int(np.argmin(ll[p0:i] - s * (np.arange(p0, i) - p0)))
    off = ll[low_i] - up(low_i)                        # parallel line through the lowest point
    dn = lambda x: up(x) + off
    lines = [(p0, up(p0), i, up(i)), (p0, dn(p0), i, dn(i))]
    level, width = up(i), -off
    if d < 0:
        lines = [(x0, -y0, x1, -y1) for x0, y0, x1, y1 in lines]
        level = -level
    return {"kind": "falling_channel" if d > 0 else "rising_channel", "start": p0, "level": level,
            "target": level + d * width, "lines": lines}


DOUBLE_K = 2           # swing order for double bottom / top lows (SOXX Aug 1 / Aug 6 2025 were 3 days apart)
DOUBLE_DEPTH_ATR = 1.5 # the bounce between the two lows (to the neckline), in ATRs
DOUBLE_MATCH_ATR = 0.35  # the two lows (highs) within this many ATRs of each other
DOUBLE_TOP_LOWER_ATR = 0.15  # a double top's second high at most this far below the first
DOUBLE_CLEAN = 8       # no lower low (higher high for tops) in this many candles before the first one
DOUBLE_MAX_GAP = 40    # the two lows of a double bottom (highs of a top) at most this many candles apart;
                       # further apart it reads as a base / channel, not a W


def _double(h, l, c, a, i, sh, sl_, d):
    """Double bottom (d=1) / top (d=-1) whose neckline breaks at candle i."""
    hh, ll, cc = (h, l, c) if d > 0 else (-l, -h, -c)
    lows = sl_ if d > 0 else sh                         # short swings (2 candles each side): close lows count
    cand = lows[(lows + DOUBLE_K <= i) & (lows >= i - 100)]
    for j2 in cand[::-1]:
        if i - j2 > 40:
            break
        for j1 in cand[cand < j2 - 2][::-1]:
            if j2 - j1 > DOUBLE_MAX_GAP:
                break
            low = min(ll[j1], ll[j2])
            if abs(ll[j1] - ll[j2]) > DOUBLE_MATCH_ATR * a[j2]:   # the two must match
                continue
            if d < 0 and ll[j2] - ll[j1] > DOUBLE_TOP_LOWER_ATR * a[j2]:
                continue                                 # a top whose second high is lower: a lower high, not a top
            if ll[j1:j2 + 1].min() < low - 0.1 * a[j2]:
                continue                                 # a lower low between them
            if ll[max(0, j1 - DOUBLE_CLEAN):j1].min(initial=np.inf) < low - 0.1 * a[j2]:
                continue                                 # a lower low just before: not clean, part of a channel
            neck_i = j1 + int(np.argmax(hh[j1:j2 + 1]))
            neck = hh[neck_i]
            if neck - low < DOUBLE_DEPTH_ATR * a[j2]:
                continue
            if cc[j2:i].min() < low or cc[j2 + 1:i].max(initial=-np.inf) > neck:
                continue                                 # broke the lows, or already broke out earlier
            if cc[i] > neck and cc[i - 1] <= neck:
                lines = [(j1, ll[j1], j2, ll[j2]), (j1, neck, i, neck)]
                if d < 0:
                    neck, low = -neck, -low
                    lines = [(x0, -y0, x1, -y1) for x0, y0, x1, y1 in lines]
                return {"kind": "double_bottom" if d > 0 else "double_top", "start": int(j1), "level": neck,
                        "target": neck + (neck - low), "lines": lines, "points": (int(j1), int(neck_i), int(j2))}
            break
    return None


def _drawn_triangle(h, l, c, a, i, sh, sl_, d, ma=None):
    """Ascending (d=1) / descending (d=-1) triangle drawn the way it's drawn by hand (SPY 4h, Nov-Dec
    2024): a horizontal line at the big swing high of the last 80 candles, and a rising line from the
    low of the run up to that high through a higher low after it (the flattest such line, so it runs under
    the lows). Breakout: a clear close above the flat line (BREAK_ATR, and above the 20 MA) near or
    before where the lines meet. Descending is the mirror: flat line at the big low, falling line
    from the big high through a lower high, breakdown below the flat line."""
    hh, ll, cc = (h, l, c) if d > 0 else (-l, -h, -c)
    mm = None if ma is None else (ma if d > 0 else -ma)
    tops, bots = (sh, sl_) if d > 0 else (sl_, sh)
    ok = lambda p: p[(p >= i - 80) & (p + PIVOT_K <= i - 1)]
    tops, bots = ok(tops), ok(bots)
    if len(tops) == 0 or len(bots) < 2:
        return None
    ph = int(tops[np.argmax(hh[tops])])                 # the flat line's high
    level = hh[ph]
    if i - ph < 6:
        return None
    prev = tops[tops < ph]                              # the leg into the high starts after the previous high
    before = bots[(bots < ph) & (bots > (prev[-1] if len(prev) else i - 80))]
    if len(before) == 0:
        return None
    l0 = int(before[np.argmin(ll[before])])             # the low of the run up to the high: the rising line starts here
    after = bots[(bots > ph) & (ll[bots] > ll[l0])]
    if len(after) == 0:
        return None
    if level - ll[after].min() < TRI_PULLBACK * (level - ll[l0]):
        return None                                     # no real pullback after the high: a pause, not a triangle
    slopes = (ll[after] - ll[l0]) / (after - l0)
    k = int(np.argmin(slopes))                          # flattest: the line runs under the lows
    sl1, l1 = float(slopes[k]), int(after[k])
    line = lambda x: ll[l0] + sl1 * (x - l0)
    mouth = level - line(ph)
    if mouth < TRI_MOUTH_ATR * a[ph]:
        return None
    apex = l0 + (level - ll[l0]) / sl1
    if i > apex + 0.25 * (apex - l0):
        return None                                     # well past where the lines meet
    seg = np.arange(ph + 1, i)
    if len(seg) and (cc[seg] - level >= BREAK_ATR * a[seg - 1]).any():
        return None                                     # broke out clearly earlier
    seg = np.arange(l1 + 1, i)
    if len(seg) and (line(seg) - cc[seg] > 0.3 * a[seg]).any():
        return None                                     # closed through the rising line: triangle broken
    if not (cc[i] - level >= BREAK_ATR * a[i - 1] and (mm is None or cc[i] > mm[i])):
        return None
    lines = [(ph, level, i, level), (l0, ll[l0], i, line(i))]
    tgt = level + mouth
    if d < 0:
        lines = [(x0, -y0, x1, -y1) for x0, y0, x1, y1 in lines]
        level, tgt = -level, -tgt
    return {"kind": "triangle", "shape": "ascending" if d > 0 else "descending", "start": min(ph, l0),
            "level": level, "target": tgt, "lines": lines, "anchor": ph}


DEFAULT_KINDS = ("range", "flag", "triangle", "wedge", "double", "channel", "small_channel")


def detect(df: pd.DataFrame, start: int = 40, kinds=DEFAULT_KINDS, state: dict | None = None) -> list[dict]:
    """Every pattern breakout from candle `start` on (each judged on candles up to it).
    kinds: range, flag (flags + pennants), triangle, wedge, double, channel, small_channel, cup_handle.
    state: the memory of earlier breakouts (one breakout per channel / box / pole ...). Pass the same
    dict on each call to feed candles in one at a time: detect(df.iloc[:t + 1], start=t, state=st)
    for t = 40, 41, ... gives the same breakouts as one detect(df) call (replay_check.py checks this).
    A back-test should detect from the start of the data and drop breakouts before its window,
    so the memory of earlier breakouts is the same as it would have been live."""
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    v = df["volume"].to_numpy(float) if "volume" in df else np.ones(len(df))
    a = atr(df)
    ph = pivots_high(h) if "cup_handle" in kinds else None
    sh, sl_ = _swings(h, l)
    sh2, sl2 = _swings(h, l, DOUBLE_K)
    ma20 = pd.Series(c).rolling(20).mean().to_numpy()
    out = []
    # channels (kind, anchor swing) that broke out once: done, never redrawn and broken again
    st = state if state is not None else {}
    broken = st.setdefault("broken", set())
    last_range = st.setdefault("last_range", {})      # direction -> (candle, level) of the last range breakout
    last_double = st.setdefault("last_double", {})    # direction -> candle of the last double bottom / top breakout
    last_small = st.setdefault("last_small", {})      # run (1 up / -1 down) -> candle of the last small-channel break
    memo = {}                                         # small channels: runs and shapes already worked out
    for i in range(max(start, 40), len(df)):
        conv = _converging(h, l, c, a, i, sh, sl_) if {"triangle", "wedge", "channel"} & set(kinds) else []
        for d in (1, -1):
            found = []
            db = _double(h, l, c, a, i, sh2, sl2, d) if {"double", "range"} & set(kinds) else None
            if "range" in kinds:
                rg = _range(h, l, c, a, i, d)
                # a box inside an intact channel is part of the channel; a box redrawn over the
                # candles of the last breakout the same way is the same range breaking again; and a
                # box around a double bottom / top that already broke out the same way is the double
                # (SOXX Mar 4-17 2022: "more of a double bottom" -- the double broke Mar 16, and its
                # breakout candles made the box top the range then broke on Mar 18)
                # ...unless that last breakout failed (closed back inside its box): then the box is
                # redrawn wider, taking in the poke, and can break out again (SOXX Jun 14 2021 poked
                # out of the May 27 box and fell back; the range is drawn May 27 - Jun 18)
                li, lv = last_range.get(d, (-1, np.nan))
                failed = li >= 0 and bool(((c[li + 1:i] - lv) * d < 0).any())
                if rg and not _inside_channel(h, l, c, a, i, sh, sl_, ma20, rg["start"]) \
                        and (li < rg["start"] or failed) and last_double.get(d, -1) < rg["start"]:
                    last_range[d] = (i, rg["level"])
                    found.append(rg)
            if db:
                last_double[d] = i
            fl = _flag(h, l, c, a, i, d) if "flag" in kinds else None
            if fl and (fl["kind"], d, int(fl["pole"][0])) not in broken:        # one breakout per pole
                broken.add((fl["kind"], d, int(fl["pole"][0])))
                found.append(fl)
            if "small_channel" in kinds:
                for run in (1, -1):
                    sc = _small_channel(h, l, c, a, i, d, run, memo)
                    # one break per channel: the next one is made of candles after this break. A flag or
                    # pennant breaking the same way on this candle is the flag, not a small channel too
                    if sc and last_small.get(run, -1) < sc["first"] and not (fl and run == d):
                        last_small[run] = i
                        found.append(sc)
            if "cup_handle" in kinds and d > 0:
                found.append(_cup(h, l, c, a, i, ph))
            if "double" in kinds:
                found.append(db)
            if "channel" in kinds:
                ch = _drawn_channel(h, l, c, a, i, sh, sl_, d, ma20)  # drawn style (falling up / rising down)
                if ch and (ch["kind"], ch["start"]) not in broken:
                    broken.add((ch["kind"], ch["start"]))
                    found.append(ch)
            if "triangle" in kinds:
                tr = _drawn_triangle(h, l, c, a, i, sh, sl_, d, ma20)
                if tr and ("triangle", d, tr["anchor"]) not in broken:
                    broken.add(("triangle", d, tr["anchor"]))
                    found.append(tr)
            for dd, p in conv:
                if dd == d and "wedge" in kinds and "wedge" in p["kind"]:
                    # one breakout per start of the breaking line: a wedge whose breakout slipped back
                    # isn't refitted and broken again a few candles later
                    key = (p["kind"], d, int(p["lines"][0][0] if d > 0 else p["lines"][1][0]))
                    if key not in broken:
                        broken.add(key)
                        found.append(p)
            for p in found:
                if not p:
                    continue
                s = p["start"]
                cons0 = p.get("pole", (s, s))[1] + 1 if "pole" in p else (p["cup"][2] + 1 if "cup" in p else s)
                before = v[max(0, s - 10):cons0].mean() if cons0 > s else v[max(0, s - 20):s].mean()
                during = v[cons0:i].mean() if i > cons0 else np.nan
                out.append({**p, "direction": "bull" if d > 0 else "bear", "i": i, "time": df.index[i],
                            "close": c[i], "atr": a[i], "vol_dry": bool(during < before) if before > 0 else False})
    return out
