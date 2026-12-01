"""Swing-structure trade setups: higher-low retest and head & shoulders legs.

Everything is judged as it would be live: swing points (pivots: the lowest low /
highest high within K candles either side) only count once K candles have
passed, and entries need a turn-up / turn-down trigger on that candle:
  turn up    RSI 7 crosses above RSI 14, or StochRSI K crosses above D
  turn down  the mirror
Each setup is a bracket trade: {kind, leg, direction, i (entry candle, at its
close), entry, target, stop, refs (candle indexes to draw)}.

  higher_low   swing low L1; a bounce of >= 1.5 ATR to a swing high H; a pullback
               into the lower 60% of that move that holds above L1; entry on the
               turn up within 10 candles of the pullback's low. Target H, stop just
               under the pullback low. (lower_high: the mirror, short.)
  inverse head & shoulders (hs_bottom), three legs:
    leg 1  head      after a left-shoulder swing low and the high after it (the
                     neckline, >= 1 ATR above), a lower low (the head, >= 0.25 ATR
                     below the shoulder) turns up: long, target the neckline,
                     stop under the head
    leg 2  to RS     price is back at the neckline (within 0.25 ATR) and turns down:
                     short, target the left shoulder's low, stop above the high
    leg 3  breakout  a right shoulder holds >= 0.25 ATR above the head, then a close
                     above the neckline: long, target the neckline + the head's depth,
                     stop under the right shoulder
  head & shoulders top (hs_top): the mirror (leg 1 short, leg 2 long, leg 3 short).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

K = 3
WINDOW = 10
MAX_LEN = 120


def atr(h, l, c, n=14):
    pc = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def _cross(a, b):
    out = np.zeros(len(a), bool)
    out[1:] = (a[1:] > b[1:]) & (a[:-1] <= b[:-1])
    return out


def turns(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    r7, r14, k, d = (df[c].to_numpy(float) for c in ("rsi7", "rsi14", "stoch_k", "stoch_d"))
    return _cross(r7, r14) | _cross(k, d), _cross(r14, r7) | _cross(d, k)


def _pivots(h, l, k=K):
    n = len(h)
    ph = np.zeros(n, bool)
    pl = np.zeros(n, bool)
    for j in range(k, n - k):
        ph[j] = h[j] == h[j - k:j + k + 1].max()
        pl[j] = l[j] == l[j - k:j + k + 1].min()
    return ph, pl


def _bull_setups(h, l, c, a, up, dn, kind_prefix: str, sign: int) -> list[dict]:
    """Bullish-shaped setups on (h, l, c); sign = -1 means the arrays are mirrored
    (prices negated) so the trades are really shorts / longs reversed."""
    n = len(c)
    ph, pl = _pivots(h, l)
    lows = np.where(pl)[0]
    highs = np.where(ph)[0]
    out = []
    for j1 in lows:
        # first confirmed swing high after the low, with no lower low in between
        cand = highs[(highs > j1) & (highs <= j1 + 60)]
        j2 = None
        for jh in cand:
            if l[j1:jh + 1].min() < l[j1]:
                break
            if h[jh] - l[j1] >= 1.0 * a[jh]:
                j2 = jh
                break
        if j2 is None:
            continue
        start = j2 + K                                 # the high is known from here
        if start >= n:
            continue
        move = h[j2] - l[j1]
        # ---------------- higher low (needs a 1.5 ATR bounce)
        if move >= 1.5 * a[j2]:
            m, mb = np.inf, None
            for e in range(j2 + 1, min(n, j2 + 60)):
                if l[e] < m:
                    m, mb = l[e], e
                if m < l[j1] or h[e] > h[j2]:
                    break                              # broke L1, or went to new highs without a retest
                if e < start or m > l[j1] + 0.6 * move or e - mb > WINDOW:
                    continue
                if up[e]:
                    out.append({"kind": "higher_low" if sign > 0 else "lower_high", "leg": "retest",
                                "i": e, "entry": c[e], "target": h[j2], "stop": m - 0.1 * a[e],
                                "refs": [int(j1), int(j2), int(mb)]})
                    break
        # ---------------- head & shoulders legs (left shoulder = j1, neckline = h[j2])
        neck = h[j2]
        kind = "hs_bottom" if sign > 0 else "hs_top"
        head, hb = np.inf, None
        leg1 = leg2 = False
        n2, n2_bar = -np.inf, None            # second neckline high (the bounce from the head)
        frozen = False                        # the right shoulder has started (pullback >= 0.5 ATR from n2)
        rs, rs_bar = np.inf, None
        for e in range(j2 + 1, min(n, j1 + MAX_LEN)):
            if hb is None and h[e] > neck + 0.5 * a[e]:
                break                                       # left the area before any head
            if not frozen and l[e] < head:
                if e - j1 > 40:
                    break                                   # head too far from the left shoulder
                head, hb = l[e], e                          # head (still) forming: a new low resets the bounce
                n2, n2_bar = -np.inf, None
                continue
            if hb is not None and e - hb > 2 * (hb - j1) + 5:
                break                                       # right side far longer than the left: not this pattern
            if hb is None or head > l[j1] - 0.25 * a[e] or e < max(start, hb + 1):
                continue                                    # no head yet (not a lower low), or the neckline not known yet
            if not frozen:
                if h[e] > n2:
                    n2, n2_bar = h[e], e
                if n2 >= neck - 0.25 * a[e] and l[e] < n2 - 0.5 * a[e]:
                    frozen = True                           # pulled back from the neckline: right shoulder starts
                elif n2 > neck + 0.5 * a[e] and c[e] > neck + 0.5 * a[e]:
                    break                                   # straight through the neckline: a V, not a H&S
            # leg 1: the head turns up
            if not leg1 and not frozen and up[e] and e - hb <= WINDOW and c[e] < neck:
                leg1 = True
                out.append({"kind": kind, "leg": "1 head", "i": e, "entry": c[e], "target": neck,
                            "stop": head - 0.1 * a[e], "refs": [int(j1), int(j2), int(hb)]})
            # leg 2: back at the neckline, turns down -> trade the other way, to the left shoulder
            if not leg2 and n2 >= neck - 0.25 * a[e] and dn[e] and neck - 0.75 * a[e] <= c[e] <= neck + 0.25 * a[e]:
                leg2 = True
                out.append({"kind": kind, "leg": "2 to shoulder", "i": e, "entry": c[e], "target": l[j1],
                            "stop": n2 + 0.25 * a[e], "reverse": True,
                            "refs": [int(j1), int(j2), int(hb), int(n2_bar)]})
            if frozen:
                neckline = max(neck, n2)
                level_ok = rs_bar is not None and abs(rs - l[j1]) <= 0.5 * (neckline - head)   # shoulders roughly level
                if c[e] > neckline and c[e - 1] <= neckline and level_ok:
                    out.append({"kind": kind, "leg": "3 breakout", "i": e, "entry": c[e],
                                "target": neckline + (neckline - head), "stop": rs - 0.1 * a[e],
                                "refs": [int(j1), int(j2), int(hb), int(n2_bar), int(rs_bar)]})
                    break
                if l[e] < rs:
                    rs, rs_bar = l[e], e
                if rs < head + 0.25 * a[e]:
                    break                                   # right shoulder fell to the head: failed
    return out


def find(df: pd.DataFrame) -> list[dict]:
    """All setups in a candle frame with indicators (scan.compute_indicators)."""
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    a = atr(h, l, c)
    up, dn = turns(df)
    res = []
    for s in _bull_setups(h, l, c, a, up, dn, "", 1):
        s["direction"] = "short" if s.get("reverse") else "long"
        res.append(s)
    for s in _bull_setups(-l, -h, -c, a, dn, up, "", -1):     # mirrored: tops / lower highs
        s.update(entry=-s["entry"], target=-s["target"], stop=-s["stop"])
        s["direction"] = "long" if s.get("reverse") else "short"
        res.append(s)
    # sane brackets only: the target on the profit side, the stop on the loss side
    res = [s for s in res if ((s["target"] - s["entry"]) * (1 if s["direction"] == "long" else -1) > 0.1 * a[s["i"]]
                              and (s["entry"] - s["stop"]) * (1 if s["direction"] == "long" else -1) > 0)]
    # one setup per (kind, leg, direction, candle): keep the smallest pattern (latest left shoulder)
    best = {}
    for s in res:
        key = (s["kind"], s["leg"], s["direction"], s["i"])
        if key not in best or s["refs"][0] > best[key]["refs"][0]:
            best[key] = s
    res = sorted(best.values(), key=lambda s: s["i"])
    for s in res:
        s["time"] = df.index[s["i"]]
    return res


def simulate(df: pd.DataFrame, i: int, direction: str, entry: float, target: float, stop: float,
             max_bars: int = 30) -> dict:
    """Bracket trade from the close of candle i: target / stop (same candle: stop first) / time."""
    h, l, c, o = (df[k].to_numpy(float) for k in ("high", "low", "close", "open"))
    sgn = 1 if direction == "long" else -1
    n = len(c)
    for j in range(i + 1, min(n, i + 1 + max_bars)):
        hit_stop = (l[j] <= stop) if sgn > 0 else (h[j] >= stop)
        hit_tgt = (h[j] >= target) if sgn > 0 else (l[j] <= target)
        if hit_stop:
            px = min(o[j], stop) if sgn > 0 else max(o[j], stop)
            return {"exit": "stop", "ret": (px / entry - 1) * 100 * sgn, "bars": j - i}
        if hit_tgt:
            px = max(o[j], target) if sgn > 0 else min(o[j], target)
            return {"exit": "target", "ret": (px / entry - 1) * 100 * sgn, "bars": j - i}
    j = min(n - 1, i + max_bars)
    if j <= i:
        return {"exit": "open", "ret": np.nan, "bars": 0}
    return {"exit": "time", "ret": (c[j] / entry - 1) * 100 * sgn, "bars": j - i}
