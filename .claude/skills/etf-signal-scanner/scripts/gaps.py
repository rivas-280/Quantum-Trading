"""Price gaps (daily candles) and whether they've been filled.

A gap up on day i: its low is above the previous day's high; the gap is the
zone [previous high, today's low]. A gap down: today's high below the previous
low; zone [today's high, previous low]. A gap is *filled* once price trades all
the way through the zone again (a gap up: a later low at or below its bottom; a
gap down: a later high at or above its top); *touched* once price enters it.

Unfilled gaps are treated as targets: below price, the top edge of the nearest
unfilled gap up (support); above price, the edge of the nearest unfilled gap
down -- by default its top ("the upper side of the gap") -- as in:
"the channel will continue down to meet the gap ... when it breaks up I expect
it to close the gap above".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_PCT = 0.5          # ignore gaps smaller than this % of price


def find(df: pd.DataFrame, min_pct: float = MIN_PCT) -> list[dict]:
    """Every gap with the day it was filled (or None)."""
    h, l = df["high"].to_numpy(float), df["low"].to_numpy(float)
    n = len(h)
    out = []
    for i in range(1, n):
        if l[i] > h[i - 1] and (l[i] / h[i - 1] - 1) * 100 >= min_pct:
            g = {"i": i, "dir": "up", "bottom": h[i - 1], "top": l[i]}
            later = np.where(l[i + 1:] <= g["bottom"])[0]
            touch = np.where(l[i + 1:] < g["top"])[0]
        elif h[i] < l[i - 1] and (l[i - 1] / h[i] - 1) * 100 >= min_pct:
            g = {"i": i, "dir": "down", "bottom": h[i], "top": l[i - 1]}
            later = np.where(h[i + 1:] >= g["top"])[0]
            touch = np.where(h[i + 1:] > g["bottom"])[0]
        else:
            continue
        g["filled"] = int(i + 1 + later[0]) if len(later) else None
        g["touched"] = int(i + 1 + touch[0]) if len(touch) else None
        g["time"] = df.index[i]
        out.append(g)
    return out


def open_at(gaps: list[dict], i: int) -> list[dict]:
    """Gaps that exist and are still unfilled at the close of candle i."""
    return [g for g in gaps if g["i"] <= i and (g["filled"] is None or g["filled"] > i)]


def nearest_target(gaps: list[dict], i: int, price: float, direction: str, edge: str = "far") -> dict | None:
    """Nearest unfilled gap in `direction` ('up' = above price, 'down' = below) at candle i.
    edge: 'far' = the side you reach last (top of a gap above, bottom of one below);
          'near' = the side you reach first."""
    best = None
    for g in open_at(gaps, i):
        if direction == "up" and g["bottom"] > price:
            lvl = g["top"] if edge == "far" else g["bottom"]
        elif direction == "down" and g["top"] < price:
            lvl = g["bottom"] if edge == "far" else g["top"]
        else:
            continue
        dist = abs(lvl / price - 1)
        if best is None or dist < best["dist"]:
            best = {**g, "level": lvl, "dist": dist}
    return best
