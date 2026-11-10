#!/usr/bin/env python3
"""Which alerts have an edge: the back-test verdict for every pattern, setup and gap alert.

The scanner tags each pattern / setup / gap alert EDGE or NO EDGE from the table
this builds (backtest_edges.json in the skill folder). It's computed from the
back-tests' own event files in logs/, and each back-test rebuilds it when it
finishes, so re-running one refreshes the flags. By hand:

    python edges.py            # rebuild backtest_edges.json from logs/ and print it

All moves are on the underlying, in the alert's direction, without costs, and
judged as they'd have been live (see replay_check.py).

  patterns  backtest_patterns.py Part 1: the move 5 candles after the breakout close
            vs an average candle on that timeframe.
            EDGE  = 50+ breakouts, beats the average candle by 0.15+ points, moves
                    0.15%+ itself, and beats the average by 0.10+ points in each half
                    of the test period (it held up, not one lucky stretch)
            WORSE = trails the average candle by 0.15+ points (no edge; price more
                    often went the other way)
  setups    backtest_structures.py Part A: the bracket trade's average result vs a
            random entry with the same target / stop distances. Same rule.
  gaps      backtest_gaps.py: the share reaching the level within 20 candles vs a
            random entry aiming the same % away (G1 a new gap filling, G2 a breakout
            reaching the nearest gap, G3 a falling day reaching the gap below by
            weekly RSI). EDGE = 50+ cases and 10+ points apart, either way (more or
            less likely), and the same way round in each half when the file has dates.
  weekly    backtest_structures.py Part B: the next 3 weeks (WEEK_HORIZON) after a weekly
            channel / wedge close vs all weeks. EDGE = 50+ weeks, 0.5+ points apart (0.25+ in each half), the
            same way round in each half, and the move itself that way (up for
            better, down for worse).
  method    backtest_patterns.py Part 2: daily long method trades with a bullish
            breakout in the week before the entry vs without. Flagged when it's
            worse (or better) in every variant tested.
Fewer than 50 cases: "too few to tell" (no edge).

On top of those rules, EDGE (and WORSE) must be clear of luck: the gap to the
comparison has to be 2+ standard errors (Z_EDGE) over 20+ separate events
(MIN_EVENTS), counting alerts that fire close
together as ONE event -- 30 ETFs breaking out in the same sell-off are one
observation, not 30. Events are grouped by day, week or month, whichever covers
the outcome window (CLUSTERS). A rule that passes the averages but not this is
WEAK: shown as "WEAK EDGE", never posted as EDGE.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SKILL_DIR = Path(__file__).resolve().parent.parent
LOGS = SKILL_DIR / "logs"
EDGES_FILE = SKILL_DIR / "backtest_edges.json"

MIN_N = 50
MOVE_EDGE, MOVE_MIN, HALF_EDGE = 0.15, 0.15, 0.10      # points (pattern / setup moves)
PROB_EDGE, PROB_HALF = 0.10, 0.05                      # share reaching a level (gaps)
WEEK_HORIZON = 3                                       # weekly outlook: the next 3 weeks
WEEK_EDGE, WEEK_HALF = 0.5, 0.25                       # points over WEEK_HORIZON weeks (2.0 / 1.0 at 13)

Z_EDGE = 2.0                                           # standard errors clear of the comparison
MIN_EVENTS = 20                                        # separate events (clusters) needed for EDGE / WORSE
# how far apart two events must be to count as separate, by what the outcome window covers
CLUSTERS = {"patterns": {"1h": "D", "2h": "D", "4h": "W", "1d": "W"},       # 5 candles
            "setups": {"1h": "W", "2h": "W", "4h": "M", "1d": "M"},         # up to 30 candles
            "gaps": "M", "gap_targets": "M", "weekly_rsi_gap": "M",          # 20 candles / days
            "weekly": "M"}                                                   # 3 weeks

G1_SIZES = ((0.5, 1, "0.5-1%"), (1, 2, "1-2%"), (2, 99, "> 2%"))
G3_BUCKETS = ((0, 30, "< 30"), (30, 40, "30-40"), (40, 50, "40-50"), (50, 101, ">= 50"))
WEEKLY_GROUPS = (
    ("below the channel (up channel)", lambda w: (w.ch_where < 0) & (w.ch_slope == "up")),
    ("channel bottom quarter (up channel)", lambda w: (w.ch_where >= 0) & (w.ch_where < 0.25) & (w.ch_slope == "up")),
    ("channel middle (up channel)", lambda w: (w.ch_where >= 0.25) & (w.ch_where < 0.75) & (w.ch_slope == "up")),
    ("channel top quarter (up channel)", lambda w: (w.ch_where >= 0.75) & (w.ch_where < 1) & (w.ch_slope == "up")),
    ("above the channel (up channel)", lambda w: (w.ch_where >= 1) & (w.ch_slope == "up")),
    ("below the channel (down channel)", lambda w: (w.ch_where < 0) & (w.ch_slope == "down")),
    ("channel bottom quarter (down channel)", lambda w: (w.ch_where >= 0) & (w.ch_where < 0.25) & (w.ch_slope == "down")),
    ("channel middle (down channel)", lambda w: (w.ch_where >= 0.25) & (w.ch_where < 0.75) & (w.ch_slope == "down")),
    ("channel top quarter (down channel)", lambda w: (w.ch_where >= 0.75) & (w.ch_where < 1) & (w.ch_slope == "down")),
    ("above the channel (down channel)", lambda w: (w.ch_where >= 1) & (w.ch_slope == "down")),
    ("in a rising wedge", lambda w: (w.wedge == "rising_wedge") & (w.wedge_where >= 0) & (w.wedge_where <= 1)),
    ("broke below a rising wedge", lambda w: (w.wedge == "rising_wedge") & (w.wedge_where < 0)),
    ("in a falling wedge", lambda w: (w.wedge == "falling_wedge") & (w.wedge_where >= 0) & (w.wedge_where <= 1)),
    ("broke above a falling wedge", lambda w: (w.wedge == "falling_wedge") & (w.wedge_where > 1)),
)


def weekly_group(ch_where, ch_slope, wedge, wedge_where) -> list[str]:
    """The Part B groups a week falls in (a channel position and / or a wedge one)."""
    row = pd.DataFrame([{"ch_where": np.nan if ch_where is None else ch_where, "ch_slope": ch_slope or "",
                         "wedge": wedge or "", "wedge_where": np.nan if wedge_where is None else wedge_where}])
    return [name for name, m in WEEKLY_GROUPS if bool(m(row).iloc[0])]


def g1_size(size_pct: float) -> str | None:
    return next((name for lo, hi, name in G1_SIZES if lo <= size_pct < hi), None)


def g3_bucket(w_rsi: float) -> str | None:
    return next((name for lo, hi, name in G3_BUCKETS if lo <= w_rsi < hi), None)


# ---------------------------------------------------------------- the rules
def _halves(g: pd.DataFrame, col: str = "time") -> tuple[pd.DataFrame, pd.DataFrame] | None:
    if col not in g or g[col].isna().all():
        return None
    t = pd.to_datetime(g[col], utc=True)
    mid = t.min() + (t.max() - t.min()) / 2
    return g[t < mid], g[t >= mid]


def rate_move(n: int, ret: float, base: float, halves: tuple[float, float] | None) -> str:
    """Patterns and setups: an average move vs a baseline (both signed in the alert's direction)."""
    if n < MIN_N or not np.isfinite(ret):
        return "few"
    diff = ret - base
    if diff >= MOVE_EDGE and ret >= MOVE_MIN and halves is not None and min(halves) >= HALF_EDGE:
        return "edge"
    if diff <= -MOVE_EDGE:
        return "worse"
    return "none"


def rate_prob(n: int, hit: float, rand: float, halves: tuple[float, float] | None) -> str:
    """Gaps: share reaching a level vs random. 'edge' carries no direction; see 'more'."""
    if n < MIN_N or not (np.isfinite(hit) and np.isfinite(rand)):
        return "few"
    diff = hit - rand
    if abs(diff) < PROB_EDGE:
        return "none"
    if halves is not None and not all(h * np.sign(diff) >= PROB_HALF for h in halves):
        return "none"
    return "edge"


def rate_week(n: int, fwd: float, base: float, halves: tuple[float, float] | None) -> str:
    if n < MIN_N or not np.isfinite(fwd):
        return "few"
    diff = fwd - base
    if abs(diff) < WEEK_EDGE or (halves is not None and not all(h * np.sign(diff) >= WEEK_HALF for h in halves)):
        return "none"
    if (diff > 0 and fwd > 0) or (diff < 0 and fwd < 0):
        return "edge"
    return "none"            # weaker than average but still up (or stronger but still down)


def clustered(x, when, by: str) -> tuple[float, float | None, int]:
    """(mean, standard error, separate events) of `x`, with every event in the same day / week /
    month (`by` = D / W / M) counted as one cluster."""
    x = pd.Series(np.asarray(x, dtype=float))
    t = pd.to_datetime(pd.Series(np.asarray(when)), utc=True, errors="coerce")
    ok = x.notna() & t.notna()
    x, t = x[ok], t[ok]
    if len(x) < 2:
        return (float(x.mean()) if len(x) else np.nan), None, len(x)
    key = t.dt.tz_localize(None).dt.to_period(by)
    mean = float(x.mean())
    sums = (x - mean).groupby(key.to_numpy()).sum()
    g = len(sums)
    if g < 2:
        return mean, None, g
    return mean, float(np.sqrt(g / (g - 1) * float((sums ** 2).sum())) / len(x)), g


def zscore(x, when, by: str) -> tuple[float | None, int]:
    """(z, separate events): the mean of `x` in standard errors from zero (see clustered)."""
    mean, se, g = clustered(x, when, by)
    return (mean / se if se else None), g


def tighten(verdict: str, z: float | None, sign: float = 1.0, events: int = 0) -> str:
    """EDGE -> WEAK and WORSE -> NONE unless the gap is Z_EDGE standard errors clear, the right way
    round, over MIN_EVENTS or more separate events."""
    clear = z is not None and events >= MIN_EVENTS
    if verdict == "edge" and not (clear and z * sign >= Z_EDGE):
        return "weak"
    if verdict == "worse" and not (clear and z <= -Z_EDGE):
        return "none"
    return verdict


def _r(v, nd=3):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


# ---------------------------------------------------------------- building the table
def _patterns(out: dict) -> None:
    ev_f, base_f = LOGS / "backtest_patterns" / "pattern_events.csv", LOGS / "backtest_patterns" / "pattern_base.csv"
    if not (ev_f.exists() and base_f.exists()):
        out["missing"].append("patterns (run backtest_patterns.py)")
        return
    ev, base = pd.read_csv(ev_f), pd.read_csv(base_f)
    for (tf, kind, d), g in ev.groupby(["tf", "kind", "direction"]):
        b = base[(base.tf == tf) & (base.direction == d)]
        b5 = float(np.average(b.ret5, weights=b.n)) if len(b) and b.n.sum() else np.nan
        g = g.dropna(subset=["ret5"])
        hv = _halves(g)
        halves = None if hv is None or not all(len(x) for x in hv) else tuple(float(x.ret5.mean()) - b5 for x in hv)
        ret5 = float(g.ret5.mean()) if len(g) else np.nan
        z, ev_n = zscore(g.ret5 - b5, g.time, CLUSTERS["patterns"].get(tf, "W")) if len(g) else (None, 0)
        out["patterns"][f"{tf}|{kind}|{d}"] = {
            "n": int(len(g)), "ret5": _r(ret5), "base5": _r(b5), "ret10": _r(g.ret10.mean()),
            "win5": _r((g.ret5 > 0).mean()), "failed": _r(g.failed.dropna().astype(float).mean()),
            "target": _r(g.target.dropna().astype(float).mean()),
            "half1": _r(None if hv is None else hv[0].ret5.mean()), "half2": _r(None if hv is None else hv[1].ret5.mean()),
            "z": _r(z, 2), "events": ev_n,
            "verdict": tighten(rate_move(len(g), ret5, b5, halves), z, events=ev_n)}


def _setups(out: dict) -> None:
    f = LOGS / "backtest_structures" / "setup_trades.csv"
    if not f.exists():
        out["missing"].append("setups (run backtest_structures.py)")
        return
    tr = pd.read_csv(f).dropna(subset=["ret"])
    for (tf, kind, leg, d), g in tr.groupby(["tf", "kind", "leg", "direction"]):
        hv = _halves(g)
        halves = None if hv is None or not all(len(x) for x in hv) else \
            tuple(float(x.ret.mean() - x.rand_ret.mean()) for x in hv)
        ret, rnd = float(g.ret.mean()), float(g.rand_ret.mean())
        z, ev_n = zscore(g.ret - g.rand_ret, g.time, CLUSTERS["setups"].get(tf, "M"))
        out["setups"][f"{tf}|{kind}|{leg}|{d}"] = {
            "n": int(len(g)), "avg": _r(ret), "random": _r(rnd), "target": _r((g.exit == "target").mean()),
            "stop": _r((g.exit == "stop").mean()),
            "half1": _r(None if hv is None else hv[0].ret.mean()), "half2": _r(None if hv is None else hv[1].ret.mean()),
            "edge1": _r(None if halves is None else halves[0]), "edge2": _r(None if halves is None else halves[1]),
            "z": _r(z, 2), "events": ev_n,
            "verdict": tighten(rate_move(len(g), ret, rnd, halves), z, events=ev_n)}


def _prob_entry(g: pd.DataFrame, hit: str, rand: str, by: str = "M") -> dict:
    hv = _halves(g)
    halves = None if hv is None or not all(len(x) for x in hv) else \
        tuple(float(x[hit].mean() - x[rand].mean()) for x in hv)
    h, r = float(g[hit].mean()), float(g[rand].mean())
    z, ev_n = zscore(g[hit].astype(float) - g[rand].astype(float), g["time"], by) if "time" in g else (None, 0)
    return {"n": int(len(g)), "hit": _r(h), "random": _r(r), "dated": hv is not None, "z": _r(z, 2), "events": ev_n,
            "verdict": tighten(rate_prob(len(g), h, r, halves), z, 1.0 if h >= r else -1.0, ev_n), "more": bool(h > r)}


def _gaps(out: dict) -> None:
    d = LOGS / "backtest_gaps"
    if not (d / "gaps.csv").exists():
        out["missing"].append("gaps (run backtest_gaps.py)")
        return
    g1 = pd.read_csv(d / "gaps.csv")
    for gdir in ("up", "down"):
        for lo, hi, name in G1_SIZES:
            g = g1[(g1.dir == gdir) & (g1["size"] >= lo) & (g1["size"] < hi)]
            if len(g):
                out["gaps"][f"{gdir}|{name}"] = {**_prob_entry(g, "fill20", "rand20"), "fill5": _r(g.fill5.mean()),
                                                 "fill60": _r(g.fill60.mean()), "dist": _r(g.dist.median(), 2)}
    g2 = pd.read_csv(d / "breakouts_to_gaps.csv")
    for (tf, kind, dr), g in g2.groupby(["tf", "kind", "direction"]):
        out["gap_targets"][f"{tf}|{kind}|{dr}"] = {**_prob_entry(g, "gap20", "rand20"), "dist": _r(g.dist.median(), 2)}
    g3 = pd.read_csv(d / "falling_days.csv")
    for lo, hi, name in G3_BUCKETS:
        g = g3[(g3.w_rsi14 >= lo) & (g3.w_rsi14 < hi)]
        if len(g):
            out["weekly_rsi_gap"][name] = {**_prob_entry(g, "meet20", "rand20"), "dist": _r(g.dist_top.median(), 2)}


def _weekly(out: dict) -> None:
    f = LOGS / "backtest_structures" / "weekly_structures.csv"
    if not f.exists():
        out["missing"].append("weekly structures (run backtest_structures.py)")
        return
    w = pd.read_csv(f)
    col = f"fwd{WEEK_HORIZON}"
    if col not in w:
        out["missing"].append(f"weekly {WEEK_HORIZON}-week moves (re-run backtest_structures.py)")
        return
    w = w.dropna(subset=[col])
    w["fwd"] = w[col]
    w["week"] = pd.to_datetime(w["week"], utc=True)
    all_ = float(w.fwd.mean())
    out["weekly"]["all weeks"] = {"n": int(len(w)), "weeks": WEEK_HORIZON, "fwd": _r(all_), "up": _r((w.fwd > 0).mean()),
                                  "verdict": "none"}
    hv_all = _halves(w, "week")
    for name, m in WEEKLY_GROUPS:
        g = w[m(w)]
        if not len(g):
            continue
        hv = None
        if hv_all is not None:
            mid = w.week.min() + (w.week.max() - w.week.min()) / 2
            a, b = g[g.week < mid], g[g.week >= mid]
            wa, wb = w[w.week < mid], w[w.week >= mid]
            hv = (float(a.fwd.mean() - wa.fwd.mean()), float(b.fwd.mean() - wb.fwd.mean())) if len(a) and len(b) else None
        fwd = float(g.fwd.mean())
        z, ev_n = zscore(g.fwd - all_, g.week, CLUSTERS["weekly"])
        out["weekly"][name] = {"n": int(len(g)), "weeks": WEEK_HORIZON, "fwd": _r(fwd), "up": _r((g.fwd > 0).mean()),
                               "z": _r(z, 2), "events": ev_n,
                               "half1": _r(hv[0]) if hv else None, "half2": _r(hv[1]) if hv else None,
                               "verdict": tighten(rate_week(len(g), fwd, all_, hv), z, 1.0 if fwd >= all_ else -1.0, ev_n)}


def _signals(out: dict) -> None:
    """The scanner's own WATCH / SIGNAL alerts (backtest_signals.py): the move 5 candles later vs any
    candle on that timeframe, by RSI rule (lead / all), timeframe, direction and level."""
    d = LOGS / "backtest_signals"
    if not (d / "signal_events.csv").exists():
        out["missing"].append("signals (run backtest_signals.py)")
        return
    ev, base = pd.read_csv(d / "signal_events.csv"), pd.read_csv(d / "baseline.csv")
    for (mode, tf, dr, level), g in ev.groupby(["mode", "tf", "direction", "level"]):
        b = base[(base.tf == tf) & (base.direction == dr)]
        b5 = float(np.average(b.ret5, weights=b.candles)) if len(b) and b.candles.sum() else np.nan
        g = g.dropna(subset=["ret5"])
        hv = _halves(g)
        halves = None if hv is None or not all(len(x) for x in hv) else tuple(float(x.ret5.mean()) - b5 for x in hv)
        ret5 = float(g.ret5.mean()) if len(g) else np.nan
        z, ev_n = zscore(g.ret5 - b5, g.time, CLUSTERS["patterns"].get(tf, "W")) if len(g) else (None, 0)
        out["signals"][f"{mode}|{tf}|{dr}|{level}"] = {
            "n": int(len(g)), "ret5": _r(ret5), "base5": _r(b5), "win5": _r((g.ret5 > 0).mean()) if len(g) else None,
            "z": _r(z, 2), "events": ev_n, "verdict": tighten(rate_move(len(g), ret5, b5, halves), z, events=ev_n)}


def _method_overall(out: dict) -> None:
    """The daily long method itself (the variant the scanner runs: full bias, 4h-confirmed entry, held
    until the daily MACD turns back) vs simply holding the ETF for the same number of days."""
    tr_f, base_f = LOGS / "backtest_exits" / "trades.csv", LOGS / "backtest_signals" / "baseline.csv"
    if not (tr_f.exists() and base_f.exists()):
        return
    tr, base = pd.read_csv(tr_f), pd.read_csv(base_f)
    g = tr[(tr.side == "long") & (tr.bias == "full") & (tr.entry == "4h-conf") & (tr.exit == "macd-back")]
    b = base[(base.tf == "1d") & (base.direction == "bull")]
    if len(g) < 5 or not len(b):
        return
    drift = float(np.average(b.ret10, weights=b.candles)) / 10          # % per trading day, any day
    hold = g.days * 5 / 7                                               # calendar -> trading days
    excess = g.ret - hold * drift
    z, ev_n = zscore(excess, g.entry_time, "M")
    clear = z is not None and ev_n >= MIN_EVENTS and z >= Z_EDGE
    out["method"]["overall"] = {
        "n": int(len(g)), "avg": _r(g.ret.mean()), "win": _r((g.ret > 0).mean()), "days": _r(g.days.mean(), 1),
        "hold_avg": _r((hold * drift).mean()), "excess": _r(excess.mean()), "z": _r(z, 2), "events": ev_n,
        "verdict": "few" if len(g) < MIN_N else "edge" if clear and excess.mean() > 0 else
                   "weak" if excess.mean() > 0 and g.ret.mean() > 0 else "none"}


def _method(out: dict) -> None:
    ev_f, tr_f = LOGS / "backtest_patterns" / "pattern_events.csv", LOGS / "backtest_exits" / "trades.csv"
    if not (ev_f.exists() and tr_f.exists()):
        out["missing"].append("daily method + patterns (run backtest_exits.py, then backtest_patterns.py)")
        return
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import backtest_patterns as bp
    tr = bp.tag_trades(pd.read_csv(ev_f), tr_f)
    rows, worse, better = {}, 0, 0
    for (bias, entry, ex), g in tr.groupby(["bias", "entry", "exit"]):
        if entry == "open":
            g = g[g.intraday_period]
        a, b = g[g.bull_pat], g[~g.bull_pat]
        if len(a) < 5 or len(b) < 5:
            continue
        ma, sa, ga = clustered(a.ret, a.entry_time, "M")
        mb, sb, gb = clustered(b.ret, b.entry_time, "M")
        z = (ma - mb) / np.sqrt(sa ** 2 + sb ** 2) if sa and sb else None
        rows[f"{bias}|{entry}|{ex}"] = {"with": int(len(a)), "with_win": _r((a.ret > 0).mean()), "with_avg": _r(a.ret.mean()),
                                        "without": int(len(b)), "without_win": _r((b.ret > 0).mean()),
                                        "without_avg": _r(b.ret.mean()), "z": _r(z, 2), "events": int(min(ga, gb))}
        worse += a.ret.mean() < b.ret.mean()
        better += a.ret.mean() > b.ret.mean()
    verdict = "worse" if rows and worse == len(rows) else ("edge" if rows and better == len(rows) else "none")
    # clear of luck? judged on the variant with the most trades (the variants share trades, so
    # "worse in all 12" is one finding, not twelve)
    big = max(rows.values(), key=lambda r: r["with"] + r["without"]) if rows else None
    clear = bool(big and big["z"] is not None and big["events"] >= MIN_EVENTS and abs(big["z"]) >= Z_EDGE)
    out["method"]["bullish pattern before entry"] = {"variants": rows, "worse_in": int(worse), "of": len(rows),
                                                      "z": big["z"] if big else None, "clear": clear,
                                                      "verdict": verdict}


def build(path: Path | None = None) -> dict:
    out = {"built": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "rules": "see the docstring of scripts/edges.py",
           "patterns": {}, "setups": {}, "gaps": {}, "gap_targets": {}, "weekly_rsi_gap": {}, "weekly": {},
           "signals": {}, "method": {}, "missing": []}
    for part in (_patterns, _setups, _gaps, _weekly, _signals, _method, _method_overall):
        try:
            part(out)
        except Exception as exc:                       # one broken file mustn't lose the rest
            out["missing"].append(f"{part.__name__[1:]}: {type(exc).__name__}: {exc}")
    path = path or EDGES_FILE
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(out, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    _CACHE.clear()
    return out


def rebuild_quietly() -> None:
    """For the back-tests: refresh the table, never fail the back-test over it."""
    try:
        t = build()
        n = sum(len(t[k]) for k in ("patterns", "setups", "gaps", "gap_targets", "weekly_rsi_gap", "weekly"))
        print(f"Edge table rebuilt: {EDGES_FILE.name} ({n} groups"
              + (f"; missing: {', '.join(t['missing'])}" if t["missing"] else "") + ")", flush=True)
    except Exception as exc:
        print(f"Edge table not rebuilt: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- reading it (the scanner)
_CACHE: dict = {}


def load(path: Path | None = None) -> dict:
    path = path or EDGES_FILE
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {}
    if _CACHE.get("mtime") != mtime:
        try:
            _CACHE.update(mtime=mtime, data=json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            return {}
    return _CACHE["data"]


def get(section: str, key: str) -> dict | None:
    return (load().get(section) or {}).get(key)


def is_edge(entry: dict | None) -> bool:
    return bool(entry) and entry.get("verdict") == "edge"


def main(argv=None) -> int:
    t = build()
    for sec in ("patterns", "setups", "gaps", "gap_targets", "weekly_rsi_gap", "weekly"):
        rows = t[sec]
        edge = [k for k, v in rows.items() if v["verdict"] == "edge"]
        worse = [k for k, v in rows.items() if v["verdict"] == "worse"]
        weak = [k for k, v in rows.items() if v["verdict"] == "weak"]
        print(f"{sec}: {len(rows)} groups, EDGE: {', '.join(edge) or 'none'}"
              + (f"; WEAK: {', '.join(weak)}" if weak else "")
              + (f"; worse than average: {', '.join(worse)}" if worse else ""))
    sig = t.get("signals") or {}
    print(f"signals: {len(sig)} groups, EDGE: {', '.join(k for k, v in sig.items() if v['verdict'] == 'edge') or 'none'}"
          f"; WEAK: {', '.join(k for k, v in sig.items() if v['verdict'] == 'weak') or 'none'}")
    o = t["method"].get("overall")
    if o:
        print(f"method overall: {o['verdict']} ({o['n']} trades, {o['avg']:+.2f}% avg vs {o['hold_avg']:+.2f}% just holding, "
              f"z {o['z']} over {o['events']} events)")
    m = t["method"].get("bullish pattern before entry")
    if m:
        print(f"method: bullish pattern before entry -> {m['verdict']} (worse in {m['worse_in']} of {m['of']} variants)")
    if t["missing"]:
        print("missing: " + "; ".join(t["missing"]))
    print(f"wrote {EDGES_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
