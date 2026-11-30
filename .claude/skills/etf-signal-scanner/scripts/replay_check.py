#!/usr/bin/env python3
"""Check the back-tests have no look-ahead by replaying history one candle at a time.

The back-tests run each detector once over the whole history (fast). That's only
fair if what it finds at candle t depends on candles up to t alone. This script
proves it: it feeds candles in one at a time -- at step t the detector sees only
candles 0..t, as it would have live -- and compares what it finds with the one-pass run.

  patterns  patterns.detect: every breakout (kind, side, candle, level, target)
  gaps      gaps.nearest_target: the open gap above / below at each daily breakout,
            from the gaps known at that close
  setups    setups.find (higher-low / lower-high retests, H&S legs), with the
            indicators recomputed on the candles so far (--setups; slower)

    python replay_check.py [--tickers SOXX,QQQ] [--tfs 1d,4h] [--setups] [--workers 6]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gaps as gp  # noqa: E402
import patterns as pt  # noqa: E402
import scan  # noqa: E402

START = 40


def _key(e: dict) -> tuple:
    return (e["kind"], e["direction"], int(e["i"]), round(float(e["level"]), 4), round(float(e["target"]), 4),
            int(e["start"]))


def _diff(a: list, b: list) -> tuple[list, list]:
    sa, sb = set(a), set(b)
    return sorted(sa - sb), sorted(sb - sa)


def check(args) -> dict:
    ticker, tf, cfg, with_setups = args
    dc = dict(cfg["data"], source="yfinance", include_prepost=False, history_range={"60m": "729d", "1d": "2200d"})
    t0 = time.time()
    try:
        df = scan.load_bars(ticker, [tf], dc, None)[tf]
    except Exception as exc:
        return {"ticker": ticker, "tf": tf, "error": str(exc)}
    n = len(df)
    res = {"ticker": ticker, "tf": tf, "candles": n}
    # patterns: one pass vs candle by candle
    full = [_key(e) for e in pt.detect(df, start=START)]
    st, rep = {}, []
    for t in range(START, n):
        rep += [_key(e) for e in pt.detect(df.iloc[:t + 1], start=t, state=st)]
    res["patterns"] = len(full)
    res["patterns_only_full"], res["patterns_only_replay"] = _diff(full, rep)
    # gaps: the target at each daily breakout from the full gap list vs the gaps known by then
    if tf == "1d":
        allg = gp.find(df)
        bad = 0
        for k in full:
            i, up = k[2], k[1] == "bull"
            price = float(df["close"].iloc[i])
            a = gp.nearest_target(allg, i, price, "up" if up else "down")
            b = gp.nearest_target(gp.find(df.iloc[:i + 1]), i, price, "up" if up else "down")
            if (a is None) != (b is None) or (a and b and abs(a["level"] - b["level"]) > 1e-9):
                bad += 1
        res["gap_mismatch"] = bad
    if with_setups:
        import setups
        ind = scan.compute_indicators(df, cfg["indicators"])
        sk = lambda s: (s["kind"], s["leg"], s["direction"], int(s["i"]), round(float(s["target"]), 4))
        full_s = [sk(s) for s in setups.find(ind) if s["i"] >= START]    # the replay starts at START
        seen, rep_s = set(), []
        for t in range(START, n):
            part = scan.compute_indicators(df.iloc[:t + 1], cfg["indicators"])
            for s in setups.find(part):
                if s["i"] == t and sk(s) not in seen:      # what's new at this candle
                    seen.add(sk(s))
                    rep_s.append(sk(s))
        res["setups"] = len(full_s)
        res["setups_only_full"], res["setups_only_replay"] = _diff(full_s, rep_s)
    res["secs"] = round(time.time() - t0)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", default="SOXX,QQQ,SPY,XLE")
    ap.add_argument("--tfs", default="1d,4h")
    ap.add_argument("--setups", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    cfg = scan.load_config(scan.DEFAULT_CONFIG)
    jobs = [(t, tf, cfg, a.setups) for t in a.tickers.upper().split(",") for tf in a.tfs.split(",")]
    ok = True
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r in pool.map(check, jobs):
            if "error" in r:
                print(f"{r['ticker']:<6}{r['tf']:<4} error: {r['error']}")
                continue
            line = f"{r['ticker']:<6}{r['tf']:<4}{r['candles']:>6} candles  patterns {r['patterns']:>4}"
            bad = r["patterns_only_full"] or r["patterns_only_replay"]
            line += "  replay: SAME" if not bad else \
                f"  replay: DIFFERENT ({len(r['patterns_only_full'])} only in one pass, " \
                f"{len(r['patterns_only_replay'])} only in replay)"
            if "gap_mismatch" in r:
                line += f"  gap targets: {'SAME' if not r['gap_mismatch'] else str(r['gap_mismatch']) + ' differ'}"
            if "setups" in r:
                sb = r["setups_only_full"] or r["setups_only_replay"]
                line += f"  setups {r['setups']}: " + ("SAME" if not sb else
                                                        f"DIFFERENT ({len(r['setups_only_full'])} / {len(r['setups_only_replay'])})")
                bad = bad or sb
            print(line + f"  ({r['secs']}s)", flush=True)
            for name in ("patterns_only_full", "patterns_only_replay", "setups_only_full", "setups_only_replay"):
                for k in r.get(name, [])[:5]:
                    print(f"      {name}: {k}")
            ok = ok and not bad and not r.get("gap_mismatch")
    print("No look-ahead found." if ok else "Look-ahead found: the one-pass back-test sees something the replay doesn't.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
