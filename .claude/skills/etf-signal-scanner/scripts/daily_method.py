"""Daily long method: daily setup -> 4h/1h-confirmed entry -> hold until the
daily MACD turns back (with a take-profit note when the daily turns down from
overbought).

Back-tested in backtest_exits.py / backtest_method.py (30 ETFs, 2022-2026):
the full daily rule entered when the 4h confirms won 45% of trades, averaging
+1.77% on the underlying held until the MACD turned back (83 trades, Dec 2023 -
Nov 2026); the move peaked at +6.6% on average. Screening, not advice.

Each scan, per ETF (finished candles only):
  1. setup     on the last finished daily candle: MACD about to cross up (or
               just crossed), RSI 7 crossed above RSI 14 and StochRSI K crossed
               above D in the last 3 days (both still above), and RSI / StochRSI
               oversold in the last 3 days -> "Daily long setup"
  2. confirm   within `confirm_days` trading days: a finished 4h candle where
               StochRSI K crosses above D while the last finished 1h has RSI 7
               above RSI 14 -> "Entry confirmed" at that 4h close
               (no confirmation in time: the setup expires quietly)
  3. note      once, after the daily RSI 7 reached 70 or StochRSI K 80 since the
               entry, a daily K crossing below D -> "Consider taking profit"
  4. exit      the daily MACD crosses back down -> "Exit"; or it never crossed up
               within `fail_days` -> "Setup failed"; or `max_days` -> "Time exit"
State lives in state/daily_method.json.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

SKILL_DIR = Path(__file__).resolve().parent.parent
STORE_FILE = SKILL_DIR / "state" / "daily_method.json"
LOOKBACK = 3            # days for the RSI / StochRSI crossovers and oversold reading


def settings(cfg: dict) -> dict:
    m = cfg.get("daily_method") or {}
    return {"enabled": bool(m.get("enabled", True)), "confirm_days": int(m.get("confirm_days", 3)),
            "fail_days": int(m.get("fail_days", 5)), "max_days": int(m.get("max_days", 40)),
            "take_profit_note": bool(m.get("take_profit_note", True)), "charts": bool(m.get("charts", True))}


# ---------------------------------------------------------------- the daily rule
def daily_bias(d: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per daily candle (known at its close): long / short flags in three strengths
    (macd only, + crossovers, + oversold/overbought = 'full')."""
    import scan
    rules = cfg["rules"]
    hist = d["macd_hist"]
    up = np.zeros(len(d), bool)
    dn = np.zeros(len(d), bool)
    for i in range(12, len(d)):
        h = hist.iloc[i - 12:i + 1]
        up[i] = scan.macd_cross_state(h, "bull", rules["macd"])["met"]
        dn[i] = scan.macd_cross_state(h, "bear", rules["macd"])["met"]
    r7, r14, k, dd = d["rsi7"], d["rsi14"], d["stoch_k"], d["stoch_d"]
    recent = lambda m: m.fillna(False).astype(int).rolling(LOOKBACK, min_periods=1).max().astype(bool)
    rsi_x_up = recent((r7 > r14) & (r7.shift() <= r14.shift())) & (r7 > r14)
    rsi_x_dn = recent((r7 < r14) & (r7.shift() >= r14.shift())) & (r7 < r14)
    st_x_up = recent((k > dd) & (k.shift() <= dd.shift())) & (k > dd)
    st_x_dn = recent((k < dd) & (k.shift() >= dd.shift())) & (k < dd)
    lens = [int(x) for x in cfg["indicators"]["rsi"]["lengths"]]
    s = rules["stochrsi"]
    os_ = recent(pd.Series(scan.rsi_extreme({n: d[f"rsi{n}"] for n in lens}, True, rules["rsi"]), index=d.index)) & \
        recent((k < float(s["oversold"])) & (dd < float(s["oversold"])))
    ob_ = recent(pd.Series(scan.rsi_extreme({n: d[f"rsi{n}"] for n in lens}, False, rules["rsi"]), index=d.index)) & \
        recent((k > float(s["overbought"])) & (dd > float(s["overbought"])))
    out = pd.DataFrame(index=d.index)
    out["long_macd"], out["short_macd"] = up, dn
    out["long_cross"] = up & rsi_x_up.to_numpy() & st_x_up.to_numpy()
    out["short_cross"] = dn & rsi_x_dn.to_numpy() & st_x_dn.to_numpy()
    out["long_full"] = out["long_cross"] & os_.to_numpy()
    out["short_full"] = out["short_cross"] & ob_.to_numpy()
    return out


# ---------------------------------------------------------------- state
def load(path: Path | None = None) -> dict:
    try:
        data = json.loads((path or STORE_FILE).read_text())
        return {"active": dict(data.get("active") or {}), "history": list(data.get("history") or [])}
    except (OSError, json.JSONDecodeError, AttributeError):
        return {"active": {}, "history": []}


def save(store: dict, path: Path | None = None) -> None:
    path = path or STORE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    store["history"] = store["history"][-300:]
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(store, indent=1, default=str))
    os.replace(tmp, path)


# ---------------------------------------------------------------- helpers
def finished(df: pd.DataFrame, tf: str, now: dt.datetime, session_close: dt.time) -> pd.DataFrame:
    import scan
    if df is None or df.empty:
        return df
    ends = [scan.bar_end(t, tf, session_close) for t in df.index[-3:]]
    keep = len(df) - sum(1 for e in ends if now < e)
    return df.iloc[:keep]


def _close_time(ts: pd.Timestamp, tf: str, session_close: dt.time) -> pd.Timestamp:
    import scan
    return pd.Timestamp(scan.bar_end(ts, tf, session_close))


def _fmt(v, nd=2) -> str:
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:,.{nd}f}"


DISCLAIMER = "_Daily long method (back-tested, screening only), not financial advice._"


def method_backtest_line() -> str:
    """The method's own track record, with the same EDGE / WEAK EDGE / NO EDGE flag as the patterns:
    its trades against simply holding the ETF for as many days (edges.py, from backtest_exits.py)."""
    import edges
    import pattern_alerts
    s = edges.get("method", "overall")
    if not s:
        return "_Back-test: not available (run backtest_exits.py)._"
    tag = pattern_alerts.verdict_tag(s["verdict"])[1]
    return (f"_Back-test · {tag}: {s['n']} trades entered on the 4h confirmation and held until the daily MACD turned "
            f"back ({s['days']:.0f} days on average): {s['win']:.0%} won, {s['avg']:+.1f}% on average on the underlying, vs "
            f"{s['hold_avg']:+.1f}% for just holding the ETF as long{pattern_alerts.strength(s)}._")


def pattern_warning(patterns_store: dict | None, ticker: str, before, entry: bool) -> list[str]:
    """A flagged line when a bullish daily / 4h breakout came in the week before: in the back-test
    (backtest_patterns.py Part 2) those method trades did worse in every variant tested."""
    if not patterns_store:
        return []
    import edges
    import pattern_alerts
    rec = pattern_alerts.recent_bullish(patterns_store, ticker, pd.Timestamp(before).to_pydatetime())
    if not rec:
        return []
    names = ", ".join(f"{r['tf']} {pattern_alerts.PATTERN_NAMES.get((r['kind'], 'bull'), r['kind'])} "
                      f"{pd.Timestamp(r['known']):%a %b %d}" for r in rec[-3:])
    m = edges.get("method", "bullish pattern before entry") or {}
    v = (m.get("variants") or {}).get("full|4h-conf|macd-back")
    stat = (f" — this method (4h-confirmed, MACD exit): {v['with']} trades, {v['with_win']:.0%} won, "
            f"{v['with_avg']:+.2f}% avg, vs {v['without']} trades, {v['without_win']:.0%}, {v['without_avg']:+.2f}% without; "
            f"worse in {m['worse_in']} of {m['of']} variants") if v else ""
    flag = ("Back-test note (NO EDGE)" if m.get("verdict") != "worse" else
            "Back-test warning (EDGE)" if m.get("clear") else "Back-test warning (WEAK EDGE: could still be luck)")
    return [f":warning: **{flag}:** a bullish breakout came in the week before {'this entry' if entry else 'this setup'} "
            f"({names}). Method trades after one did worse{stat}."]


# ---------------------------------------------------------------- one scan
def update(store: dict, frames: dict, meta: dict, cfg: dict, now: dt.datetime,
           patterns_store: dict | None = None) -> list[dict]:
    """Advance every ETF's state with this scan's candles. Returns notes:
    [{"ticker", "kind", "text", "chart": {timeframe, level} | None}].
    patterns_store: pattern_alerts' state (recent breakouts), for the bullish-breakout warning."""
    import scan
    o = settings(cfg)
    session_close = scan.session_hours(cfg["data"])[1]
    notes = []
    tickers = sorted({t for (t, tf) in frames if tf == "1d"})
    for t in tickers:
        d_all, h4_all, h1_all = frames.get((t, "1d")), frames.get((t, "4h")), frames.get((t, "1h"))
        if d_all is None or len(d_all) < 40:
            continue
        d = finished(d_all, "1d", now, session_close)
        info = meta.get(t, {})
        name, funds = info.get("name", t), info.get("funds", "")
        st = store["active"].get(t)
        last_day = d.index[-1]
        day_key = last_day.strftime("%Y-%m-%d")

        # 1) new setup on the last finished daily candle
        if st is None or st["phase"] == "setup":
            b = daily_bias(d.tail(80), cfg)
            fired = bool(b["long_full"].iloc[-1]) and not bool(b["long_full"].iloc[-2])
            if fired and (st is None or st.get("setup_day") != day_key):
                px = float(d["close"].iloc[-1])
                hist = float(d["macd_hist"].iloc[-1])
                st = store["active"][t] = {"phase": "setup", "setup_day": day_key, "setup_px": px,
                                           "setup_time": str(_close_time(last_day, "1d", session_close))}
                why = "just crossed up" if hist > 0 else "about to cross up"
                notes.append({"ticker": t, "kind": "setup", "chart": {"timeframe": "1d", "level": "DAILY LONG SETUP"},
                              "text": "\n".join([
                                  f":seedling: **Daily long setup: {t}** ({name}) · ${_fmt(px)} (daily close {last_day:%a %b %d})",
                                  f"Daily MACD {why} · RSI 7 crossed above RSI 14 · StochRSI K crossed above D · "
                                  f"oversold in the last {LOOKBACK} days "
                                  f"(RSI {_fmt(float(d['rsi7'].iloc[-1]), 1)}/{_fmt(float(d['rsi14'].iloc[-1]), 1)}, "
                                  f"StochRSI {_fmt(float(d['stoch_k'].iloc[-1]), 1)}/{_fmt(float(d['stoch_d'].iloc[-1]), 1)})",
                                  f"Next: wait for the 4h to confirm (StochRSI K crossing above D, with 1h RSI 7 above 14) "
                                  f"within {o['confirm_days']} trading days.",
                                  *( [f"Leveraged: **{funds}**"] if funds else []),
                                  *pattern_warning(patterns_store, t, now, entry=False),
                                  method_backtest_line(),
                                  DISCLAIMER])})

        # 2) waiting for the 4h + 1h confirmation
        if st is not None and st["phase"] == "setup":
            setup_close = pd.Timestamp(st["setup_time"])
            days_since = int((d.index > pd.Timestamp(st["setup_day"]).tz_localize(d.index.tz)).sum())
            h4 = finished(h4_all, "4h", now, session_close) if h4_all is not None else None
            h1 = finished(h1_all, "1h", now, session_close) if h1_all is not None else None
            confirmed = None
            if h4 is not None and h1 is not None and len(h4) > 2 and len(h1) > 2:
                k4, d4 = h4["stoch_k"].to_numpy(float), h4["stoch_d"].to_numpy(float)
                c4 = [_close_time(x, "4h", session_close) for x in h4.index]
                c1 = [_close_time(x, "1h", session_close) for x in h1.index]
                last_seen = pd.Timestamp(st.get("last_4h") or setup_close)
                for j in range(1, len(h4)):
                    if c4[j] <= last_seen:
                        continue
                    if k4[j] > d4[j] and k4[j - 1] <= d4[j - 1]:
                        k1 = max((i for i, ct in enumerate(c1) if ct <= c4[j]), default=-1)   # last 1h closed by then
                        if k1 >= 0 and h1["rsi7"].iloc[k1] > h1["rsi14"].iloc[k1]:
                            confirmed = (j, c4[j])
                            break
                if c4:
                    st["last_4h"] = str(c4[-1])
            if confirmed:
                j, when = confirmed
                px = float(h4["close"].iloc[j])
                st.update(phase="in_trade", entry_px=px, entry_time=str(when),
                          entry_day=pd.Timestamp(when).strftime("%Y-%m-%d"), tp_posted=False)
                notes.append({"ticker": t, "kind": "confirm", "chart": {"timeframe": "4h", "level": "ENTRY CONFIRMED"},
                              "text": "\n".join([
                                  f":white_check_mark: **Entry confirmed: {t} long** ({name}) · ${_fmt(px)} "
                                  f"(4h close {pd.Timestamp(when):%a %b %d %H:%M} ET)",
                                  f"4h StochRSI K crossed above D ({_fmt(float(k4[j]), 1)}/{_fmt(float(d4[j]), 1)}) · "
                                  f"1h RSI 7 above RSI 14 · daily setup from {pd.Timestamp(st['setup_day']):%a %b %d}",
                                  f"Plan: hold until the daily MACD crosses back down. If the daily MACD hasn't crossed "
                                  f"up within {o['fail_days']} days, the setup failed.",
                                  *( [f"Leveraged: **{funds}**"] if funds else []),
                                  *pattern_warning(patterns_store, t, when, entry=True),
                                  DISCLAIMER])})
            elif days_since >= o["confirm_days"]:
                store["history"].append({**st, "ticker": t, "result": "expired (no 4h confirmation)",
                                         "closed": now.isoformat(timespec="seconds")})
                del store["active"][t]
                st = None

        # 3) in a trade: take-profit note and exits, on finished daily candles since the entry day
        if st is not None and st["phase"] == "in_trade":
            entry_day = pd.Timestamp(st["entry_day"]).tz_localize(d.index.tz)
            seg = d[d.index >= entry_day]
            hist_prev = float(d[d.index < entry_day]["macd_hist"].iloc[-1]) if (d.index < entry_day).any() else 0.0
            crossed = hist_prev > 0
            exit_row, why = None, None
            ob_seen, tp_row = False, None
            for n_day, (ts, row) in enumerate(seg.iterrows(), start=1):
                if not crossed:
                    if row["macd_hist"] > 0:
                        crossed = True
                    elif n_day >= o["fail_days"]:
                        exit_row, why = (ts, row), "fail"
                        break
                elif row["macd_hist"] < 0:
                    exit_row, why = (ts, row), "macd"
                    break
                if n_day >= o["max_days"]:
                    exit_row, why = (ts, row), "time"
                    break
                prev = d.iloc[d.index.get_loc(ts) - 1]
                if ob_seen and tp_row is None and row["stoch_k"] < row["stoch_d"] and prev["stoch_k"] >= prev["stoch_d"]:
                    tp_row = (ts, row)
                ob_seen = ob_seen or row["rsi7"] >= 70 or row["stoch_k"] >= 80
            e = float(st["entry_px"])
            since = d_all[d_all.index >= entry_day]
            peak = (float(since["high"].max()) / e - 1) * 100 if len(since) else 0.0
            if tp_row and not st.get("tp_posted") and o["take_profit_note"] and exit_row is None:
                ts, row = tp_row
                st["tp_posted"] = True
                notes.append({"ticker": t, "kind": "take_profit", "chart": None, "text": "\n".join([
                    f":large_yellow_circle: **{t}: daily turning down from overbought — consider taking profit** · "
                    f"${_fmt(float(row['close']))} ({(float(row['close']) / e - 1) * 100:+.1f}% since entry, "
                    f"peak {peak:+.1f}%)",
                    f"Daily StochRSI K crossed below D ({_fmt(float(row['stoch_k']), 1)}/{_fmt(float(row['stoch_d']), 1)}) "
                    f"after being overbought · daily close {ts:%a %b %d}",
                    "_Back-test: exiting here won more often (48%) but averaged less than holding until the MACD "
                    "turned back (+0.6% vs +0.9%)._", DISCLAIMER])})
            if exit_row:
                ts, row = exit_row
                px = float(row["close"])
                ret = (px / e - 1) * 100
                head = {"macd": f":checkered_flag: **Exit {t} long: daily MACD crossed back down**",
                        "fail": f":x: **{t} setup failed: daily MACD didn't cross up within {o['fail_days']} days — exit**",
                        "time": f":hourglass: **Exit {t} long: {o['max_days']} days held**"}[why]
                notes.append({"ticker": t, "kind": "exit", "chart": None, "text": "\n".join([
                    f"{head} · ${_fmt(px)} (daily close {ts:%a %b %d}) · **{ret:+.1f}%** since entry "
                    f"${_fmt(e)}, peak {peak:+.1f}%, {len(seg[seg.index <= ts])} days",
                    *( [f"Leveraged: {funds}"] if funds else []), DISCLAIMER])})
                store["history"].append({**st, "ticker": t, "result": why, "exit_px": px, "ret": round(ret, 2),
                                         "peak": round(peak, 2), "closed": now.isoformat(timespec="seconds")})
                del store["active"][t]
    return notes
