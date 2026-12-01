"""Morning market outlook: four warning signs, scored, plus monthly + weekly detail.

Separate from the intraday scans. Every weekday morning the --loop scanner
posts one message for the broad market (SPY, QQQ, IWM, DIA by default).

Pullback risk = how many of these four warning signs are on (back-checked on
2013-2026 Yahoo data with backtest_outlook.py; each one on its own roughly
doubled the odds of a further 10%+ SPY drop within 3 months):

  trend    2+ of the indexes closed (this month so far) below their 10-month average
  VIX      stress: VIX above VIX3M (inverted), or 20%+ above its 20-day average,
           or at/above 25
  credit   HYG / IEF (junk bonds vs Treasuries) below its 10-week average and
           falling over 4 weeks
  weekly   every index bearish on the weekly: MACD below signal and falling,
           StochRSI K crossing down from >= 80, close below the 20-week MA, or a
           bearish RSI divergence

  0-1 on = LOW, 2 = ELEVATED, 3-4 = HIGH ("potential substantial pullback").
  2013-2026: a 10%+ SPY drop followed within 3 months on 10-14% of LOW days,
  18% of ELEVATED and 28-32% of HIGH days (15% overall).

The monthly RSI / StochRSI / MACD / Bollinger reading is shown for each index
but doesn't raise the risk: in the back-check a monthly overbought market kept
rising more often than not (a strong trend, not a top). The mirror, a monthly
bottom setup (oversold, K crossing up, negative histogram shrinking, at the
lower band) confirmed by the weekly, is reported as bottom WATCH / STRONG.

Candles come from Yahoo Finance (monthly MACD needs years of history).
Screening only, not financial advice.
"""

from __future__ import annotations

import datetime as dt
import math

SETUP_MIN = 3            # of the 4 monthly conditions


def settings(cfg: dict) -> dict:
    o = cfg.get("outlook") or {}
    return {"enabled": bool(o.get("enabled", True)), "time": str(o.get("time", "08:00")),
            "tickers": list(o.get("tickers") or ["SPY", "QQQ", "IWM", "DIA"]),
            "rsi_high": float(o.get("rsi_overbought", 70)), "rsi_low": float(o.get("rsi_oversold", 30)),
            "rsi_require": o.get("rsi_require", "lead"),
            "rsi_lean_high": float(o.get("rsi_lean_overbought", 60)),
            "rsi_lean_low": float(o.get("rsi_lean_oversold", 40)),
            "stoch_high": float(o.get("stoch_high", 80)), "stoch_low": float(o.get("stoch_low", 20)),
            "confirm_min": max(1, int(o.get("weekly_confirm_min", 1))),
            "vix": o.get("vix", "^VIX"), "vix3m": o.get("vix3m", "^VIX3M"),
            "credit": list(o.get("credit") or ["HYG", "IEF"]), "chart": bool(o.get("chart", True)),
            "vix_high": float(o.get("vix_high", 25)), "vix_jump": float(o.get("vix_jump", 1.2)),
            "trend_min": int(o.get("trend_min", 2))}


def _f(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _col(df, name, back=0):
    return _f(df[name].iloc[-1 - back]) if len(df) > back else None


# ---------------------------------------------------------------- monthly
def monthly_setup(df, rsi_lens: list[int], o: dict, side: str) -> dict:
    """The 4 monthly conditions for a top (side='top') or bottom ('bottom')."""
    top = side == "top"
    import scan
    rsis = [_col(df, f"rsi{n}") for n in rsi_lens]
    rsi_ok = None not in rsis and bool(scan.rsi_extreme(
        dict(zip(rsi_lens, rsis)), not top,
        {"oversold": o["rsi_low"], "overbought": o["rsi_high"], "require": o["rsi_require"],
         "lean_oversold": o["rsi_lean_low"], "lean_overbought": o["rsi_lean_high"]}))

    k, d, k1, d1 = _col(df, "stoch_k"), _col(df, "stoch_d"), _col(df, "stoch_k", 1), _col(df, "stoch_d", 1)
    stoch_ok, stoch_note = False, ""
    if None not in (k, d):
        if top and k >= o["stoch_high"] and d >= o["stoch_high"]:
            stoch_ok, stoch_note = True, "overbought"
        elif not top and k <= o["stoch_low"] and d <= o["stoch_low"]:
            stoch_ok, stoch_note = True, "oversold"
        elif None not in (k1, d1):
            if top and k1 >= d1 and k < d and d >= o["stoch_high"] - 10:
                stoch_ok, stoch_note = True, "K crossing down"
            if not top and k1 <= d1 and k > d and d <= o["stoch_low"] + 10:
                stoch_ok, stoch_note = True, "K crossing up"

    h = [_col(df, "macd_hist", i) for i in (2, 1, 0)]
    macd_ok, macd_note = False, ""
    if None not in h:
        if top and h[2] > 0 and h[2] < h[1] < h[0]:
            macd_ok, macd_note = True, "fading 2+ months"
        elif not top and h[2] < 0 and h[2] > h[1] > h[0]:
            macd_ok, macd_note = True, "fading 2+ months"
        elif top and h[1] > 0 >= h[2]:
            macd_ok, macd_note = True, "crossed down"
        elif not top and h[1] < 0 <= h[2]:
            macd_ok, macd_note = True, "crossed up"

    hi, lo, close = _col(df, "high"), _col(df, "low"), _col(df, "close")
    up, mid, dn = _col(df, "bb_upper"), _col(df, "bb_mid"), _col(df, "bb_lower")
    bw = [None if None in (_col(df, "bb_upper", i), _col(df, "bb_lower", i), _col(df, "bb_mid", i))
          else (_col(df, "bb_upper", i) - _col(df, "bb_lower", i)) / _col(df, "bb_mid", i) for i in (2, 0)]
    bb_ok, bb_note = False, ""
    if None not in (hi, lo, close, up, dn) and up > dn:
        pct_b = (close - dn) / (up - dn)
        squeezing = None not in bw and bw[1] < bw[0]
        if top and hi >= up:
            bb_ok, bb_note = True, "at/above upper band"
        elif not top and lo <= dn:
            bb_ok, bb_note = True, "at/below lower band"
        elif top and squeezing and pct_b >= 0.8:
            bb_ok, bb_note = True, "bands narrowing near the top"
        elif not top and squeezing and pct_b <= 0.2:
            bb_ok, bb_note = True, "bands narrowing near the bottom"

    conds = {"rsi": rsi_ok, "stochrsi": stoch_ok, "macd": macd_ok, "bollinger": bb_ok}
    return {"side": side, "met": sum(conds.values()), "setup": sum(conds.values()) >= SETUP_MIN,
            "conditions": conds, "rsi": rsis, "stoch": (k, d), "macd_note": macd_note,
            "stoch_note": stoch_note, "bb_note": bb_note, "close": close, "mid": mid}


# ---------------------------------------------------------------- weekly
def weekly_confirm(df, side: str, o: dict, lookback: int = 26, recent: int = 4) -> dict:
    top = side == "top"
    out = {}
    m, s, h, h1 = _col(df, "macd"), _col(df, "macd_signal"), _col(df, "macd_hist"), _col(df, "macd_hist", 1)
    out["macd"] = None not in (m, s, h, h1) and ((m < s and h < h1) if top else (m > s and h > h1))
    crossed = False
    for back in (0, 1):
        k, d, k1, d1 = (_col(df, "stoch_k", back), _col(df, "stoch_d", back),
                        _col(df, "stoch_k", back + 1), _col(df, "stoch_d", back + 1))
        if None in (k, d, k1, d1):
            continue
        if top and k1 >= d1 and k < d and max(k1, d1) >= o["stoch_high"]:
            crossed = True
        if not top and k1 <= d1 and k > d and min(k1, d1) <= o["stoch_low"]:
            crossed = True
    out["stochrsi"] = crossed
    close, mid = _col(df, "close"), _col(df, "bb_mid")
    out["ma20"] = None not in (close, mid) and (close < mid if top else close > mid)
    out["divergence"] = _divergence(df, top, lookback, recent)
    return {"side": side, "signals": out, "count": sum(out.values()), "confirmed": sum(out.values()) >= o["confirm_min"]}


def _divergence(df, top: bool, lookback: int, recent: int) -> bool:
    """Price makes a new high (low) in the last `recent` weeks but RSI 14 doesn't."""
    if len(df) < lookback or "rsi14" not in df:
        return False
    w = df.tail(lookback)
    old, new = w.iloc[:-recent], w.iloc[-recent:]
    if top:
        return bool(new["high"].max() >= old["high"].max() and new["rsi14"].max() < old["rsi14"].max())
    return bool(new["low"].min() <= old["low"].min() and new["rsi14"].min() > old["rsi14"].min())


# ---------------------------------------------------------------- context
def trend_rule(monthly) -> dict:
    """Monthly close vs its 10-month simple moving average."""
    closes = monthly["close"].astype(float)
    if len(closes) < 11:
        return {"ok": None}
    sma = closes.rolling(10).mean()
    now, prev = float(closes.iloc[-1]), float(closes.iloc[-2])
    return {"ok": True, "above": now >= float(sma.iloc[-1]), "was_above": prev >= float(sma.iloc[-2]),
            "pct": (now / float(sma.iloc[-1]) - 1) * 100}


def vix_state(vix: float | None, vix3m: float | None, ma20: float | None = None,
              high: float = 25, jump: float = 1.2) -> dict:
    """VIX stress = inverted (above VIX3M), a jump (>= `jump` x its 20-day average) or >= `high`."""
    if vix is None:
        return {"ok": False}
    inverted = vix3m is not None and vix > vix3m
    jumped = ma20 is not None and ma20 > 0 and vix >= ma20 * jump
    return {"ok": True, "vix": vix, "vix3m": vix3m, "ma20": ma20, "inverted": inverted, "jump": jumped,
            "high": vix >= high, "stress": inverted or jumped or vix >= high}


def credit_state(ratio) -> dict:
    """ratio = weekly HYG / IEF closes."""
    r = ratio.dropna().astype(float)
    if len(r) < 12:
        return {"ok": False}
    ma = r.rolling(10).mean()
    chg = (float(r.iloc[-1]) / float(r.iloc[-5]) - 1) * 100
    below = float(r.iloc[-1]) < float(ma.iloc[-1])
    return {"ok": True, "tightening": below and chg < 0, "easing": not below and chg > 0, "change_4w": chg}


# ---------------------------------------------------------------- verdict
def assess(indexes: list[dict], vix: dict, credit: dict, trend_min: int = 2) -> dict:
    """indexes: [{ticker, top, bottom, w_top, w_bottom, trend}, ...] -> risk + bottom levels."""
    trend_broke = [x["ticker"] for x in indexes if x["trend"].get("ok") and not x["trend"]["above"]]
    weekly_bear = [x["ticker"] for x in indexes if x["w_top"]["confirmed"]]
    signs = {"trend": len(trend_broke) >= trend_min,
             "vix": bool(vix.get("stress")),
             "credit": bool(credit.get("tightening")),
             "weekly": bool(indexes) and len(weekly_bear) == len(indexes)}
    score = sum(signs.values())
    risk = "HIGH" if score >= 3 else "ELEVATED" if score == 2 else "LOW"
    bots = [x for x in indexes if x["bottom"]["setup"]]
    bot_conf = [x for x in bots if x["w_bottom"]["confirmed"]]
    bottom = "STRONG" if len(bots) >= 2 and bot_conf else "WATCH" if bots else None
    return {"risk": risk, "score": score, "signs": signs, "trend_broke": trend_broke, "weekly_bear": weekly_bear,
            "overbought": [x["ticker"] for x in indexes if x["top"]["setup"]],
            "bottom": bottom, "bottoms": [x["ticker"] for x in bots],
            "bottom_confirmed": [x["ticker"] for x in bot_conf]}


# ---------------------------------------------------------------- message
RISK_ICON = {"LOW": ":large_green_circle:", "ELEVATED": ":large_yellow_circle:", "HIGH": ":red_circle:"}
WEEKLY_NAMES = {"macd": "MACD turning down", "stochrsi": "StochRSI K crossing down", "ma20": "close below 20-wk MA",
                "divergence": "bearish RSI divergence"}
WEEKLY_NAMES_UP = {"macd": "MACD turning up", "stochrsi": "StochRSI K crossing up", "ma20": "close above 20-wk MA",
                   "divergence": "bullish RSI divergence"}


def _n(v, nd=1):
    return "–" if v is None else f"{v:.{nd}f}"


def _monthly_text(m: dict, rsi_lens) -> str:
    bits = []
    c = m["conditions"]
    bits.append(f"RSI {'/'.join(_n(r, 0) for r in m['rsi'])}" + (" ✓" if c["rsi"] else ""))
    bits.append(f"Stoch {_n(m['stoch'][0], 0)}/{_n(m['stoch'][1], 0)}" + (f" ✓ {m['stoch_note']}" if c["stochrsi"] else ""))
    if c["macd"]:
        bits.append(f"MACD ✓ {m['macd_note']}")
    if c["bollinger"]:
        bits.append(f"BB ✓ {m['bb_note']}")
    return ", ".join(bits)


# odds from the 2013-2026 back-check (backtest_outlook.py): share of days followed
# by a 10%+ SPY drop within 3 months
ODDS = {"LOW": "10-14%", "ELEVATED": "18%", "HIGH": "28-32%", "ALL": "15%"}


def message(day: dt.date, indexes: list[dict], verdict: dict, vix: dict, credit: dict, funds: dict,
            rsi_lens: list[int], source: str = "Yahoo Finance") -> str:
    risk, sg = verdict["risk"], verdict["signs"]
    head = (f"{RISK_ICON[risk]} **Morning market outlook** · {day:%a %b %d} · pullback risk: **{risk}** "
            f"({verdict['score']}/4 warning signs)"
            + ("  ·  **potential substantial pullback**" if risk == "HIGH" else ""))
    if verdict["bottom"]:
        head += f"  ·  :large_blue_circle: bottom: **{verdict['bottom']}**"
    mark = lambda on: ":white_check_mark:" if on else ":white_small_square:"
    vix_why = [w for w, on in (("inverted vs VIX3M", vix.get("inverted")), ("jumped vs 20-day avg", vix.get("jump")),
                                (f"at {_n(vix.get('vix'))}", vix.get("high"))) if on]
    signs = [
        f"{mark(sg['trend'])} trend: {len(verdict['trend_broke'])}/{len(indexes)} below 10-month MA"
        + (f" ({', '.join(verdict['trend_broke'])})" if verdict["trend_broke"] else ""),
        f"{mark(sg['vix'])} VIX stress" + (f" ({', '.join(vix_why)})" if vix_why else ""),
        f"{mark(sg['credit'])} credit tightening",
        f"{mark(sg['weekly'])} weekly bearish on all ({len(verdict['weekly_bear'])}/{len(indexes)})"]
    lines = [head, "  ".join(signs),
             f"_Back-check 2013-2026: a 10%+ SPY drop followed within 3 months on {ODDS[risk]} of {risk} days "
             f"(all days: {ODDS['ALL']})._", ""]
    for x in indexes:
        t = x["trend"]
        trend = ("" if not t.get("ok") else
                 f" · {'above' if t['above'] else 'BELOW'} 10-mo MA ({t['pct']:+.1f}%)"
                 + (" — just broke" if t["was_above"] and not t["above"] else "")
                 + (" — just reclaimed" if not t["was_above"] and t["above"] else ""))
        lines.append(f"**{x['ticker']}** {x.get('name', '')}{trend}")
        conf = [WEEKLY_NAMES[k] for k, v in x["w_top"]["signals"].items() if v]
        lines.append(f"   weekly: {', '.join(conf) if conf else 'nothing bearish'}")
        m = x["top"]
        if m["met"] >= 2:
            lines.append(f"   monthly overbought {m['met']}/4 (strong trend; not a warning on its own): "
                         f"{_monthly_text(m, rsi_lens)}")
        b = x["bottom"]
        if b["met"] >= 2:
            conf_up = [WEEKLY_NAMES_UP[k] for k, v in x["w_bottom"]["signals"].items() if v]
            lines.append(f"   monthly bottom {b['met']}/4{' SETUP' if b['setup'] else ''}: {_monthly_text(b, rsi_lens)}"
                         + (f" · weekly: {', '.join(conf_up)}" if conf_up else " · weekly: no confirmation yet"))
    lines.append("")
    ctx = []
    if vix.get("ok"):
        ctx.append(f"VIX {_n(vix['vix'])}" + (f" · VIX3M {_n(vix['vix3m'])}" if vix.get("vix3m") else "")
                   + (f" · 20-day avg {_n(vix['ma20'])}" if vix.get("ma20") else ""))
    if credit.get("ok"):
        ctx.append(f"HYG/IEF {credit['change_4w']:+.1f}% in 4 wks")
    if ctx:
        lines.append("Context: " + " · ".join(ctx))
    if risk != "LOW":
        names = verdict["trend_broke"] or verdict["weekly_bear"] or [x["ticker"] for x in indexes]
        f = ", ".join(e for t in names for e in funds.get(t, {}).get("bear", []))
        if f:
            lines.append(f"Inverse leveraged to look at: **{f}**")
    if verdict["bottom"]:
        f = ", ".join(e for t in verdict["bottoms"] for e in funds.get(t, {}).get("bull", []))
        if f:
            lines.append(f"Leveraged to look at (bottom): **{f}**")
    lines.append(f"_Current month and week count (not finished). Data: {source}. Screening, not financial advice._")
    return "\n".join(lines)


# ---------------------------------------------------------------- run
def build(cfg: dict, fetch, now: dt.datetime) -> dict:
    """Fetch, evaluate and format. `fetch(ticker, interval, period)` -> OHLCV DataFrame
    (scan.fetch_yfinance); indicator maths come from scan.compute_indicators."""
    import scan
    o = settings(cfg)
    rsi_lens = [int(v) for v in cfg["indicators"]["rsi"]["lengths"]]
    names = {e["underlying"]: e.get("name", e["underlying"]) for e in cfg.get("universe", [])}
    funds = {e["underlying"]: {"bull": [f"{t} ({abs(v):g}x)" for t, v in (e.get("bull") or {}).items()],
                               "bear": [f"{t} ({abs(v):g}x)" for t, v in (e.get("bear") or {}).items()]}
             for e in cfg.get("universe", [])}
    indexes, errors, frames = [], [], {}
    for t in o["tickers"]:
        try:
            mo = scan.compute_indicators(fetch(t, "1mo", "max"), cfg["indicators"])
            wk = scan.compute_indicators(fetch(t, "1wk", "10y"), cfg["indicators"])
        except Exception as exc:
            errors.append(f"{t}: {type(exc).__name__}: {exc}")
            continue
        frames[t] = mo
        indexes.append({"ticker": t, "name": names.get(t, ""),
                        "top": monthly_setup(mo, rsi_lens, o, "top"), "bottom": monthly_setup(mo, rsi_lens, o, "bottom"),
                        "w_top": weekly_confirm(wk, "top", o), "w_bottom": weekly_confirm(wk, "bottom", o),
                        "trend": trend_rule(mo)})
    vix = {"ok": False}
    try:
        v = fetch(o["vix"], "1d", "3mo")["close"].dropna()
        v3 = None
        try:
            v3 = float(fetch(o["vix3m"], "1d", "1mo")["close"].dropna().iloc[-1])
        except Exception:
            pass
        vix = vix_state(float(v.iloc[-1]), v3, float(v.tail(20).mean()) if len(v) >= 20 else None,
                        o["vix_high"], o["vix_jump"])
    except Exception as exc:
        errors.append(f"VIX: {exc}")
    credit = {"ok": False}
    try:
        a, b = (fetch(t, "1wk", "2y")["close"] for t in o["credit"][:2])
        credit = credit_state((a / b).dropna())
    except Exception as exc:
        errors.append(f"credit: {exc}")
    if not indexes:
        raise RuntimeError("no index data: " + "; ".join(errors))
    verdict = assess(indexes, vix, credit, o["trend_min"])
    text = message(now.date(), indexes, verdict, vix, credit, funds, rsi_lens)
    if errors:
        text += "\n_Couldn't load: " + "; ".join(errors)[:300] + "_"
    warn = (verdict["trend_broke"] or verdict["weekly_bear"] or o["tickers"]) if verdict["risk"] != "LOW" else []
    chart_ticker = (warn or verdict["bottom_confirmed"] or verdict["bottoms"] or [None])[0]
    return {"text": text, "verdict": verdict, "indexes": indexes, "vix": vix, "credit": credit,
            "errors": errors, "chart_ticker": chart_ticker, "frames": frames,
            "chart_side": "top" if warn else "bottom"}


def due(now: dt.datetime, last_posted: str | None, at: str = "08:00", until: str = "16:00") -> bool:
    """Weekdays, once a day, from `at` (ET) until `until` (a late start still posts that morning)."""
    if now.weekday() >= 5 or last_posted == now.date().isoformat():
        return False
    hm = now.strftime("%H:%M")
    return at <= hm < until
