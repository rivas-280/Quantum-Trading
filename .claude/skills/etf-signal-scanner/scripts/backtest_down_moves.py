#!/usr/bin/env python3
"""Backtest the scanner's setups, with a focus on down moves.

For every underlying in config.yaml and every timeframe (1h, 2h, 4h, 1d) it
evaluates the scanner's bullish and bearish conditions on each *closed* bar of
history, then measures what the underlying did next:

  * entry  = next bar's open (you can't trade the bar that triggered it)
  * return = close H bars later vs entry, for a few horizons H per timeframe
  * MFE / MAE = best and worst move inside the horizon (for stops and targets)

Bearish results are reported as SHORT returns (positive = the underlying fell,
so the inverse leveraged ETF rose by roughly that times its leverage).

Every variant is compared with a baseline (entering on every bar), and the
history is split by date into an in-sample part (first 70%) and an
out-of-sample part (last 30%). A variant "holds up" only if it beats the
baseline on BOTH parts with enough trades.

Data: yfinance. Daily = 10 years, 60m = the last ~2 years (Yahoo's limit),
regular hours only, with 2h/4h built from 60m bars anchored at 09:30. Downloads
are cached in the output folder, so reruns are quick (--refresh to re-download).

Usage:
  python backtest_down_moves.py                                   # everything
  python backtest_down_moves.py --tickers SOXX,QQQ --timeframes 1d
  python backtest_down_moves.py --out results_dir --refresh
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scan  # noqa: E402

DEFAULT_OUT = scan.SKILL_DIR / "backtest_results" / "down_moves"
HORIZONS = {"1h": [1, 4, 7, 14], "2h": [1, 2, 4, 7], "4h": [1, 2, 4, 8], "1d": [1, 3, 5, 10]}
HORIZON_LABELS = {"1h": ["1h", "4h", "1d", "2d"], "2h": ["2h", "4h", "1d", "2d"],
                  "4h": ["4h", "1d", "2d", "4d"], "1d": ["1d", "3d", "1w", "2w"]}
MIN_TRADES = 30          # per split, for a variant to count as holding up
IS_FRACTION = 0.7


# =========================================================================
# Per-bar condition evaluation (vectorised twin of scan.evaluate_direction)
# =========================================================================

def macd_met_series(hist: pd.Series, direction: str, rules: dict) -> pd.Series:
    """scan.macd_cross_state(hist[:t+1])["met"] for every t, without the O(n^2) loop."""
    conv = int(rules.get("converging_bars", 2))
    lookahead = float(rules.get("lookahead_bars", 2))
    max_since = int(rules.get("max_bars_since_cross", 1))
    x = hist.to_numpy(dtype=float)
    x = x if direction == "bull" else -x
    n = len(x)
    met = np.zeros(n, dtype=bool)
    pos = x > 0
    run = 0                      # consecutive positive bars ending at t
    for t in range(n):
        run = run + 1 if pos[t] else 0
        if t < max(conv, max_since) + 1 or np.isnan(x[t]):
            continue
        if pos[t]:
            # crossed `run - 1` bars ago; needs a non-positive bar before the run
            met[t] = run - 1 <= max_since and t - run >= 0
        elif x[t] < 0:
            steps = np.diff(x[t - conv:t + 1])
            if (steps > 0).all():
                met[t] = -x[t] / steps[-1] <= lookahead
    return pd.Series(met, index=hist.index)


def condition_frame(ind: pd.DataFrame, direction: str, cfg: dict) -> pd.DataFrame:
    """One boolean column per enabled condition, for every bar."""
    rules = cfg["rules"]
    window = max(1, int(rules.get("window_bars", 1)))
    bull = direction == "bull"
    out = {}

    def recent(mask: pd.Series) -> pd.Series:
        m = mask.fillna(False).astype(bool)
        return m.rolling(window, min_periods=1).max().astype(bool) if window > 1 else m

    r = rules["rsi"]
    if r.get("enabled", True):
        level = float(r["oversold"] if bull else r["overbought"])
        masks = [(ind[f"rsi{n}"] < level) if bull else (ind[f"rsi{n}"] > level)
                 for n in cfg["indicators"]["rsi"]["lengths"]]
        combined = masks[0]
        for mk in masks[1:]:
            combined = (combined & mk) if r.get("require", "all") == "all" else (combined | mk)
        out["rsi"] = recent(combined)

    s = rules["stochrsi"]
    if s.get("enabled", True):
        level = float(s["oversold"] if bull else s["overbought"])
        k = ind["stoch_k"] < level if bull else ind["stoch_k"] > level
        d = ind["stoch_d"] < level if bull else ind["stoch_d"] > level
        out["stochrsi"] = recent({"k": k, "d": d}.get(s.get("line", "both"), k & d))

    m = rules["macd"]
    if m.get("enabled", True):
        out["macd"] = macd_met_series(ind["macd_hist"], direction, m)

    b = rules["bollinger"]
    if b.get("enabled", True):
        mode = b.get("mode", "touch")
        band = ind["bb_lower"] if bull else ind["bb_upper"]
        outside = (lambda v, ref: v < ref) if bull else (lambda v, ref: v > ref)
        if mode == "close":
            mask = outside(ind["close"], band)
        elif mode == "cross":
            mask = outside(ind["close"], band) & ~outside(ind["close"].shift(), band.shift())
        else:
            mask = outside(ind["low"] if bull else ind["high"], band)
        out["bollinger"] = recent(mask)
    return pd.DataFrame(out, index=ind.index)


# =========================================================================
# Variants: the scanner's own levels plus filters aimed at down moves
# =========================================================================

def variants(ind: pd.DataFrame, cond: pd.DataFrame, direction: str, ctx: pd.DataFrame) -> dict[str, pd.Series]:
    met = cond.sum(axis=1)
    n = cond.shape[1]
    bull = direction == "bull"
    signal, watch = met >= n, met >= n - 1
    v = {"SIGNAL (4/4)": signal, "WATCH+ (3/4 or 4/4)": watch}
    if bull:
        return v
    vol_avg = ind["volume"].rolling(20).mean()
    below_200 = ind["close"] < ctx["sma200"]
    above_200 = ind["close"] > ctx["sma200"]
    red = ind["close"] < ind["open"]
    rejected = (ind["high"] > ind["bb_upper"]) & (ind["close"] < ind["bb_upper"])
    v.update({
        "WATCH+ in downtrend (below daily 200 SMA)": watch & below_200,
        "WATCH+ in uptrend (above daily 200 SMA)": watch & above_200,
        "WATCH+ with volume spike (>1.5x 20-bar avg)": watch & (ind["volume"] > 1.5 * vol_avg),
        "WATCH+ on a red candle": watch & red,
        "WATCH+ on a red candle or band rejection (live alert rule)": watch & (red | rejected),
        "WATCH+ with upper-band rejection (wick above, close inside)": watch & rejected,
        "WATCH+ with daily also overbought (daily RSI14 > 65)": watch & (ctx["d_rsi14"] > 65),
        "RSI + MACD only": cond.get("rsi", False) & cond.get("macd", False),
        "RSI + MACD on a red candle in downtrend": cond.get("rsi", False) & cond.get("macd", False) & red & below_200,
    })
    return v


def daily_context(daily: pd.DataFrame) -> pd.DataFrame:
    """Daily 200 SMA and RSI14, known as of the PREVIOUS session (no look-ahead)."""
    d = pd.DataFrame(index=daily.index)
    d["sma200"] = daily["close"].rolling(200).mean()
    d["d_rsi14"] = scan.rsi(daily["close"], 14)
    d = d.shift(1)
    d.index = d.index.normalize()
    return d


def align_context(ind: pd.DataFrame, ctx: pd.DataFrame) -> pd.DataFrame:
    """Each bar gets the daily context as of the previous session."""
    out = ctx.reindex(ind.index.normalize(), method="ffill")
    out.index = ind.index
    return out


# =========================================================================
# Trades
# =========================================================================

def events(mask: pd.Series, cooldown: int) -> np.ndarray:
    """Positions where the mask turns on, skipping re-triggers within `cooldown` bars."""
    idx = np.flatnonzero(mask.fillna(False).to_numpy(dtype=bool))
    keep, last = [], -10**9
    for i in idx:
        if i - last > cooldown:
            keep.append(i)
            last = i
    return np.asarray(keep, dtype=int)


def outcomes(bars: pd.DataFrame, positions: np.ndarray, horizons: list[int], short: bool) -> pd.DataFrame:
    o, h, lo, c = (bars[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    n = len(bars)
    hmax = max(horizons)
    rows = []
    sign = -1.0 if short else 1.0
    for t in positions:
        if t + 1 + hmax > n:
            continue
        entry = o[t + 1]
        if not entry or np.isnan(entry):
            continue
        row = {"time": bars.index[t], "entry": entry}
        for hz in horizons:
            row[f"ret_{hz}"] = sign * (c[t + hz] / entry - 1)
        seg_h, seg_l = h[t + 1:t + 1 + hmax], lo[t + 1:t + 1 + hmax]
        best = (entry - seg_l.min()) / entry if short else (seg_h.max() - entry) / entry
        worst = (seg_h.max() - entry) / entry if short else (entry - seg_l.min()) / entry
        row["mfe"], row["mae"] = best, worst
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, horizons: list[int]) -> dict:
    out = {"n": len(df)}
    for hz in horizons:
        col = df[f"ret_{hz}"] if len(df) else pd.Series(dtype=float)
        out[f"win_{hz}"] = float((col > 0).mean()) if len(col) else np.nan
        out[f"avg_{hz}"] = float(col.mean()) if len(col) else np.nan
        out[f"med_{hz}"] = float(col.median()) if len(col) else np.nan
    out["mfe_med"] = float(df["mfe"].median()) if len(df) else np.nan
    out["mae_med"] = float(df["mae"].median()) if len(df) else np.nan
    out["mae_p75"] = float(df["mae"].quantile(0.75)) if len(df) else np.nan
    return out


# =========================================================================
# Data
# =========================================================================

def load_history(ticker: str, cache: Path, refresh: bool) -> dict[str, pd.DataFrame]:
    """{'60m': ..., '1d': ...} regular-hours bars, cached as CSV."""
    import yfinance as yf
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for interval in ("60m", "1d"):
        path = cache / f"{ticker}_{interval}.csv"
        if path.exists() and not refresh:
            df = pd.read_csv(path, index_col=0)
            df.index = pd.to_datetime(df.index, utc=True).tz_convert(scan.ET)
        else:
            if interval == "1d":
                raw = yf.Ticker(ticker).history(period="10y", interval="1d", auto_adjust=True)
            else:
                start = (dt.date.today() - dt.timedelta(days=728)).isoformat()
                raw = yf.Ticker(ticker).history(start=start, interval="60m", prepost=False, auto_adjust=True)
            if raw.empty:
                raise RuntimeError(f"no {interval} data")
            df = raw.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
            df.index = df.index.tz_convert(scan.ET) if df.index.tz else df.index.tz_localize(scan.ET)
            df.to_csv(path)
        out[interval] = scan.clean_bars(df)
    return out


def timeframe_bars(hist: dict[str, pd.DataFrame], tf: str) -> pd.DataFrame:
    if tf == "1d":
        return hist["1d"]
    minutes = scan.TIMEFRAMES[tf][1]
    h = hist["60m"]
    t = h.index.time
    h = h[(t >= scan.SESSION_OPEN) & (t < scan.SESSION_CLOSE)]
    return h if minutes == 60 else scan.resample_session(h, minutes, scan.SESSION_OPEN)


# =========================================================================
# Main
# =========================================================================

def run(cfg: dict, tickers: list[str], timeframes: list[str], out: Path, refresh: bool) -> dict:
    need = scan.min_bars_needed(cfg["indicators"])
    trades: list[pd.DataFrame] = []
    baselines: list[pd.DataFrame] = []
    errors = []
    for ticker in tickers:
        try:
            hist = load_history(ticker, out / "data", refresh)
        except Exception as exc:
            errors.append(f"{ticker}: {type(exc).__name__}: {exc}")
            print(f"  {ticker}: data failed ({exc})", file=sys.stderr, flush=True)
            continue
        ctx = daily_context(hist["1d"])
        for tf in timeframes:
            bars = timeframe_bars(hist, tf)
            if len(bars) < need + 50:
                errors.append(f"{ticker}/{tf}: only {len(bars)} bars")
                continue
            ind = scan.compute_indicators(bars, cfg["indicators"]).iloc[need:]
            c = align_context(ind, ctx)
            hz = HORIZONS[tf]
            cooldown = hz[1]
            for direction in ("bear", "bull"):
                cond = condition_frame(ind, direction, cfg)
                for name, mask in variants(ind, cond, direction, c).items():
                    df = outcomes(ind, events(mask, cooldown), hz, short=direction == "bear")
                    if len(df):
                        df["ticker"], df["timeframe"], df["direction"], df["variant"] = ticker, tf, direction, name
                        trades.append(df)
                # baseline: enter on every bar (no cooldown), same direction
                base = outcomes(ind, np.arange(len(ind)), hz, short=direction == "bear")
                base["ticker"], base["timeframe"], base["direction"] = ticker, tf, direction
                baselines.append(base)
        print(f"  {ticker}: done", file=sys.stderr, flush=True)

    all_trades = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame()
    all_base = pd.concat(baselines, ignore_index=True) if baselines else pd.DataFrame()
    return {"trades": all_trades, "baseline": all_base, "errors": errors}


def split_cutoffs(base: pd.DataFrame) -> dict[str, pd.Timestamp]:
    cut = {}
    for tf, g in base.groupby("timeframe"):
        times = g["time"].sort_values()
        cut[tf] = times.iloc[int(len(times) * IS_FRACTION)]
    return cut


def build_summary(res: dict) -> pd.DataFrame:
    trades, base = res["trades"], res["baseline"]
    cut = split_cutoffs(base)
    rows = []
    for (tf, direction), g_base in base.groupby(["timeframe", "direction"]):
        hz = HORIZONS[tf]
        key = hz[len(hz) // 2]       # the "main" horizon used to judge a variant
        parts = {"IS": g_base["time"] < cut[tf], "OOS": g_base["time"] >= cut[tf]}
        base_stats = {p: summarize(g_base[m], hz) for p, m in parts.items()}
        g_tr = trades[(trades["timeframe"] == tf) & (trades["direction"] == direction)] if len(trades) else trades
        for variant, g in (g_tr.groupby("variant") if len(g_tr) else []):
            row = {"timeframe": tf, "direction": direction, "variant": variant,
                   "horizon": HORIZON_LABELS[tf][len(hz) // 2]}
            ok = True
            for p in ("IS", "OOS"):
                gm = g[g["time"] < cut[tf]] if p == "IS" else g[g["time"] >= cut[tf]]
                s = summarize(gm, hz)
                b = base_stats[p]
                row[f"{p}_n"] = s["n"]
                row[f"{p}_win"] = s[f"win_{key}"]
                row[f"{p}_avg"] = s[f"avg_{key}"]
                row[f"{p}_base_win"] = b[f"win_{key}"]
                row[f"{p}_base_avg"] = b[f"avg_{key}"]
                row[f"{p}_edge_avg"] = s[f"avg_{key}"] - b[f"avg_{key}"]
                row[f"{p}_edge_win"] = s[f"win_{key}"] - b[f"win_{key}"]
                ok = ok and s["n"] >= MIN_TRADES and row[f"{p}_edge_avg"] > 0 and row[f"{p}_edge_win"] > 0
            full = summarize(g, hz)
            for i, h in enumerate(hz):
                row[f"win_{HORIZON_LABELS[tf][i]}"] = full[f"win_{h}"]
                row[f"avg_{HORIZON_LABELS[tf][i]}"] = full[f"avg_{h}"]
            row.update(mfe_med=full["mfe_med"], mae_med=full["mae_med"], mae_p75=full["mae_p75"],
                       holds_up=ok)
            rows.append(row)
    return pd.DataFrame(rows)


def pct(v, nd=1) -> str:
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v * 100:+.{nd}f}%"


def pp(v) -> str:
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v * 100:.0f}%"


def write_report(summary: pd.DataFrame, res: dict, out: Path, tickers: list[str], timeframes: list[str]) -> Path:
    trades = res["trades"]
    lines = [
        "# Down-move edge backtest",
        "",
        f"Run {dt.datetime.now(tz=scan.ET):%Y-%m-%d %H:%M} ET · {len(tickers)} underlyings · timeframes {', '.join(timeframes)}",
        "",
        "Bearish rows are SHORT returns on the underlying (positive = it fell; the inverse leveraged ETF "
        "gained roughly that times its leverage, before daily-reset decay). Entry is the next bar's open. "
        "*Edge* = variant minus the baseline of entering on every bar. *Holds up* = beat the baseline on "
        f"win rate and average return in both the in-sample (first {IS_FRACTION:.0%}) and out-of-sample "
        f"(last {1 - IS_FRACTION:.0%}) periods with at least {MIN_TRADES} trades in each.",
        "",
    ]
    for direction, title in (("bear", "Bearish setups (down moves)"), ("bull", "Bullish setups, for comparison")):
        lines += [f"## {title}", ""]
        for tf in timeframes:
            s = summary[(summary["timeframe"] == tf) & (summary["direction"] == direction)]
            if s.empty:
                continue
            s = s.sort_values(["holds_up", "OOS_edge_avg"], ascending=False)
            hz = s["horizon"].iloc[0]
            lines += [f"### {tf} (judged {hz} after entry)", "",
                      "| Variant | Trades IS/OOS | Win IS | Win OOS (base) | Avg OOS (base) | Typical best move | Typical heat (p75) | Holds up |",
                      "|---|---|---|---|---|---|---|---|"]
            for _, r in s.iterrows():
                lines.append(
                    f"| {r['variant']} | {r['IS_n']}/{r['OOS_n']} | {pp(r['IS_win'])} | "
                    f"{pp(r['OOS_win'])} ({pp(r['OOS_base_win'])}) | {pct(r['OOS_avg'], 2)} ({pct(r['OOS_base_avg'], 2)}) | "
                    f"{pct(r['mfe_med'], 2)} | {pct(r['mae_p75'], 2)} | {'**yes**' if r['holds_up'] else 'no'} |")
            lines.append("")
    good = summary[(summary["direction"] == "bear") & summary["holds_up"]]
    lines += ["## Best bearish variants by underlying", ""]
    if good.empty or trades.empty:
        lines.append("No bearish variant held up out of sample.")
    else:
        lines += ["| Timeframe | Variant | Underlying | Trades | Win | Avg |", "|---|---|---|---|---|---|"]
        for _, r in good.sort_values("OOS_edge_avg", ascending=False).head(4).iterrows():
            tf = r["timeframe"]
            key = HORIZONS[tf][len(HORIZONS[tf]) // 2]
            g = trades[(trades["timeframe"] == tf) & (trades["direction"] == "bear") & (trades["variant"] == r["variant"])]
            per = g.groupby("ticker")[f"ret_{key}"].agg(["count", lambda x: (x > 0).mean(), "mean"])
            per.columns = ["n", "win", "avg"]
            for t, p in per[per["n"] >= 5].sort_values("avg", ascending=False).iterrows():
                lines.append(f"| {tf} | {r['variant']} | {t} | {int(p['n'])} | {pp(p['win'])} | {pct(p['avg'], 2)} |")
    if res["errors"]:
        lines += ["", "## Data problems", "", *[f"- {e}" for e in res["errors"]]]
    lines += ["", "_Research output, not financial advice. Past results don't guarantee future ones; costs and slippage aren't included._"]
    path = out / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=scan.DEFAULT_CONFIG)
    p.add_argument("--tickers", help="comma-separated underlyings (default: the config universe)")
    p.add_argument("--timeframes", default="1h,2h,4h,1d")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--refresh", action="store_true", help="re-download instead of using cached data")
    args = p.parse_args(argv)

    cfg = scan.load_config(args.config)
    tickers = ([t.strip().upper() for t in args.tickers.split(",")] if args.tickers
               else [e["underlying"] for e in cfg["universe"]])
    timeframes = [t.strip() for t in args.timeframes.split(",") if t.strip()]
    bad = [t for t in timeframes if t not in HORIZONS]
    if bad:
        raise SystemExit(f"Unsupported timeframe(s) {bad}; use {list(HORIZONS)}")
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Backtesting {len(tickers)} underlyings on {', '.join(timeframes)}", file=sys.stderr, flush=True)
    res = run(cfg, tickers, timeframes, args.out, args.refresh)
    if res["trades"].empty:
        print("No trades produced; see errors:\n" + "\n".join(res["errors"]), file=sys.stderr)
        return 1
    summary = build_summary(res)
    summary.to_csv(args.out / "summary.csv", index=False)
    res["trades"].to_csv(args.out / "trades.csv", index=False)
    report = write_report(summary, res, args.out, tickers, timeframes)
    (args.out / "summary.json").write_text(json.dumps(summary.to_dict(orient="records"), default=str, indent=1))
    print(f"Report: {report}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
