import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SKILL = Path(__file__).resolve().parents[1] / ".claude" / "skills" / "etf-signal-scanner"
sys.path.insert(0, str(SKILL / "scripts"))
import backtest_down_moves as backtest  # noqa: E402
import scan  # noqa: E402


@pytest.fixture
def cfg():
    return scan.load_config(SKILL / "config.yaml")


def random_bars(n, seed, freq="1D", start="2016-01-04 16:00"):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    open_ = close * np.exp(rng.normal(0, 0.005, n))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.02, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.02, n))
    idx = pd.date_range(start, periods=n, freq=freq, tz=scan.ET)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "volume": rng.integers(1_000, 5_000, n).astype(float)}, index=idx)


@pytest.mark.parametrize("window", [1, 3])
def test_per_bar_conditions_match_live_scanner(cfg, window):
    """The vectorised backtest must flag exactly what scan.evaluate_direction would on each bar."""
    cfg["rules"]["window_bars"] = window
    ind = scan.compute_indicators(random_bars(400, 7), cfg["indicators"])
    for direction in ("bull", "bear"):
        cond = backtest.condition_frame(ind, direction, cfg)
        mismatches = 0
        for t in range(80, len(ind)):
            live = scan.evaluate_direction(ind.iloc[:t + 1], direction, cfg)["conditions"]
            mismatches += any(bool(cond.iloc[t][k]) != v for k, v in live.items())
        assert mismatches == 0
        assert cond["macd"].any()  # the comparison actually exercised crosses


def test_outcomes_short_and_long():
    bars = pd.DataFrame({"open": [10, 10, 9, 8], "high": [10, 10.5, 9.5, 8.5],
                         "low": [9.5, 9, 8, 7.5], "close": [10, 9, 8, 8]},
                        index=pd.date_range("2026-01-05", periods=4, tz=scan.ET))
    short = backtest.outcomes(bars, np.array([0]), [1, 2], short=True).iloc[0]
    assert short["entry"] == 10 and short["ret_1"] == pytest.approx(0.1) and short["ret_2"] == pytest.approx(0.2)
    assert short["mfe"] == pytest.approx(0.2) and short["mae"] == pytest.approx(0.05)
    long_ = backtest.outcomes(bars, np.array([0]), [1, 2], short=False).iloc[0]
    assert long_["ret_2"] == pytest.approx(-0.2)
    assert backtest.outcomes(bars, np.array([2]), [1, 2], short=True).empty   # not enough future bars


def test_events_cooldown():
    mask = pd.Series([1, 1, 0, 1, 0, 0, 0, 1], dtype=bool)
    assert backtest.events(mask, 2).tolist() == [0, 3, 7]


def test_daily_context_has_no_lookahead():
    daily = random_bars(300, 3)
    ctx = backtest.daily_context(daily)
    day = daily.index[250].normalize()
    assert ctx.loc[day, "sma200"] == pytest.approx(daily["close"].iloc[50:250].mean())


def test_end_to_end_report(cfg, tmp_path, monkeypatch):
    def fake_history(ticker, cache, refresh):
        seed = sum(map(ord, ticker))
        hourly = random_bars(3500, seed, freq="1h", start="2025-01-02 09:30")
        t = hourly.index.time
        hourly = hourly[(hourly.index.day_of_week < 5) & (t >= dt.time(9, 30)) & (t < dt.time(16, 0))]
        return {"60m": hourly, "1d": random_bars(2500, seed + 1)}
    monkeypatch.setattr(backtest, "load_history", fake_history)
    assert backtest.main(["--tickers", "SPY,QQQ", "--out", str(tmp_path)]) == 0
    report = (tmp_path / "report.md").read_text()
    assert "Bearish setups" in report and "### 1d" in report and "### 4h" in report
    summary = pd.read_csv(tmp_path / "summary.csv")
    assert {"bear", "bull"} <= set(summary["direction"]) and summary["IS_n"].sum() > 0
