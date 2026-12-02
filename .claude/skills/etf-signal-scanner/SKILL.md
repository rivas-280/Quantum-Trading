---
name: etf-signal-scanner
description: Scan ETFs that have leveraged bull/bear versions for RSI(7,14) + StochRSI(3,3,14,14) + MACD(8,21,5) + Bollinger(20,2) confluence (oversold with MACD about to cross up and a lower-band pierce, or the overbought mirror) and say which leveraged ETF to look at. Use when the user asks to scan or check ETFs/leveraged ETFs for setups or signals, says "run the scanner", or wants to start or stop a recurring scan (e.g. "scan every 15 minutes").
argument-hint: "[loop [minutes] | stop | all | force | TICKER,TICKER]"
allowed-tools: Bash(python3 .claude/skills/etf-signal-scanner/scripts/scan.py:*), Read, mcp__Slack__slack_send_message
---

# ETF Signal Scanner

Finds reversal setups on ETFs that have leveraged versions, and points to the
leveraged ETFs to look at. Every ticker is checked on the 1h, 2h, 4h and daily
charts, including pre-market and after-hours candles (scanning every 15 minutes
from 04:00 to 20:00 ET); when any timeframe triggers, the alert shows
all of them.

| Side | RSI 7 & 14 | StochRSI %K & %D | MACD (8,21,5) | Bollinger (20,2) | Leveraged ETF |
|------|-----------|------------------|---------------|------------------|-----------------|
| Bullish | < 30 | < 30 | about to cross **above** signal (or just did) | candle pierces **below** lower band | leveraged (e.g. SOXL 3x) |
| Bearish | > 70 | > 70 | about to cross **below** signal (or just did) | candle pierces **above** upper band | inverse leveraged (e.g. SOXS 3x) |

4/4 conditions = **SIGNAL**, 3/4 = **WATCH**, judged per timeframe. All
thresholds, lengths, timeframes, the loop interval and the ticker universe
(with each fund's leverage) are in
`.claude/skills/etf-signal-scanner/config.yaml`.

## Arguments (`$ARGUMENTS`)

- *(empty)*: run one scan and report.
- `loop` or `loop N`: start a recurring scan (see Looping below).
- `stop`: stop a running loop.
- `check TICKER[,TICKER]` (e.g. `check SOXL`): before buying a fund, does the 4h
  chart of its underlying lean the trade's way? See "Checking a fund before buying".
- `all`: also show the indicator table for every ticker.
- `force`: scan even outside market hours.
- A comma-separated ticker list (e.g. `SOXX,QQQ`): scan only those, including tickers not in the universe.

## Running a scan

1. From the repository root run:
   ```bash
   python3 .claude/skills/etf-signal-scanner/scripts/scan.py --json [--force] [--all] [--tickers T1,T2]
   ```
   Add `--force` if the user passed `force`, `--all` for `all`, and `--tickers` for a ticker list.
   If it fails with `ModuleNotFoundError`, tell the user to run
   `pip install -r .claude/skills/etf-signal-scanner/requirements.txt`.

2. If the JSON has `"status": "market_closed"`: if `notify` is not null (this
   happens once, on the first skipped scan after a session, to announce that
   the scanner stopped for the day), send its messages as in step 4. Then reply
   with a single line saying the scan was skipped. Do nothing else (this matters
   when looping, so overnight runs stay quiet).

3. Otherwise read `alerts` (one per ticker + direction, sorted SIGNAL before
   WATCH, new first). `triggers` maps each triggering timeframe to its level,
   `new_triggers` lists the ones that are new this scan, and `timeframes` holds
   every timeframe's status (`level`, `met`/`enabled`, `conditions`, `macd`,
   `indicators`, `live` = still-forming bar, `lean` = whether that candle's
   readings point to upside or downside). Low readings = potential upside
   (bullish), high readings = potential downside (bearish). Report:
   - **New SIGNALs first.** For each: ticker, direction, price, which
     timeframes triggered, a compact line per timeframe (status, RSI 7/14,
     StochRSI K/D, MACD state), and the funds in `trade`, each labelled
     leveraged or inverse leveraged with its multiple (e.g. "SOXL 3x leveraged").
   - Then new WATCH items in one line each: ticker, timeframes, missing condition.
   - Ongoing alerts (`"new": false`) as one compact line, and `cleared` keys if any.
   - Signals that ended (`lost`: one per ticker + direction, with the timeframes
     in `lost` where it ended and the ones `still` signaling) in one line each.
   - If `ma_moves.closed` is non-empty: one line each for moves back to the 20 MA
     that finished (reached it after N candles, or missed with the best % of the way),
     plus `ma_moves.summary` (hits of signals). `scan.py --ma-moves` prints the full report.
   - If `pattern_alerts` is present: one line for each entry in `pattern_alerts.edge`
     and `pattern_alerts.weak` (chart-pattern / setup / gap alerts the back-tests flag
     EDGE or WEAK EDGE), then the count of `no_edge` ones (listed in one Slack message;
     1h ones are held for a single message after the 16:00 candle) and whether the
     weekly channel / wedge digest went out. Small channels (a tight 5-15 candle pause
     after a sharp run, 1h only, `pattern_alerts.small_channels`) post on their own with a
     chart even though all four kinds are NO EDGE. These come from pattern_alerts.py on
     regular-hours 1h / 4h / daily candles that just closed; the flags come from
     backtest_edges.json (edges.py). EDGE = beat its comparison in both halves of the
     back-test AND 2+ standard errors clear over 20+ separate events (alerts close
     together count as one); WEAK EDGE = beat it, but the margin could still be luck.
     Say which it is; never describe a WEAK EDGE or NO EDGE alert as proven.
   - If there are no alerts: one line, e.g. "No setups on 30 ETFs (1h/2h/4h/D)."
   - Mention `errors` briefly (ticker, timeframe, reason) if present; do not retry them.
   Keep looping reports short: a few lines unless something new fired.

4. **Slack alert.** If the JSON's `notify` is not null, send each string in
   `notify.messages` unchanged, one Slack message each, with the
   `slack_send_message` tool to `notify.channel_id` (load it with ToolSearch if
   needed), then add the message links to your report. Send only when `notify`
   is present: the scanner already limits it to tickers with a timeframe that is
   newly triggered at the levels in `config.yaml` → `slack.levels` (ongoing
   alerts are never re-posted), a "signal ended" message for each entry in
   `lost` (`notify.lost_count` of them, last), plus one-off status messages (stopped for the
   day, market data failing, data back; `notify.status_count` of them, first). If a send fails, say so in one line and carry
   on; do not retry or post elsewhere.
   `notify.pattern_count` of the messages (before the method ones) are pattern alerts:
   one per EDGE / WEAK EDGE alert (with a chart), one "no edge" summary, and on the first
   scan after Friday's close the weekly channels and wedges digest (rated on the next 3
   weeks) plus one weekly chart per flagged ETF (`pattern_alerts` in config.yaml).
   Signal alerts and daily-method posts carry their own "Back-test ·" line from the same table.
   `notify.method_count` of the messages (last) come from the daily long method
   (setup / entry confirmed / take profit / exit, `daily_method` in the output);
   `slack.alert_timeframes` / `alert_directions` limit which signal alerts are in
   `notify` (default all four timeframes, bullish only); longs also need the 4h chart
   to lean the same way (`slack.long_requires_4h_lean`, the alert shows the 4h line).
   Shorts come from `mtf_alerts` (the quick-short alert, VIX <= 16) and from `setups`
   (the backtested 4h bearish setup: a trade plan with entry, stop, target, size and
   `plan.weak` / `plan.holding_long` warnings; list new ones first) instead.
   Dashboard settings in `state/settings.json` override config.yaml at every scan.
   `notify.charts` (and `notify.images` when the scanner posts directly with a bot
   token) describe the chart for each alert; via the connector, post the text messages only.
   The morning market outlook (monthly + weekly, `scan.py --outlook`) is posted by the
   Windows scanner itself on weekday mornings; don't post it from a scan report.
   Fed liquidity events (`scan.py --fed`, scripts/fed_liquidity.py) are posted by
   the Windows scanner too; trade alerts already carry the Fed line, so don't add one.
   Never post when the market is closed or when `notify` is null.

5. Do not place trades or tell the user to buy anything. Present setups as
   candidates to check; leveraged ETFs reset daily and decay, so mention it
   once if the user seems to be holding positions overnight.

## Checking a fund before buying

On `check TICKER` (or "should I buy SOXS?", "does the 4h lean my way on TQQQ?") run:
```bash
python3 .claude/skills/etf-signal-scanner/scripts/scan.py --check SOXL[,SOXS] --json
```
Each result has `verdict` ("with" / "against" / "neutral"), what the fund bets on
(`underlying`, `direction`, `label` such as "3x inverse leveraged"), the counts
`met_with` / `met_against` on the last completed regular-hours 4h candle, RSI and
StochRSI, and `forming` (which way the still-open candle leans; it can change).
Reply with the verdict first, for example "SOXS (3x inverse leveraged, short SOXX):
the 4h chart leans against you, upside 2/4 vs downside 0/4", then the numbers.
It's a filter, not a trade signal: say so, and don't tell the user to buy or sell.
The same check is the "Check before buying" box in the Windows dashboard.

## Positions and loss alerts

Positions are entered in the Windows dashboard ("My positions": fund, price paid,
optional shares) and saved in `state/positions.json`. The `--loop` scanner prices
them every scan and posts to Slack when one is down `positions.loss_alert_pct`
(default 10%) from the price paid, then every `positions.repeat_every_pct` further.
`scan.py --positions [--json]` shows them on demand (`--post-slack` also posts any
new alerts). Never present these as sell instructions: they prompt a decision.

## Looping

The scanner itself does a single pass; recurring runs come from Claude Code's
`/loop` skill.

- On `loop` / "every N minutes" / "keep scanning": take N from the argument or
  the user's words, otherwise read `interval_minutes` from `config.yaml`
  (default 15). Then invoke the `loop` skill with `"<N>m /etf-signal-scanner"`
  (add ` force` or a ticker list after it if the user asked for those). Run the
  first scan right away, then confirm the interval and how to stop.
- On `stop`: end the loop (find the scheduled job running `/etf-signal-scanner`
  with CronList and delete it with CronDelete), then post to `slack.channel_id`
  from `config.yaml`: ":octagonal_sign: **ETF scanner stopped manually** · <time>
  ET. No more scans or alerts until it's restarted with `/etf-signal-scanner loop`."
  and confirm to the user.
- When a loop is started, tell the user it lives only in this Claude session:
  it stops if the session ends, and the loop scheduler expires it after 7 days.
  Neither of those can post a Slack message, because nothing is running then.

The scanner remembers the previous pass in `state/last_scan.json`, so each
run tags alerts as new or ongoing and you only shout about new ones.

For running without Claude (e.g. in a terminal or on a server), point the
user to `python3 .claude/skills/etf-signal-scanner/scripts/scan.py --loop`,
which waits for each bar to close and rescans every `interval_minutes`.

## Changing settings

When the user asks to change thresholds, timeframe, interval, tickers or rules,
edit `config.yaml` (it is commented) rather than the script. Useful knobs:

- `setups.bear_4h` / `risk`: the backtested 4h bearish setup (stop, target, hold,
  weak ETFs) and trade-plan sizing (risk per trade, max position, account value).
- `webull_account.enabled` / `sync_minutes`: read-only sync of Webull holdings into
  the positions and of the account value into trade-plan sizing. To check it:
  `scan.py --webull-positions --no-state --show-fields`.

- `data.timeframes`: charts to evaluate (default `[1h, 2h, 4h, 1d]`; 2h/3h/4h are
  built from 1h bars). `data.closed_bars_only` (default false) controls whether
  the still-forming bar counts.
- `data.include_prepost`: true (default) = extended hours: intraday candles cover
  04:00-20:00 ET, 1h/2h/4h are built from 15m bars aligned to 04:00, and scans run
  04:00-20:00. Daily candles stay regular-session. false = 09:30-16:00 only.
- `rules.window_bars`: 1 (default) judges RSI/StochRSI/band on the current candle
  only, including the still-forming one; N > 1 also accepts extremes from the
  previous N-1 candles.
- `rules.rsi.require`: `all` (default: RSI 7 **and** 14, what the long and quick-short
  back-tests used), `lead` (RSI 7 past 30/70 with RSI 14 past
  `lean_oversold`/`lean_overbought`, 40/60) or `any`.
- `rules.macd.lookahead_bars` / `max_bars_since_cross`: how close or how recent the cross must be.
- `rules.bollinger.mode`: `touch` (wick), `close`, or `cross`.
- `scan_targets`: `underlying` (default), `leveraged`, or `both`.
- `universe`: add or remove `{underlying, bull: {TICKER: leverage}, bear: {TICKER: -leverage}}` entries.
- `slack.status_messages`: post when the scanner stops for the day and when
  market data stops or resumes (default true).
- `slack.channel_id` / `slack.levels` / `slack.enabled`: where Slack alerts go, which
  levels trigger them (`[SIGNAL, WATCH]` by default), or turn them off.

## Checks and upkeep

- **Tests:** `.venv/Scripts/python.exe -m pytest tests -q` from the skill folder (fast, no
  network): split adjustment, the edge rules, alert timing and wording, the alert feed.
  Run them after changing scan.py, edges.py or pattern_alerts.py.
- **No look-ahead:** `python scripts/replay_check.py` must end with "No look-ahead found"
  after any change to patterns.py, setups.py, gaps.py or trendlines.py.
- **Edge table:** each back-test rebuilds `backtest_edges.json`; `python scripts/edges.py`
  rebuilds it from the saved event files and prints what is EDGE / WEAK.
- **Dashboard:** `scripts/dashboard.py` (desktop shortcut "ETF Scanner"). Tabs: Live,
  Alert feed (every Slack post, from `state/alert_feed.jsonl`), Back-test scorecard and
  Health. A yellow bar says when the running scanner is older than the files on disk;
  its Restart button reloads it (the scanner only loads code and config.yaml at start).
- **Web dashboard:** `scripts/web_dashboard.py` (shortcut "ETF Scanner (web)") serves
  `web/index.html` on 127.0.0.1:8765: KPI row, big chart (account value or 1h closes,
  from `rows[].spark` in dashboard.json), 4h setup cards with trade plans, watchlist,
  positions and the Alert feed, plus everything the desktop window has (Start / Restart, ETFs to
  scan, Settings, add/remove positions, Check before buying, scorecard, 20 MA moves, Health).
  Shared logic lives in `scripts/dashboard_core.py` (no tkinter).
- **Splits:** a close-to-open gap within 5% of a whole split ratio rescales the earlier
  candles (`scan.adjust_splits`); any other jump over `data.max_bar_change` skips that
  timeframe with an error.
