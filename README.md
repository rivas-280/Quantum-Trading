# Quantum-Trading: ETF Signal Scanner

This scanner looks for reversal setups on ETFs that have leveraged versions,
such as SOXX → SOXL / SOXS, SPY → SPXL / SPXS and QQQ → TQQQ / SQQQ. It posts
alerts to Slack (`#etf-scanner`) that name the leveraged or inverse fund to
look at. It can run in three ways:

- unattended on a Windows PC (the main way),
- inside Claude Code as a skill,
- from any terminal as a plain Python script.

Besides the long and short setups described below, the PC scanner also posts
chart-pattern alerts graded by back-tests, a daily long method, "signal ended"
notices, a morning market outlook, and a heartbeat to `#heartbeat`. All of
these are covered in [section 4.5](#45-other-alerts-pattern-alerts-daily-method-outlook).

> This is a screening tool, not financial advice. It never places trades.
> Leveraged ETFs reset daily and lose value in choppy markets, so check every
> setup yourself.

**Contents**

1. [The big picture](#1-the-big-picture)
2. [What one scan does](#2-what-one-scan-does)
3. [The indicators](#3-the-indicators)
4. [The alert rules](#4-the-alert-rules)
5. [What gets posted to Slack](#5-what-gets-posted-to-slack)
6. [Positions and loss alerts](#6-positions-and-loss-alerts)
7. [Check before buying](#7-check-before-buying)
8. [Market data](#8-market-data)
9. [Running it](#9-running-it)
10. [The dashboard](#10-the-dashboard)
11. [Configuration](#11-configuration)
12. [Backtesting, and why the rules are what they are](#12-backtesting-and-why-the-rules-are-what-they-are)
13. [Files in this repo](#13-files-in-this-repo)
14. [Files it creates on your machine](#14-files-it-creates-on-your-machine-git-ignored)
15. [Tests](#15-tests)
16. [Troubleshooting](#16-troubleshooting)
17. [Limitations](#17-limitations)

---

## 1. The big picture

```
                ┌────────────────────────────── Windows PC ───────────────────────────────┐
                │                                                                          │
 Webull OpenAPI ─┤──►  scan.py --loop --post-slack   (Task Scheduler: starts at boot,       │
 (or Yahoo)      │       every 15 min, 04:00-20:00 ET        restarts itself if it crashes) │
 Yahoo ^VIX  ────┤          │            ▲                                                 │
                │          │ writes     │ reads                                           │
                │          ▼            │                                                 │
                │   state/dashboard.json   state/control.json  (pause, scan now, ETF list) │
                │   state/last_scan.json   state/positions.json (your positions)           │
                │          │            ▲                                                 │
                │          ▼            │                                                 │
                │       dashboard.py  (Tk window: status, tables, charts, check, positions)│
                └──────────┬───────────────────────────────────────────────────────────────┘
                           │ Slack incoming webhook
                           ▼
                     #etf-scanner  (Ethereal Exchange workspace)
```

- **`scan.py`** is the engine. It downloads candles, computes the indicators,
  applies the rules, decides what is new since the last scan, and posts to Slack.
  It runs once, or loops with `--loop`.
- **`dashboard.py`** is an optional window. It never scans or posts by itself. It
  shows what the background scanner wrote and sends it requests (pause, scan
  now, which ETFs to watch) through small JSON files.
- **`chart.py`** opens a candlestick chart with the same indicators, from the
  dashboard.
- **`webull_source.py`** fetches candles from Webull's OpenAPI.
- **`backtest.py`** replays years of history through the same rule code to
  measure how the alerts would have done.
- **`pattern_alerts.py`** (with `patterns.py`, `setups.py`, `gaps.py` and
  `trendlines.py`) finds chart patterns, setups and gaps. **`edges.py`** grades
  each kind EDGE, WEAK EDGE or NO EDGE from the back-test table
  `backtest_edges.json`, which the `backtest_*.py` scripts build.
- **`daily_method.py`**, **`market_outlook.py`** and **`ma_moves.py`** handle
  the daily long method, the morning outlook and the 20 MA move tracking.
- **`fed_liquidity.py`** tracks Fed liquidity moves (balance sheet, Treasury
  account, reverse repo, reserves, standing repo, discount window, Fed press
  releases and FOMC dates) from free FRED and federalreserve.gov feeds.
- **`snapshot.py`** draws the chart images attached to Slack alerts. These need a
  Slack bot token; webhooks can't upload images.

## 2. What one scan does

1. **Pick the ETFs.** All 30 underlyings in `config.yaml`, or the subset ticked in
   the dashboard. The scanner analyses the *underlying* (SOXX), not the
   leveraged fund (SOXL). The underlying is more liquid, and its chart has no
   decay noise.
2. **Download candles** for 1h, 2h, 4h and daily, plus 3h for the quick-short
   rule. By default it uses Webull and falls back to Yahoo. Intraday candles
   include pre-market and after-hours (04:00-20:00 ET). The 2h, 3h and 4h
   candles are built from 1h candles.
3. **Fetch VIX** (Yahoo `^VIX`), used only by the quick-short rule.
4. **Compute the indicators** on every timeframe (section 3).
5. **Apply the rules** (section 4):
   - Long setups use the original 4-condition rules, judged on the current
     candle, including the one still forming.
   - Short setups use the multi-timeframe quick-short rule, judged on completed
     candles.
6. **Compare with the previous scan** (`state/last_scan.json`). Only triggers that
   are *new* get posted, so an alert that is still active isn't posted again
   every 15 minutes. A trigger that disappears and comes straight back within
   `clear_after_minutes` (60) isn't posted again either.
7. **Filter and post.** A new long alert is posted only if the 4h chart leans the
   same way (section 4.2). A new quick short is posted only while VIX ≤ 16.
   Messages go to Slack through the webhook.
8. **Run the other alerts** on candles that just closed: pattern, setup and gap
   alerts, the daily long method, "signal ended" notices, and 20 MA move
   tracking (section 4.5).
9. **Price your positions** and post a warning for any position that has crossed
   a loss level (section 6).
10. **Write status** for the dashboard: a heartbeat, the last scan's results, the
    time of the next check, and every Slack post (for the Alert feed tab).

Separately from the scans, the loop posts the morning outlook on weekdays from
08:00 ET, and a "still alive" heartbeat to `#heartbeat` every 30 minutes.

Outside 04:00-20:00 ET on trading days the scan is skipped, as are weekends and
NYSE holidays. The first skipped scan of the evening posts "Stopped for the day"
with the time scans resume.

## 3. The indicators

The maths is plain pandas and matches TradingView's definitions. It was checked
against the `ta` library when it was written.

| Indicator | Settings | How it's computed |
|---|---|---|
| RSI | lengths 7 and 14 | Wilder's smoothing (RMA) of gains and losses |
| StochRSI | %K 3, %D 3, RSI 14, Stoch 14 | stochastic of RSI(14) over 14 bars, %K = 3-bar SMA, %D = 3-bar SMA of %K, scaled 0-100 |
| MACD | fast 8, slow 21, signal 5 | EMA(8) − EMA(21); signal = EMA(5) of that; histogram = MACD − signal |
| Bollinger Bands | 20, 2σ | 20-bar SMA ± 2 × population standard deviation |

**"MACD about to cross"** works on the histogram (MACD − signal):

- **crossed**: the histogram changed sign on this bar or the previous one
  (`max_bars_since_cross: 1`) and stayed on the new side. This counts.
- **approaching**: the histogram is still on the wrong side of zero but has moved
  toward zero for 2 bars in a row (`converging_bars`). At its current slope it
  reaches zero within 2 bars (`lookahead_bars`). This counts.
- **diverging / already crossed**: still moving away from zero, or crossed long
  ago. This doesn't count.

Each indicator is judged on the **current candle** (`window_bars: 1`), including
the still-forming one. This way an alert always matches what the chart shows
right now. Alerts on a still-forming candle are marked *live*, because the
reading can change before the candle closes.

## 4. The alert rules

There are two separate rule sets. Each one was kept because it tested better on
its own side (section 12).

### 4.1 Long setups (bullish → leveraged fund, e.g. SOXL 3x)

On each timeframe (1h, 2h, 4h, daily), four conditions are checked:

| Condition | Bullish (potential upside) |
|---|---|
| RSI | RSI 7 **and** RSI 14 below 30 |
| StochRSI | %K **and** %D below 30 |
| MACD | about to cross **up** (or just did) |
| Bollinger | the candle's low pierces the **lower** band |

- 4 of 4 = **SIGNAL**. 3 of 4 = **WATCH**. Both are posted.
- When any timeframe triggers, the alert shows all four timeframes. Each line has
  check marks for the conditions met, RSI, StochRSI, the band, and the MACD state.

The mirror-image bearish version (above 70, MACD about to cross down, upper band
pierced) is still computed and shown on the dashboard. It is not posted, because
it lost money in testing (`slack.directions: [bull]`).

### 4.2 The 4h-lean filter (longs only)

Before a long alert is posted, the scanner looks at the last **completed
regular-hours 4h candle** of the underlying. It counts how many of the four
bullish conditions are met against the four bearish ones:

- **with you**: more bullish than bearish. The alert is posted and shows the line
  "4h chart leans your way: upside 3/4 vs downside 0/4".
- **against you** or **neutral**: the alert is not posted.
- If the check can't be done (for example, no data), the alert is posted and says
  so.

This filter was the single biggest improvement in the backtests. Turn it off
with `slack.long_requires_4h_lean: false`.

### 4.3 Quick-short setups (bearish → inverse fund, e.g. SOXS 3x), experimental

This rule looks at the **1h, 2h and 3h** charts together, on completed candles
only. It counts three things on each chart: RSI 7 and 14 above 70, StochRSI %K
and %D above 70, and MACD about to cross down. The Bollinger pierce is shown for
information but doesn't count.

| Tier | Rule | Posted? |
|---|---|---|
| **short** | at least 2 of the 3 on at least 2 of the 3 charts | yes, if VIX ≤ 16 |
| **strong** | all 3 on at least 2 charts | no: in testing, that much overbought meant the rally kept going |

The alert names the inverse fund. It also notes that the rule was tested as a
quick trade: a +3% target, or take +1% after a day. VIX above 16 blocks these
alerts, because in testing the rule lost money in volatile markets. If VIX can't
be fetched, quick shorts are skipped for that scan and the problem is listed in
the scan's errors.

### 4.3b 4h bearish setup with a trade plan (bearish → inverse fund)

Checked once per completed **regular-hours 4h candle** of each underlying (so
just after 13:30 and 16:00 ET): at least 3 of the 4 bearish conditions, and the
candle **closed red** and/or **wicked above the upper band and closed back
inside**. It's posted as a trade plan:

- the inverse fund(s), with the entry (next open, skipped if the underlying
  already opens past the target)
- a stop at +3% on the underlying and a target at −1.6%, each translated to the
  fund (about leverage × that), with a 2-trading-day time exit
- a position size that loses 1% of the account at the stop (`risk:` in config)
- the backtest's track record, and a warning on ETFs where it lost money
- a warning if the dashboard's positions hold a **long** fund on that ETF (time
  to tighten the stop) or already hold the inverse fund

It comes from `backtest_down_moves.py` (section 12) and is set under `setups.bear_4h`.

### 4.4 The ⏳ "MACD hasn't turned yet" note

Some alerts get an extra line saying MACD hasn't started turning yet, so the
move may run further before it reverses:

- **Long alert:** MACD isn't "about to cross up" on the chart(s) that triggered.
- **Quick short:** MACD isn't turning down on any of the 1h, 2h or 3h charts.

It's a warning, not a filter. Those trades still made money in testing, but they
did worse:

| | MACD turning | MACD not turning (⏳) |
|---|---|---|
| Quick shorts | 47 trades, 83% won, +1.14% avg | 51 trades, 69% won, +0.53% avg |
| Longs | 30 trades, 83% won, +1.50% avg, worst −3.0% | 99 trades, 88% won, +1.39% avg, worst −19.3% |

### 4.5 Other alerts: pattern alerts, daily method, outlook

These were built on the PC. Their back-test results come from that work: 30
ETFs, regular-hours closed candles, 2022-2026.

- **Pattern, setup and gap alerts.** These run when a regular-hours 1h, 4h or
  daily candle closes:
  - patterns: ranges, flags, pennants, triangles, wedges, channels, small
    channels, and double tops and bottoms,
  - setups: higher-low and lower-high retests, and head & shoulders legs,
  - gaps: new daily gaps.

  Each alert is tagged from the back-test table. **EDGE** means it beat an average
  candle in both halves of the test, by 2+ standard errors over 20+ separate events.
  **WEAK EDGE** means it beat the average but could still be luck. **NO EDGE**
  means it didn't. EDGE and WEAK EDGE alerts are posted on their own with a chart.
  NO EDGE ones are shown in the dashboard but not posted. Settings → "Also list
  the ones without an edge" posts them as one grey message.
- **Daily long method.** It posts four kinds of message:
  - **setup**: on the daily chart, MACD is about to cross up, RSI 7 crosses
    above RSI 14, StochRSI K crosses above D, after being oversold,
  - **entry confirmed**: a 4h StochRSI cross up while 1h RSI 7 is above RSI 14,
    within 3 days,
  - **consider taking profit**: the daily StochRSI turns down from overbought,
  - **exit**: the daily MACD crosses back down.

  Back-test: 83 trades, 45% won, +1.8% average on the underlying.
- **Signal ended.** An alerted setup that has been gone for 2 scans in a row gets
  an "ended" message.
- **Morning outlook** (weekdays, 08:00 ET). Pullback risk is scored from four
  warning signs: the trend, VIX stress, credit (HYG/IEF), and weekly bearish
  setups. It also says whether there's a monthly bottom setup.
- **Fed liquidity** (day and night, every 30 min; every 5 min on FOMC decision
  afternoons). From the weekly H.4.1 balance sheet and daily facility data on
  FRED, plus the Fed's monetary-policy press releases and the FOMC calendar.
  Net liquidity = balance sheet − Treasury General Account − overnight reverse
  repo; its 4-week change sets the regime (EXPANDING / NEUTRAL / DRAINING).
  Posts big moves (balance sheet ±$25B a week, TGA ±$75B, reverse repo ±$50B a
  day, reserves ±$75B, standing repo use ≥ $5B, discount window +$5B), new FOMC
  statements and liquidity-facility announcements, a regime change, and an FOMC
  reminder the day before and on decision day. Trade alerts and the morning
  outlook get a one-line Fed note. It only informs: nothing is held back unless
  you turn on `fed.blackout` in config.yaml. The web dashboard has a Fed
  liquidity card and tile. Thresholds are in the `fed:` section.
- **20 MA moves.** After each new signal, the scanner tracks how far price gets
  back to the 20-period moving average. The dashboard's **20 MA moves** button
  shows the hit rate.
- **Heartbeat.** A one-line "alive" post to `#heartbeat` every 30 minutes, so a
  silent channel means the PC is down.

Each long alert also carries a "Back-test ·" line from the same table. That line
counts *every* setup of its kind, before the 4h-lean filter, so it can read NO
EDGE even though filtered longs tested well. The alert says so.

## 5. What gets posted to Slack

| Message | When |
|---|---|
| 🟢 **SOXX · potential upside** | new long WATCH/SIGNAL that passes the 4h-lean filter |
| 🔻 **SOXX · quick short setup** (experimental) | new quick-short tier while VIX ≤ 16 |
| **SOXL position down 10.4%** | a position you entered crosses −10%, −20%, −30%… |
| **ETF scanner started / stopped** | the program starts (boot, crash restart, install) or is closed |
| **Stopped for the day** | the first skipped scan after 20:00 ET, with the time scans resume |
| **Isn't getting market data / data is back** | half or more of the ETFs fail to download, and when that recovers |
| **Webull data unavailable / back** | the scanner had to fall back to Yahoo (with the reason and the fix) |
| **Paused / resumed / restarting** | you press Pause, Start or Restart in the dashboard |
| 📈 **EDGE / WEAK EDGE pattern alert** (⚪ **No edge** list only if turned on) | a pattern, setup or gap on a just-closed candle (section 4.5) |
| 🌱 **Daily long setup**, ✅ **Entry confirmed**, 🟡 **Consider taking profit**, 🏁 **Exit** | the daily long method |
| ✖ **SIGNAL ended** | an alerted setup gone for 2 scans |
| **Morning outlook** | weekdays from 08:00 ET |
| 🏦 **Fed liquidity: …** | a big balance sheet / TGA / reverse repo / repo-facility move, a Fed statement or facility announcement, a regime change, FOMC reminders |
| **ETF scanner alive** (in `#heartbeat`) | every 30 minutes, day and night |
| **Now watching N of 30 ETFs** | you change the list under *ETFs to scan* |

An example long alert:

```
🟢 SOXX · potential upside · Semiconductors · $136.43
Watch on the 4h chart (3 of 4 conditions)
Fund to look at: SOXL (3x leveraged)
4h chart (last completed candle) leans your way: upside 3/4 vs downside 0/4

• 4h ✅✅✅⬜ watch · RSI 30 · StochRSI 15 · MACD about to cross up · hasn't pierced lower band
• 1d ✅✅⬜⬜ · RSI 30 · StochRSI 13 · pierced lower band · MACD not turning yet
• 2h ✅⬜⬜⬜ · RSI 32 · StochRSI 66 · MACD just crossed up
• 1h ⬜⬜⬜⬜ · RSI 35 · StochRSI 90 · MACD crossed earlier

Screening alert, not financial advice.
```

With a Slack **bot token** (`slack_bot_token.txt`, git-ignored), alerts are posted
with a chart image of the timeframe that triggered.

There are two ways the scanner posts:

- **On the PC (`--post-slack`):** through a Slack *incoming webhook*, whose URL
  is stored in `slack_webhook_url.txt` (git-ignored) or `SLACK_WEBHOOK_URL`.
  Markdown is converted to Slack's format (`**bold**` → `*bold*`, tables → code
  blocks).
- **Inside Claude Code:** the skill prints ready-made messages (`notify` in the
  JSON), and Claude posts them through the Slack connector.

Never commit the webhook URL. Anyone who has it can post to the channel.

## 6. Positions and loss alerts

In the dashboard's **My positions** box you enter a fund, the price you paid,
and optionally the number of shares. Positions are saved in
`state/positions.json`. Every scan, the scanner:

- prices each position, pre-market and after-hours included,
- shows the change, the P&L, how long you've held it, and which way the
  underlying's 4h chart leans,
- posts to Slack when the position is down `loss_alert_pct` (10%) from your
  price, then again every `repeat_every_pct` (10%) further.

Each loss level is posted once. A level is recorded only after Slack accepts the
post, so a failed post is retried on the next scan. Nothing is ever sold.
`scan.py --positions` shows the same table in a terminal.

### Positions from Webull (read-only)

With `webull_account.enabled: true` (the default; it does nothing on a machine
without `webull_credentials.yaml`), every `sync_minutes` (15) the scanner reads
your Webull holdings and account value with the same App Key and approved login
as the market data. It only asks Webull for the account list, balance and
positions; it never places, changes or cancels an order.

- Each stock/ETF holding becomes a position (`webull-TICKER`) with Webull's
  average cost and share count, so loss alerts, the dashboard and the trade
  plans' "you hold ..." warnings use your real positions. A manual entry for a
  ticker Webull holds is replaced; manual entries for anything else stay.
- The account value goes to `state/account.json` and sizes trade plans in
  dollars (`risk.account_value` in config overrides it).
- **Which account:** an App Key often sees several (cash, margin, futures). The
  scanner skips futures, crypto and options accounts and uses the first one
  holding stock / ETF positions, else the one with the most value. Set
  `webull_account.account_id` to pin one. Holdings worth under $5 (fractional
  leftovers) are ignored.
- If Webull can't be reached (for example, the login needs approving again), the
  last positions are kept and the error is listed with the scan's errors.

Try it first without saving anything:

```bash
python scripts/scan.py --webull-positions --no-state --show-fields
```

`--show-fields` prints the field names Webull's responses used (never values),
which helps if a layout isn't recognised.

## 7. Check before buying

`scan.py --check SOXL`, or the dashboard's **Check** box, runs the 4h-lean test
from section 4.2 for any fund:

- It works out the underlying and the direction the fund bets on. SOXL bets on
  SOXX going up, SOXS on SOXX going down, and SPY itself counts as a long.
- It answers **with you** (green), **against you** (red) or **neutral** (amber),
  with the counts, RSI and StochRSI. It also says which way the still-open 4h
  candle leans, which can change before it closes.

It's a filter to avoid fighting the 4h chart, not a buy signal.

## 8. Market data

| Source | Used for | Notes |
|---|---|---|
| **Webull OpenAPI** (`data.source: webull`) | candles, by default | Needs an App Key/Secret (`webull_credentials.yaml`, git-ignored), a login approved in the Webull app (lasts about 2 weeks), and an OpenAPI market-data subscription. The 1h, 2h, 4h and daily candles match the Webull app; 3h is built from 1h. |
| **Alpaca** (`data.source: alpaca`) | candles, optional | Needs an Alpaca API key (paper-account keys work), saved with `scan.py --alpaca-keys`. Feed `data.alpaca_feed`: `iex` (free, real time, IEX exchange only), `delayed_sip` (free, all exchanges, 15 min late) or `sip` (paid). 1h/2h/3h/4h are built from 30-minute bars, anchored at 09:30 (04:00 with extended hours). |
| **Yahoo via yfinance** | fallback (`fallback_source`), VIX, backtests | No key. If Webull or Alpaca fails, the scan uses Yahoo and Slack gets a one-time notice. |
| Yahoo direct HTTP / CSV | optional | `source: yahoo` (often rate-limited) or `source: csv` (files in `data/`) |

**By time of day** (`data.source_schedule`): Alpaca's IEX feed covers pre-market
(04:00–09:30 ET) and after-hours (16:00–20:00); Webull covers 09:30–16:00. Each scan
uses one source for all its candles. IEX only trades 08:00–17:00, so scans from
04:00–08:00 and 17:00–20:00 see no new candles. Remove the list to use
`data.source` all day.

Session handling:

- With `include_prepost: true`, intraday candles cover 04:00-20:00 ET, aligned
  to 04:00 (TradingView's extended-hours layout).
- Daily candles and the 4h-lean check always use regular hours, aligned to 09:30.
- A timeframe whose closes jump by more than 40% between two bars is skipped
  (`max_bar_change`). This is almost always a stock split the data feed hasn't
  adjusted for yet.

## 9. Running it

### Windows PC (unattended), recommended

Follow **[`windows/README.md`](windows/README.md)**. In short:

1. Clone this branch.
2. Run `windows\install.ps1` as administrator. It installs Python and the
   packages, asks for the Slack webhook and the Webull keys, registers the
   *ETF Signal Scanner* scheduled task, and creates the desktop icon.
3. The task runs `scan.py --loop --post-slack`. It starts at boot whether or not
   anyone logs in, and Task Scheduler restarts it within 15 minutes if it stops.

To update the PC after changes are pushed:

```powershell
cd $HOME\Quantum-Trading
git pull
```

Then press **Restart** in the dashboard. A yellow bar in the dashboard also
tells you when the running scanner is older than the files on disk. Without the
dashboard, run this as administrator instead:
`Stop-ScheduledTask "ETF Signal Scanner"; Start-ScheduledTask "ETF Signal Scanner"`.

The PC must be on the `claude/stock-analysis-skill-mrenzx` branch. Run
`git branch --show-current` to check.

Other scripts: `windows\status.ps1` checks the scanner is running, and
`windows\uninstall.ps1` removes it.

### Claude Code skill

From this repo in Claude Code:

```
/etf-signal-scanner                # one scan now
/etf-signal-scanner loop 15        # repeat every 15 min (lives only in that Claude session)
/etf-signal-scanner check SOXL     # 4h-lean check
/etf-signal-scanner SOXX,QQQ all   # just these, with the full indicator table
/etf-signal-scanner stop
```

The skill's instructions are in `.claude/skills/etf-signal-scanner/SKILL.md`. Don't
run a Claude loop while the PC is running, or every alert is posted twice.

### Terminal

```bash
cd .claude/skills/etf-signal-scanner
pip install -r requirements.txt
python scripts/scan.py                          # one scan, readable text
python scripts/scan.py --json --all --force     # everything as JSON, even when the market is closed
python scripts/scan.py --tickers SOXX,SPY --timeframes 1h,4h
python scripts/scan.py --loop --post-slack      # what the PC runs
python scripts/scan.py --check SOXL,SOXS
python scripts/scan.py --positions
python scripts/scan.py --test-slack             # post one test message
python scripts/scan.py --webull-login           # renew the Webull login
python scripts/scan.py --outlook                # print the morning outlook now
python scripts/scan.py --fed                    # refresh and print the Fed liquidity tracker
python scripts/scan.py --alpaca-keys           # save and test an Alpaca API key (typed, hidden)
python scripts/scan.py --alpaca-check          # test the saved Alpaca key
python scripts/scan.py --ma-moves               # how often signals reached the 20 MA
python scripts/scan.py --test-heartbeat         # post one heartbeat
python scripts/scan.py --test-chart SOXX:4h     # draw (and with a bot token, post) one chart
python scripts/dashboard.py                     # the window
```

| Flag | Meaning |
|---|---|
| `--json` | machine-readable output |
| `--all` | include every ticker, not just alerts |
| `--force` | scan outside market hours |
| `--tickers` / `--timeframes` | limit the scan |
| `--source` | override `data.source` |
| `--loop` / `--interval N` | keep scanning every N minutes |
| `--no-state` | don't read or write the new-vs-ongoing memory |
| `--post-slack` | post through the webhook |
| `--announce start\|stop` | post the started/stopped message (the uninstaller uses `stop`) |

## 10. The dashboard

Double-click **ETF Scanner** on the desktop. Along the top are a status pill, the
buttons **Start**, **Pause**, **Scan now** and **Restart**, and the buttons
**ETFs to scan ▾**, **? Guide** (F1), **⚙ Settings**, **20 MA moves**,
**Connect Webull** and **Open log**. Below them are six tiles: signals now,
watches now, alerts today, next check, market data, and errors. A yellow bar
appears when something needs you, for example when the scanner is running older
code than what's on disk.

The tabs:

- **Live**: the *Signals and watches* table, with what the back-test says about
  each, and signals that ended today in grey. Below it, every ETF on 1h, 2h, 4h
  and daily (▲/▼ = setup and conditions met, ↑/↓ = which way the candle leans),
  with its latest breakouts. You can search and sort. Double-click a row for its
  candle chart.
- **Check & positions**: the 4h-lean check (section 7) and **My positions**
  (section 6).
- **Alert feed**: every message sent to Slack, with its chart.
- **Back-test scorecard**: every rule, graded EDGE, WEAK EDGE or NO EDGE.
- **Health**: process, data source, Slack, how fresh the code is, the back-test
  table, the log, and last scan errors.

**⚙ Settings** chooses what is posted: alert timeframes and directions, "signal
ended" messages, charts, the daily method, pattern alerts, the RSI rule, the
outlook and the heartbeat. Choices are saved in `state/settings.json` and
override `config.yaml` from the next scan, with no restart needed.

**ETFs to scan ▾** limits which ETFs are scanned and alerted on. The choice is
remembered.

The dashboard and the scanner communicate only through `state/*.json`. Closing
the dashboard doesn't stop the scanner.

### Web dashboard

Double-click **ETF Scanner (web)** (or run `python scripts/web_dashboard.py`). It
opens `http://127.0.0.1:8765/` in your browser: a small server on this PC only,
not reachable from other machines, that reads the same `state/` files.

- **Top row:** account value (with today's change), open P&L, cash, bearish 4h
  setups and signals. Account value and cash come from the Webull sync (section 6).
- **Big chart:** the account value over time, or any ETF as candles (15m, 1h, 2h,
  4h, 1D) with Bollinger Bands, volume and RSI 7/14, StochRSI and MACD panels, plus
  what the scanner sees on them: pattern lines with their targets and breakout
  markers, the long channel / wedge, the latest swing setup with its stop and
  target, open daily gaps and a 4h setup's stop and target. Bollinger, Indicators
  and Drawings switch each layer off. Wheel zooms, drag pans, double-click resets.
  Click a chip or a card to switch ETF.
- **Bearish 4h setups:** one card per setup with entry, stop, target, the inverse
  fund, its size, and warnings when you hold the long fund or the ticker is weak.
- **Watchlist:** every ETF, most active first, with a sparkline and which way each
  timeframe leans.
- **Right side:** your positions with P&L and whether the 4h chart is with or
  against you, then the Alert feed (click an item for the full message).

Above the cards, **Start**, **Pause / Resume**, **↻ Restart** and **Scan now** work
like the desktop window's buttons, and a yellow bar says when the scanner is
running older code than what's on disk. **ETFs to scan ▾** and **⚙ Settings**
are the same choices as the desktop window (same files, so either window can
change them). The right side also has a form to add positions by hand (× removes
them; Webull ones can only be closed in Webull) and **Check before buying**.
Signals that ended today are listed under the setups.

The other tabs: **Back-test scorecard** (every rule, EDGE / WEAK EDGE / NO EDGE),
**20 MA moves** (how far price came back to the 20 MA after each SIGNAL) and
**Health** (process, Windows task, data source, Slack, Webull sync, last scan
errors, and the end of the log). The page refreshes every 5 seconds. Another port: `--port 8766`.

## 11. Configuration

Everything lives in [`.claude/skills/etf-signal-scanner/config.yaml`](.claude/skills/etf-signal-scanner/config.yaml),
and every setting is commented there. After editing on the PC, restart the
scheduled task. The main settings:

| Setting | Default | What it does |
|---|---|---|
| `interval_minutes` | 15 | minutes between scans |
| `market_hours_only` | true | skip scans outside 04:00-20:00 ET (09:30-16:00 without extended hours) |
| `data.source` / `fallback_source` | webull / yfinance | where candles come from |
| `data.source_schedule` | Alpaca 04:00–09:30 and 16:00–20:00 | a different source for part of the day (ET) |
| `data.alpaca_feed` / `alpaca_history_days` | iex / 120 and 730 days | Alpaca feed and how much history each scan downloads |
| `data.timeframes` | `[1h, 2h, 4h, 1d]` | charts for the long rules |
| `data.include_prepost` | true | include pre-market and after-hours candles |
| `data.closed_bars_only` | false | false = judge the still-forming candle too |
| `rules.rsi` / `rules.stochrsi` | 30 / 70 | oversold / overbought levels |
| `rules.rsi.require` | all | `all` = RSI 7 and 14 both past the level (what the back-tests used); `lead` = RSI 7 past 30/70 with RSI 14 past 40/60; `any` |
| `rules.macd` | 2 / 2 / 1 | converging bars / lookahead bars / bars since cross |
| `rules.bollinger.mode` / `counts` | touch / true | touch, close or cross; whether the band is a condition or information only |
| `rules.signal_min_conditions` / `watch_min_conditions` | 4 / 3 | conditions needed for SIGNAL / WATCH |
| `rules.bearish_vix` | off | VIX range for the original bearish rules |
| `multi_timeframe_short` | on, `[1h,2h,3h]`, 2, 2, 16 | quick-short: charts, conditions per chart, charts needed, VIX limit |
| `slack.levels` | `[SIGNAL, WATCH]` | which levels of the main rules post |
| `slack.alert_timeframes` / `alert_directions` | all four / `[bull]` | which timeframes and directions post (also in Settings) |
| `slack.lost_messages` / `lost_after_scans` | true / 2 | "signal ended" messages |
| `slack.charts` | true | chart images (needs the bot token) |
| `heartbeat` | on, every 30 min, `#heartbeat` | the "alive" post |
| `daily_method` | on | the daily long method |
| `outlook` | on, 08:00 | the morning outlook |
| `pattern_alerts` | on, 1h / 4h / daily | pattern, setup and gap alerts, and whether NO EDGE ones are listed |
| `ma_moves` | on | 20 MA move tracking |
| `slack.long_requires_4h_lean` | true | the 4h-lean filter |
| `slack.status_messages` | true | started, stopped, data-problem notices |
| `positions.loss_alert_pct` / `repeat_every_pct` | 10 / 10 | position loss alerts |
| `universe` | 30 ETFs | `{underlying, name, bull: {FUND: 3}, bear: {FUND: -3}}` |

## 12. Backtesting, and why the rules are what they are

`backtest.py` is a **walk-forward** test:

1. Candles are fed in oldest first, one at a time.
2. After each candle, the scanner's own `evaluate_direction` judges it, seeing
   only that candle and the ones before it.
3. A new setup becomes a trade: buy the fund the alert points to at the next
   candle's open.
4. The trade is then exited after fixed holding times (4h, 1 day, 3 days, or 3
   days with a −10% stop), minus a 10 bps round-trip cost (`--cost-bps`).
5. Trades are counted one at a time per fund: no new trade while one is open.

`--verify` checks at random points that recomputing everything from the
truncated history gives the same answer, which proves there is no look-ahead.
Yahoo only serves hourly candles for about 2 years, so intraday tests cover
about 2 years; daily tests cover `--years`.

```bash
python scripts/backtest.py --tickers SOXX,SPY,QQQ --years 3 --verify 25
```

Results go to `analysis/backtest/`, which is git-ignored.

The PC's back-tests are in the other `backtest_*.py` scripts:

| Script | What it tests |
|---|---|
| `backtest_signals.py` | the signal rules |
| `backtest_patterns.py` | chart patterns |
| `backtest_structures.py` | swing setups and weekly channels |
| `backtest_gaps.py` | gaps |
| `backtest_exits.py` | the daily method and its exits |
| `backtest_outlook.py` | the morning outlook |
| `backtest_filters.py`, `backtest_method.py` | filters, and your own MACD / Bollinger method |
| `backtest_down_moves.py` | bearish filter variants on all 30 ETFs, in-sample vs out-of-sample (the 4h bearish setup) |

They write `backtest_edges.json`, the table behind the EDGE / NO EDGE tags.
`replay_check.py` confirms they have no look-ahead.

The rule changes came from these findings (SOXX, SPY, QQQ, 2024-2026, regular
hours, trading the 3x funds, after costs):

- **Longs:** 4/4 SIGNALs were rare and weak. 3/4 WATCH plus the **4h-lean filter**
  was the best long setup, at about +1.4-1.7% a trade. Holding past +3% while
  momentum continues helped (about +1.75%). Tight stops hurt badly: −1% was
  disastrous, and −5% and −10% stops also lowered returns.
- **Shorts with the original rules lost money**, with or without trend filters.
  Shorting into strength in a rising market got run over.
- **The quick-short rule** (1h/2h/3h, "short" tier, VIX ≤ 16) made 98 trades: 76%
  won, +0.82% average, worst −6.5%. VIX 16 was the best cut-off in a sweep and
  held up on later data (2026: +1.38%). With VIX above 16 it lost. The "strong"
  tier was negative, and a 1h/2h/4h version was weaker.
- Using the quick-short style rule for **longs** (SPXL, SOXL, TQQQ) was weaker than
  the existing long rules, so longs kept the original rules.
- The **MACD-not-turning** split is in section 4.4.
- **4h bearish setup** (`backtest_down_moves.py`, all 30 ETFs, daily 10 years and
  hourly about 2 years, underlying prices, no costs): 3 of 4 bearish conditions on a
  completed 4h candle that closed red or rejected the upper band fell within 2
  days 61-63% of the time out of sample, vs 51% for random entries (about −0.8%
  on the underlying on average). It worked on cyclicals and commodities (oil,
  energy, banks, homebuilders, retail) and **lost on QQQ, SPY, IWM and tech/growth
  ETFs**, which matches the finding above that shorting the index ETFs into
  strength gets run over. Bearish setups on the daily chart showed no edge.

Past results on three ETFs over about two years don't guarantee anything.
Market regimes change.

## 13. Files in this repo

```
.claude/skills/etf-signal-scanner/
  SKILL.md              instructions Claude follows for /etf-signal-scanner
  config.yaml           every setting (rules, data, Slack, alerts, universe)
  backtest_edges.json   back-test verdicts behind the EDGE / NO EDGE tags
  docs/guide.html       the illustrated guide opened by the dashboard's ? Guide button
  requirements.txt      Python packages (requirements-dev.txt adds pytest)
  scripts/
    scan.py             the scanner: data, indicators, rules, state, Slack, positions, --loop
    webull_source.py    Webull OpenAPI candles (login, batching, UTC times)
    alpaca_source.py    Alpaca candles (30-minute bars built into 1h-4h, feeds, keys)
    dashboard.py        Tk dashboard;  chart.py: candle chart window;  snapshot.py: Slack chart images
    web_dashboard.py    browser dashboard (web/index.html), served on 127.0.0.1 only
    dashboard_core.py   what both dashboards share: Settings, scorecard, check, positions, task
    pattern_alerts.py   pattern / setup / gap alerts  (patterns.py, setups.py, gaps.py, trendlines.py)
    edges.py            reads backtest_edges.json: EDGE / WEAK EDGE / NO EDGE
    daily_method.py     daily long method;  market_outlook.py: morning outlook;  ma_moves.py: 20 MA moves
    backtest.py         walk-forward backtest of the long / short alert rules (section 12)
    backtest_*.py       the PC's back-tests;  replay_check.py: look-ahead check;  pattern_gallery.py
  tests/test_scanner.py tests for the pattern / edge / feed code
tests/test_scanner.py   tests for the scanner, rules, alerts, state, loop, positions, dashboard
windows/
  README.md             step-by-step PC install
  install.ps1 / status.ps1 / uninstall.ps1
  etf-scanner.ico
```

## 14. Files it creates on your machine (git-ignored)

All of these live under `.claude/skills/etf-signal-scanner/`:

| Path | Contents |
|---|---|
| `state/last_scan.json` | active triggers, used to decide what's new |
| `state/status.json` | stopped-for-the-day and data-failure flags, so each notice is posted once |
| `state/dashboard.json` | heartbeat and last scan, for the dashboard |
| `state/control.json` | pause, scan-now and ETF-list requests from the dashboard |
| `state/account.json` | last Webull sync: account value, cash, and its history for the web chart |
| `state/positions.json` / `position_alerts.json` | your positions, and which loss levels were already posted |
| `slack_webhook_url.txt` | the webhook URL (secret) |
| `webull_credentials.yaml` | Webull App Key and Secret (secret) |
| `alpaca_credentials.yaml` | Alpaca API key ID and secret (secret) |
| `state/settings.json` | choices made in the dashboard's Settings (override config.yaml) |
| `state/alert_feed.jsonl` | every Slack post, for the Alert feed tab |
| `state/pattern_alerts.json`, `daily_method.json`, `outlook.json`, `ma_moves.json` | what each alert type already posted or is following |
| `state/scanner.lock` | stops two scanners running at once |
| `slack_bot_token.txt` / `slack_heartbeat_webhook_url.txt` | bot token for chart images / #heartbeat webhook (secrets) |
| `logs/scanner.log`, `logs/ma_moves.csv` | the scanner's log; finished 20 MA moves |
| `.venv/` | the Python environment on the PC |

`analysis/` (backtest output and any personal trade analysis) is also
git-ignored. Keep personal P&L out of the repo.

## 15. Tests

```bash
pip install -r .claude/skills/etf-signal-scanner/requirements.txt pytest
python -m pytest -q tests                                        # scanner, rules, alerts, dashboard
cd .claude/skills/etf-signal-scanner && python -m pytest -q tests  # pattern / edge / feed code
# dashboard tests need a display (on Linux: xvfb-run -a python -m pytest -q tests)
```

The tests run offline: VIX and market data are stubbed.

## 16. Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| Slack quiet during scan hours, no "stopped" message | The PC is off, asleep or offline. Run `windows\status.ps1` and read `logs\scanner.log`. |
| Several "ETF scanner started" in a row | It's crashing. Check the end of the log. |
| "Webull data unavailable" | The login expired (about every 2 weeks): press **Connect Webull** and approve it in the Webull app. Or there's no OpenAPI market-data subscription. Meanwhile it uses Yahoo. |
| No quick-short alerts for days | VIX is above 16 (by design), or VIX couldn't be fetched (see the errors in the log or the JSON). |
| A long setup on the dashboard but nothing in Slack | The 4h chart didn't lean your way, or the trigger isn't new. |
| Every alert posted twice | A Claude Code loop and the PC are both running. Stop one. |
| `git pull` says "Already up to date" but nothing changed | The PC is on another branch: `git checkout claude/stock-analysis-skill-mrenzx`, then `git pull`. |
| Alerts arrive without a chart | No Slack bot token, or the bot isn't in the channel. See `windows/README.md`. |
| Settings change has no effect | `config.yaml` edits need **Restart**. Dashboard Settings apply from the next scan, and they override `config.yaml`. |

## 17. Limitations

- US market hours are hard-coded (Eastern Time). NYSE full-day holidays are
  skipped by rule; early 1 PM closes and one-off closures aren't known.
- Pre-market and after-hours volume is thin, so extended-hours readings are
  noisier.
- Webull's API has no index data, so VIX always comes from Yahoo.
- Check each fund's leverage with your broker. Issuers sometimes change, close or
  reverse-split funds, so the universe may need updating.
- The backtests cover SOXX, SPY and QQQ over about two years. Other ETFs use the
  same rules but weren't tuned.
