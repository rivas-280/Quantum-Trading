# Run the ETF scanner on a Windows PC

This sets the scanner up to run on its own, around the clock, without Claude:
it starts when the PC boots (even if nobody logs in), restarts itself if it
crashes, scans every 15 minutes from 04:00 to 20:00 ET on weekdays, and posts
to `#etf-scanner` in Slack.

**Needs:** Windows 10 or 11, an always-on internet connection, about 500 MB of
disk, and an administrator account. About 15 minutes the first time.

## 1. Create a Slack webhook (about 2 minutes)

The scanner posts through a Slack "incoming webhook", a private URL that can
post into one channel.

1. Go to <https://api.slack.com/apps> and click **Create New App → From scratch**.
2. Name it `ETF Scanner`, pick the **Ethereal Exchange** workspace, click **Create App**.
3. In the left menu click **Incoming Webhooks** and switch it **On**.
4. Click **Add New Webhook to Workspace**, choose **#etf-scanner**, click **Allow**.
5. Copy the webhook URL (it starts with `https://hooks.slack.com/services/`).
   Treat it like a password: anyone with it can post to the channel.

## 1a. Chart images in alerts (optional)

Webhooks can only post text. For each new SIGNAL alert to come with a chart
(candles, Bollinger Bands, volume, RSI, StochRSI and MACD, signal candle
highlighted), the scanner needs the Slack app's **bot token**:

1. In <https://api.slack.com/apps> open **ETF Scanner** → **OAuth & Permissions**.
2. Under **Scopes → Bot Token Scopes** add `files:write` and `chat:write`.
3. Click **Reinstall to Workspace** (top of the page) → **Allow**.
4. Copy the **Bot User OAuth Token** (starts with `xoxb-`). Treat it like a password.
5. In Slack, make sure the app is in `#etf-scanner` (and `#heartbeat`): in the
   channel type `/invite @ETF Scanner`.

The installer asks for it (typed hidden) and posts a test chart. Or save it in
`.claude\skills\etf-signal-scanner\slack_bot_token.txt` (git-ignored), check it with
`.venv\Scripts\python.exe scripts\scan.py --test-chart SPY:1h` in the skill folder,
then press **Restart** in the dashboard. With the token, heartbeats also go to
`#heartbeat` through the bot (no second webhook needed). If an upload ever fails
the alert is posted as text instead.

## 1b. Webull market data (optional, recommended)

The scanner reads candles from Webull's OpenAPI, so its 1h / 2h / 4h / daily
candles match the Webull app. Without it (or whenever Webull fails) it uses
Yahoo Finance and says so in Slack and on the dashboard. You need, in your
Webull account:

1. **Approved OpenAPI access** and an **App Key + App Secret** (Webull's
   developer portal: <https://developer.webull.com>, "Getting Started").
2. An active **OpenAPI market-data subscription for US stock quotes**
   (e.g. Nasdaq Basic, non-display). This is separate from any market-data
   subscription in the Webull app or Webull Desktop; without it Webull answers
   `MARKET_DATA_NOT_SUBSCRIBED`.

The installer asks for the App Key and Secret (the secret is typed hidden) and
saves them in `.claude\skills\etf-signal-scanner\webull_credentials.yaml`, which is
git-ignored. Webull then asks you to **approve the login in the Webull app**;
that approval lasts about two weeks. When it runs out, Slack gets a
"Webull data unavailable" notice: open the dashboard, press **Connect Webull**,
and approve the request in the Webull app.

## 1c. Alpaca market data (optional)

Alpaca is another candle source. Its API is simple and doesn't need a login
approved every two weeks. You need an Alpaca account; free paper-trading API
keys work for market data:

1. Log in at <https://app.alpaca.markets>, switch to **Paper Trading**, and under
   **API Keys** click **Generate New Keys**. Keep the window open.
2. In PowerShell, in the Quantum-Trading folder, run
   ```powershell
   .claude\skills\etf-signal-scanner\.venv\Scripts\python.exe -m pip install alpaca-py
   .claude\skills\etf-signal-scanner\.venv\Scripts\python.exe .claude\skills\etf-signal-scanner\scripts\scan.py --alpaca-keys
   ```
   Paste the **Key ID**, then the **Secret Key** (it isn't shown as you paste). It
   tests them and saves them in `alpaca_credentials.yaml` (git-ignored) only if they work.
3. Press **Restart** in the dashboard. `config.yaml` already uses Alpaca for the
   pre-market (04:00-09:30 ET) and after-hours (16:00-20:00), and Webull for
   09:30-16:00 (`data.source_schedule`). Without saved Alpaca keys those hours
   fall back to Yahoo Finance, and Slack says so once.

The free plan offers two feeds (`data.alpaca_feed`): `iex` (the default) is real time
but only counts trades on the IEX exchange, so prices track the market closely while
volume is a small share; `delayed_sip` covers every exchange but is 15 minutes late.
`sip` (every exchange, real time) needs Alpaca's paid data plan. If Alpaca fails, the
scanner falls back to Yahoo Finance and says so in Slack, as with Webull.

## 2. Get the code onto the PC

Either:

- **With Git:** open PowerShell and run
  ```powershell
  winget install -e --id Git.Git        # if you don't have Git yet
  cd $HOME
  git clone -b claude/stock-analysis-skill-mrenzx https://github.com/rivas-280/quantum-trading.git Quantum-Trading
  ```
- **Without Git:** on GitHub open the repository, switch to the branch
  `claude/stock-analysis-skill-mrenzx`, click **Code → Download ZIP**, and unzip
  it to a permanent place such as `C:\Users\<you>\Quantum-Trading`.

Keep the folder where it is afterwards: the scheduled task points at it.

## 3. Run the installer

1. Click Start, type **PowerShell**, right-click **Windows PowerShell → Run as administrator**.
2. Go to the folder and run the installer:
   ```powershell
   cd $HOME\Quantum-Trading
   powershell -ExecutionPolicy Bypass -File .\windows\install.ps1
   ```
3. Answer its prompts:
   - If Python isn't installed it offers to install it; afterwards it asks you to
     open a new Administrator PowerShell and run the installer again.
   - Paste the webhook URL from step 1. A test message appears in `#etf-scanner`.
   - It then posts a heartbeat test through the same webhook. Check it landed in
     `#heartbeat` (see *What gets posted to #heartbeat* if it went to `#etf-scanner`).
   - Enter your Webull App Key and App Secret (or press Enter to skip), then approve
     the login request in the Webull app.
   - Choose whether to stop the PC sleeping while plugged in (recommended: yes).

When it finishes you'll see **ETF scanner started** in `#etf-scanner`, and an
**ETF Scanner** icon on the Desktop and in the Start menu.

## The dashboard

Double-click **ETF Scanner** on the Desktop to open the dashboard:

- **Status**: Running / Scanning now / Paused / Not running, with the scan hours.
- **Last check**: when the scanner last checked and what happened (scanned,
  outside scan hours, paused, failed), plus when the next check is due.
- **Last market scan**: the results of the most recent real scan. A *Signals and
  watches* table shows which leveraged ETF to look at, and an *All ETFs* table
  shows every ETF on 1h / 2h / 4h / daily (▲ / ▼ = bullish / bearish setup with
  conditions met, ↑ / ↓ = which way the current candle leans). Signal rows are
  green (bullish) or red (bearish), watches yellow. Signals that ended today are
  listed underneath in grey, with the time they ended and any timeframe still signaling.
- **Charts**: double-click any ETF (in either table) to open its candlestick
  chart: candles with Bollinger Bands (20, 2) and volume, plus RSI (7, 14),
  StochRSI (3, 3, 14, 14) and MACD (8, 21, 5) panels with the 30/70 levels
  marked. Pick **15m / 1h / 2h / 4h / 1D** at the top right (or keys 1-5);
  mouse wheel zooms, dragging pans, **Home** jumps back to the latest candle, and
  hovering shows the values under the cursor. The line under the price shows
  the scanner's verdict on the current candle (which of the 4 conditions are
  met). A chart opened from a signal starts on the timeframe that triggered it.
- **20 MA moves**: after each new SIGNAL the scanner follows price on the timeframe
  that triggered and measures the move back toward the 20 MA (the middle Bollinger
  band): how much of the way it got (% of the distance from the alert price to the
  20 MA; 100% = reached it), whether and after how many candles it reached it, and
  how far it went the other way first. A move ends when a candle reaches that
  candle's 20 MA, or after 20 candles without it (`ma_moves: max_bars` in
  `config.yaml`). The row shows how many signals reached the 20 MA so far; the
  **20 MA moves** button opens the hit rate per setup and timeframe and every move.
  Each finished move is also a row in `logs\ma_moves.csv` (opens in Excel), and the
  scanner log gets a "20 MA move started / finished" line.
- **Data**: where the last scan's candles came from (Webull or Yahoo Finance, and
  why Webull wasn't used), and until when the Webull login is valid. **Connect
  Webull** renews the login: approve the request that appears in the Webull app.
- **⚙ Settings**: choose which timeframes (1h / 2h / 4h / daily) and directions
  (bullish / bearish) post signal alerts, the daily long method and its
  take-profit note, chart images, "signal ended" messages, the RSI rule (both RSI 7
  and 14, the default the back-tests used / RSI 7 leads / either), the morning
  outlook and the heartbeat. Saved in
  `state\settings.json`; the scanner picks them up at its next scan, no restart.
  **Reset to config.yaml** drops your choices.
- **Start scanner**: resumes a paused scanner, or starts the scheduled task if it
  isn't running. **Pause**: stops scanning and alerts until you press Start (it
  stays paused across reboots). **Scan now**: runs a full scan straight away, even
  outside scan hours. **Restart**: stops the scanner cleanly and starts it again,
  so it picks up new code or `config.yaml` changes (no PowerShell needed; Slack
  gets "restarting" then "started"). Keep the dashboard open until it says it's
  starting again; if you close it mid-restart the scanner comes back within 15
  minutes on its own. **Open log**: opens `scanner.log`.
- **Check before buying** (tab *Check & positions*): type a fund (e.g. `SOXL`, or `SOXS` for the short side)
  and press **Check**. It looks at the fund's underlying (SOXX for both) on the last
  completed regular-hours 4h candle and says whether it leans your way (green),
  against you (red) or neither (amber), with the numbers. Typing the ETF itself
  (`SPY`) checks a long position. It's a filter to help avoid fighting the 4h chart,
  not a buy signal.
- **My positions** (same tab): when you buy, add the fund, the price you paid and (optionally)
  the number of shares, then press **Add position**. Every scan the scanner prices it
  (pre-market and after-hours included) and shows the change, P&L, how long you've
  held it and which way its 4h chart leans. When a position is down 10% from what
  you paid it posts a warning to Slack, then again at -20%, -30% and so on.
  Nothing is sold automatically. When you sell, select it and press **Remove
  selected (sold)**. The levels are `positions:` in `config.yaml`.
- **ETFs to scan ▾** (top right): opens a checklist of every ETF in `config.yaml`. Tick the ones
  you care about and press **Apply**. The scanner switches within a few seconds: it
  only scans, and only posts Slack alerts for, the ticked ones, and the table shows
  just those. The choice is remembered across restarts; tick everything (**Select
  all**) to go back to the full list. Slack gets a one-line note when the list changes.

Slack keeps working exactly as before: the background scanner does all the
posting, whether or not the dashboard is open, and it also posts when it's paused
or resumed. Closing the dashboard doesn't stop the scanner.

## Day to day

| To... | Run (in the Quantum-Trading folder) |
|---|---|
| See the status, last scan, start / pause | Double-click **ETF Scanner** on the Desktop |
| Check it's running (text) | `powershell -ExecutionPolicy Bypass -File .\windows\status.ps1` |
| See how often signals reached the 20 MA | **20 MA moves** in the dashboard, or `.venv\Scripts\python.exe scripts\scan.py --ma-moves` in the skill folder |
| Read the log | `Get-Content .claude\skills\etf-signal-scanner\logs\scanner.log -Tail 40` |
| Renew the Webull login | Press **Connect Webull** in the dashboard, approve in the Webull app (or `.venv\Scripts\python.exe scripts\scan.py --webull-login` in the skill folder) |
| Change settings | Edit `.claude\skills\etf-signal-scanner\config.yaml`, then press **Restart** in the dashboard |
| Update the code | `git pull`, then press **Restart** in the dashboard (or download the ZIP again and run `install.ps1` again) |
| Remove it | `powershell -ExecutionPolicy Bypass -File .\windows\uninstall.ps1` (as admin) |

## What gets posted to #etf-scanner

- **ETF scanner started**: every time the program starts (boot, crash restart,
  reinstall). Several of these in a row means it's crashing; check the log.
- **Long alerts** (green): a new 3-of-4 (WATCH) or 4-of-4 (SIGNAL) bullish setup on
  any of 1h / 2h / 4h / daily, posted only when the ETF's last completed 4h candle
  leans the same way (the alert shows that line), with a chart of the timeframe that
  triggered if a bot token is saved (see 1a). On their own, 1h/2h setups did no
  better than a random candle; with the 4h-lean filter, longs made about +1.5% a trade
  on the 3x fund (SOXX/SPY/QQQ, 2024-2026). A ⏳ line warns when MACD hasn't turned
  yet (the dip may keep falling). Timeframes and directions are in **Settings**.
- **Quick short setup (experimental)** (red): overbought (RSI / StochRSI / MACD) on at
  least 2 of the 1h, 2h and 3h charts while VIX is 16 or lower, pointing to the
  inverse fund as a quick trade (`multi_timeframe_short` in `config.yaml`). The old
  bearish rules aren't posted: they lost money in testing.
- **Daily long method** (your daily-MACD routine, back-tested on 30 ETFs):
  - :seedling: **Daily long setup**: on a finished daily candle, the MACD is about
    to cross up (or just did), RSI 7 crossed above RSI 14, StochRSI K crossed above
    D, and RSI / StochRSI were oversold in the last 3 days.
  - :white_check_mark: **Entry confirmed**: within 3 trading days, a finished 4h
    candle with StochRSI K crossing above D while the 1h RSI 7 is above RSI 14
    (no confirmation in time: the setup expires without a message).
  - :large_yellow_circle: **Consider taking profit**: the daily StochRSI turns
    down (K below D) after the daily was overbought.
  - :checkered_flag: **Exit**: the daily MACD crosses back down, with the % since
    entry and the peak; or :x: **setup failed** if the MACD never crossed up
    within 5 days.
  In the back-test, entering on the 4h confirmation won 45% of trades and averaged
  +1.8% on the underlying (the move peaked at +6.6% on average) held until the
  MACD turned back (83 trades, Dec 2023 - Nov 2026, no costs). Turn it or the
  take-profit note off in **Settings**; details in `config.yaml` → `daily_method`.
- **SIGNAL ended** alerts: when an ETF that was alerted loses its signal on a
  timeframe (gone for 2 scans in a row, about 30 minutes, so a live candle
  dipping out for one scan doesn't post). It says which conditions stopped being
  met, whether the signal is still on another timeframe, and shows the same table.
  If the signal comes back later it's posted as new again. Turn these off with
  `slack: lost_messages: false` in `config.yaml`, or change `lost_after_scans`.
- **Morning market outlook** (weekdays, 08:00 ET): one message on the broad
  market (SPY, QQQ, IWM, DIA). Pullback risk is how many of four warning signs
  are on: 2+ indexes below their 10-month average, VIX stress (above VIX3M,
  20%+ above its 20-day average, or 25+), credit tightening (HYG vs IEF), and the
  weekly bearish on all four. :large_green_circle: LOW (0-1) / :large_yellow_circle:
  ELEVATED (2) / :red_circle: HIGH (3-4, "potential substantial pullback"). In a
  2013-2026 back-check a 10%+ SPY drop followed within 3 months on about 10-14%
  of LOW days, 18% of ELEVATED and 28-32% of HIGH days (15% overall); the message
  quotes these odds. Each index also shows its weekly state and, when it's there,
  a monthly overbought reading (shown for context only: on its own it didn't
  predict drops) or a :large_blue_circle: monthly bottom forming (WATCH / STRONG).
  With the bot token it comes with a monthly chart. Run it any time with
  `scan.py --outlook` (add `--post-slack` to post it); re-run the back-check with
  `scripts\backtest_outlook.py`. Settings: `outlook:` in `config.yaml`.
- **Stopped for the day**: after 20:00 ET, with the time scans resume.
- **Isn't getting market data / data is back**: if half or more of the ETFs fail to download.
- **Webull data unavailable / Webull data is back**: when the scanner has to fall
  back to Yahoo Finance (with the reason and the fix), and when Webull works again.
- **ETF scanner paused / resumed**: when you press Pause or Start in the dashboard.
- **SOXL position down 10.4%**: when a position in **My positions** passes -10% (then -20%, -30%...),
  with which way its 4h chart leans.
- **⏳ MACD line**: a long or short alert gets an extra ⏳ line when MACD hasn't started turning yet
  (long: on the chart that triggered; short: on any of the 1h / 2h / 3h charts), meaning the move may run
  further before it reverses. In testing those trades still made money but did worse.
- **ETF scanner now watching N of 30 ETFs**: when you change the list under **ETFs to scan** in the dashboard.
- **ETF scanner stopped**: when it's closed normally or uninstalled.

It can't post if the PC loses power or internet, or is switched off. If
`#etf-scanner` goes quiet during scan hours with no "stopped" message, check the PC.

## What gets posted to #heartbeat

A one-line "ETF scanner alive" message as soon as the scanner starts (right after
its first check), then every 30 minutes on the clock (:00 and :30), day and night, including when it's paused or outside scan hours. It shows
the last scan (time, ETFs, signals, errors, Webull or Yahoo data) and the next
check: :green_heart: = running normally, :yellow_heart: = paused from the
dashboard, :broken_heart: = the last check failed (with the error). **If
`#heartbeat` misses a post, the scanner or the PC is down.** The dashboard's
Slack line shows when the last heartbeat went out. Change the interval with
`heartbeat: every_minutes` in `config.yaml`, or turn it off with
`heartbeat: enabled: false`.

It uses the same webhook as the alerts and asks Slack for `#heartbeat`. A webhook
made with a Slack app always posts to the channel it was created for, so if the
heartbeat shows up in `#etf-scanner` instead: add a second webhook to the app for
`#heartbeat` (**Incoming Webhooks → Add New Webhook to Workspace**) and save its URL
in `.claude\skills\etf-signal-scanner\slack_heartbeat_webhook_url.txt`
(git-ignored), then restart the scanner. That one is used for heartbeats from then on.

## Notes

- The task runs as your Windows user with "run whether user is logged on or not",
  without storing your password. If you change your Windows password, nothing
  needs to change.
- Every 15 minutes Task Scheduler also checks the scanner is running and starts it
  if not, so a crash is never down for more than 15 minutes.
- The log grows by roughly 10 MB a month; delete `scanner.log` whenever you like.
- Once this is running, the copy that runs inside Claude Code should be stopped,
  or every alert is posted twice.
