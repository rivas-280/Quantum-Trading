#!/usr/bin/env python3
"""ETF Signal Scanner dashboard: a small desktop window that shows whether the
scanner is running, what it found the last time it checked, and lets you
start / pause it or run a scan right away.

The scanning itself (and every Slack post) is done by the background scanner,
`scan.py --loop --post-slack`, which on Windows runs as the scheduled task
"ETF Signal Scanner". This window only talks to it through two files in
state/: it reads dashboard.json (written by the scanner) and writes
control.json (read by the scanner every few seconds). Closing the window does
not stop the scanner.

    pythonw dashboard.py        (the installer puts an "ETF Scanner" shortcut on the desktop)
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
import uuid
from pathlib import Path
from tkinter import messagebox, ttk
from zoneinfo import ZoneInfo

import chart
import ma_moves

SKILL_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = SKILL_DIR.parent.parent.parent
CONTROL_FILE = SKILL_DIR / "state" / "control.json"
DASHBOARD_FILE = SKILL_DIR / "state" / "dashboard.json"
LOG_FILE = SKILL_DIR / "logs" / "scanner.log"
SCAN_SCRIPT = SKILL_DIR / "scripts" / "scan.py"
SETTINGS_FILE = SKILL_DIR / "state" / "settings.json"     # read by scan.py at every scan
CONFIG_FILE = SKILL_DIR / "config.yaml"
POSITIONS_FILE = SKILL_DIR / "state" / "positions.json"     # the "My positions" list (read by the scanner)
WEBULL_LOGIN_FILE = SKILL_DIR / "state" / "webull_login.json"
WEBULL_TOKEN_FILE = SKILL_DIR / "state" / "webull_token" / "token.txt"
SOURCE_NAMES = {"webull": "Webull", "alpaca": "Alpaca", "yfinance": "Yahoo Finance", "yahoo": "Yahoo Finance", "csv": "CSV files"}
ICON_FILE = REPO_DIR / "windows" / "etf-scanner.ico"
TASK_NAME = "ETF Signal Scanner"
ET = ZoneInfo("America/New_York")
REFRESH_MS = 3000
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

GREEN, RED, AMBER, BLUE, GREY = "#1a7f37", "#cf222e", "#9a6700", "#0969da", "#57606a"


# ---------------------------------------------------------------- files
def read_json(path: Path) -> dict:
    for _ in range(3):
        try:
            return json.loads(path.read_text())
        except FileNotFoundError:
            return {}
        except (OSError, json.JSONDecodeError):
            time.sleep(0.05)       # being replaced this instant; try again
    return {}


def write_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2))
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    raise OSError(f"Couldn't write {path}")


def read_positions() -> list[dict]:
    return [p for p in (read_json(POSITIONS_FILE).get("positions") or []) if isinstance(p, dict)]


def write_positions(positions: list[dict]) -> None:
    write_atomic(POSITIONS_FILE, {"positions": positions})


def parse_position(ticker: str, price: str, shares: str) -> tuple[dict | None, str]:
    """Validate the My positions form: (position, "") or (None, what's wrong)."""
    t = ticker.strip().upper()
    if not t or len(t) > 10 or not all(ch.isalnum() or ch in ".-" for ch in t):
        return None, "Enter the fund's ticker, e.g. SOXL."
    try:
        entry = float(price.strip().lstrip("$").replace(",", ""))
    except ValueError:
        entry = 0
    if not math.isfinite(entry) or entry <= 0:          # also rejects "nan" / "inf"
        return None, "Enter the price you paid per share, e.g. 45.84."
    qty = None
    if shares.strip():
        try:
            qty = float(shares.strip().replace(",", ""))
        except ValueError:
            qty = 0
        if not math.isfinite(qty) or qty <= 0:
            return None, "Shares must be a positive number (or leave it empty)."
        qty = int(qty) if qty.is_integer() else qty
    opened = now_et().isoformat(timespec="seconds")
    # unique even for two entries of the same fund in the same second
    return {"id": f"{t}-{opened}-{uuid.uuid4().hex[:6]}", "ticker": t, "entry": entry, "shares": qty,
            "opened": opened}, ""


def position_rows(saved: list[dict], priced: list[dict]) -> list[dict]:
    """The list you saved, with the scanner's latest prices where it has them."""
    by_id = {r.get("id"): r for r in priced or []}
    out = []
    for p in saved:
        r = by_id.get(p.get("id"), {})
        out.append({**p, **{k: r.get(k) for k in ("price", "change_pct", "pnl", "held", "alerted", "lean", "error")}})
    return out


def position_values(r: dict) -> tuple:
    money = lambda v: f"${v:,.2f}" if isinstance(v, (int, float)) else ""
    if r.get("error"):
        now, change = "price unavailable", ""
    elif r.get("price") is None:
        now, change = "next scan…", ""
    else:
        change_pct = r.get("change_pct")
        now, change = money(r["price"]), (f"{change_pct:+.1f}%" if isinstance(change_pct, (int, float)) else "")
    pnl = r.get("pnl")
    lean = {"with": "with you", "against": "against you", "neutral": "neutral"}.get(r.get("lean"), "")
    return (r["ticker"], money(r["entry"]), now, change,
            (f"+${pnl:,.0f}" if pnl >= 0 else f"−${-pnl:,.0f}") if isinstance(pnl, (int, float)) else "",
            r.get("held") or "", lean, f"alerted at −{r['alerted']:g}%" if r.get("alerted") else "")


def write_control(**changes) -> None:
    """Update control.json. Only this window writes it (the scanner just reads it),
    and Tk runs every handler on one thread, so read-modify-write can't race."""
    data = read_json(CONTROL_FILE)
    data.update(changes)
    write_atomic(CONTROL_FILE, data)


def parse_time(s) -> dt.datetime | None:
    try:
        return dt.datetime.fromisoformat(s).astimezone(ET) if s else None
    except (TypeError, ValueError):
        return None


def now_et() -> dt.datetime:
    return dt.datetime.now(tz=ET)


def ago(t: dt.datetime | None) -> str:
    if not t:
        return ""
    secs = (now_et() - t).total_seconds()
    if secs < 60:
        return "just now"
    if secs < 3600:
        return f"{int(secs // 60)} min ago"
    if secs < 86400:
        h, m = divmod(int(secs // 60), 60)
        return f"{h} h {m} min ago"
    return f"{int(secs // 86400)} day(s) ago"


def when(t: dt.datetime | None) -> str:
    if not t:
        return "never"
    fmt = "%H:%M ET" if t.date() == now_et().date() else "%a %b %d %H:%M ET"
    return t.strftime(fmt)


def scanner_alive(d: dict) -> bool:
    """The scanner refreshes its heartbeat every 30 s while idle; a scan can
    take a few minutes, so allow longer while one is in progress."""
    hb = parse_time(d.get("heartbeat"))
    if not hb or d.get("state") == "stopped":
        return False
    limit = 20 * 60 if d.get("state") == "scanning" else 120
    return (now_et() - hb).total_seconds() < limit


# ---------------------------------------------------------------- scheduled task
# ---------------------------------------------------------------- which ETFs to scan
def load_universe() -> list[dict]:
    """Every ticker config.yaml scans, in its order: [{ticker, name}, ...].
    Normally the scanner hands this over in dashboard.json; this is the fallback
    for when it has never run (importing scan pulls in pandas, so it is slow)."""
    try:
        import scan
        return scan.universe_tickers(scan.load_config(CONFIG_FILE))
    except Exception:              # unreadable config: the dropdown is simply empty
        return []


def chosen_tickers(control: dict, universe: list[dict]) -> list[str] | None:
    """The tickers picked in the dropdown, in config order; None = all of them
    (nothing saved, everything picked, or the saved ones no longer exist)."""
    saved = control.get("tickers")
    if not isinstance(saved, list):
        return None
    wanted = {str(t).strip().upper() for t in saved if str(t).strip()}
    if not universe:               # ETF list not known yet: trust what was saved
        return sorted(wanted) or None
    keep = [u["ticker"] for u in universe if u["ticker"] in wanted]
    return keep if keep and len(keep) < len(universe) else None


def pick_label(selection: list[str] | None, total: int) -> str:
    if not total:
        return f"ETFs to scan: {len(selection)} chosen  ▾" if selection else "ETFs to scan  ▾"
    return f"ETFs to scan: {'all ' + str(total) if not selection else f'{len(selection)} of {total}'}  ▾"


class TickerPicker(tk.Toplevel):
    """The drop-down under the "ETFs to scan" button: a checklist of every ETF
    in config.yaml. Apply saves the choice; the scanner picks it up within
    seconds and only scans (and alerts on) the ticked ones."""

    COLUMNS = 3

    def __init__(self, parent, anchor, universe: list[dict], selection: list[str] | None, on_apply):
        super().__init__(parent)
        self.title("Choose ETFs to scan")
        self.transient(parent)
        self.resizable(False, False)
        self.on_apply = on_apply
        self.universe = universe
        picked = set(selection) if selection else {u["ticker"] for u in universe}
        self.vars = {u["ticker"]: tk.BooleanVar(self, value=u["ticker"] in picked) for u in universe}

        box = ttk.Frame(self, padding=12)
        box.pack(fill="both", expand=True)
        ttk.Label(box, text="Tick the ETFs you want scanned. The others are skipped: no scans, no Slack alerts.",
                  foreground=GREY).grid(row=0, column=0, columnspan=2 * self.COLUMNS, sticky="w", pady=(0, 8))
        rows = -(-len(universe) // self.COLUMNS)           # fill down each column, like a list
        for i, u in enumerate(universe):
            r, c = 1 + i % rows, 2 * (i // rows)           # ticker and name in their own columns so names line up
            ttk.Checkbutton(box, text=u["ticker"], variable=self.vars[u["ticker"]],
                            command=self._count).grid(row=r, column=c, sticky="w", padx=(0, 8), pady=1)
            name = ttk.Label(box, text=u["name"], foreground=GREY)
            name.grid(row=r, column=c + 1, sticky="w", padx=(0, 22))
            name.bind("<Button-1>", lambda e, t=u["ticker"]: self._toggle(t))   # clicking the name ticks it too
        bar = ttk.Frame(box)
        bar.grid(row=rows + 1, column=0, columnspan=2 * self.COLUMNS, sticky="ew", pady=(10, 0))
        ttk.Button(bar, text="Select all", command=lambda: self._set_all(True)).pack(side="left")
        ttk.Button(bar, text="Clear all", command=lambda: self._set_all(False)).pack(side="left", padx=(6, 0))
        self.count_lbl = ttk.Label(bar, text="")
        self.count_lbl.pack(side="left", padx=(14, 0))
        ttk.Button(bar, text="Cancel", command=self.destroy).pack(side="right")
        self.btn_apply = ttk.Button(bar, text="Apply", style="Primary.TButton", command=self._apply)
        self.btn_apply.pack(side="right", padx=(0, 6))
        self._count()

        self.bind("<Escape>", lambda e: self.destroy())
        self.bind("<Return>", lambda e: self._apply())
        self.update_idletasks()                             # open right under the button, kept on screen
        x = min(anchor.winfo_rootx(), max(0, self.winfo_screenwidth() - self.winfo_reqwidth() - 20))
        y = min(anchor.winfo_rooty() + anchor.winfo_height() + 2,
                max(0, self.winfo_screenheight() - self.winfo_reqheight() - 60))
        self.geometry(f"+{x}+{y}")
        try:
            self.grab_set()                                 # modal: one choice at a time
        except tk.TclError:
            pass
        self.focus_set()

    def picked(self) -> list[str]:
        return [u["ticker"] for u in self.universe if self.vars[u["ticker"]].get()]

    def _toggle(self, ticker: str):
        self.vars[ticker].set(not self.vars[ticker].get())
        self._count()

    def _set_all(self, value: bool):
        for v in self.vars.values():
            v.set(value)
        self._count()

    def _count(self):
        n = len(self.picked())
        self.count_lbl.configure(text=f"{n} of {len(self.universe)} selected" if n else "Pick at least one",
                                 foreground=GREY if n else RED)
        self.btn_apply.state(["!disabled"] if n else ["disabled"])

    def _apply(self):
        picked = self.picked()
        if not picked:
            return
        self.on_apply(None if len(picked) == len(self.universe) else picked)
        self.destroy()


# ---------------------------------------------------------------- 4h-lean check before buying
def run_check(ticker: str) -> tuple[dict | None, list[str]]:
    """Runs in a worker thread: (result, text lines) or (None, [error])."""
    try:
        import scan                     # pandas / data sources: loaded on first check only
        c = scan.entry_check(scan.load_config(CONFIG_FILE), ticker)
        return c, scan.entry_check_text(c)
    except Exception as exc:
        return None, [f"Couldn't check {ticker.upper()}: {exc}"]


CHECK_COLORS = {"with": GREEN, "against": RED, "neutral": AMBER}


def task_state() -> str | None:
    """'Running' / 'Ready' / 'Disabled', or None if the task isn't installed."""
    if os.name != "nt":
        return None
    try:
        out = subprocess.run(["schtasks", "/query", "/tn", TASK_NAME, "/fo", "csv", "/nh"],
                             capture_output=True, text=True, timeout=15, creationflags=NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    rows = list(csv.reader(io.StringIO(out.stdout.strip())))
    return rows[0][-1] if rows and rows[0] else None


def run_task() -> tuple[bool, str]:
    if os.name != "nt":
        return False, "Starting the scanner from here only works on Windows (scheduled task)."
    try:
        out = subprocess.run(["schtasks", "/run", "/tn", TASK_NAME],
                             capture_output=True, text=True, timeout=30, creationflags=NO_WINDOW)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    return out.returncode == 0, (out.stdout + out.stderr).strip()


# ---------------------------------------------------------------- table cells
def tf_cell(t: dict | None) -> str:
    if not t:
        return "no data"
    n = t.get("enabled", 4)
    if t.get("bull"):
        return f"▲ {t['bull']} {t['bull_met']}/{n}"
    if t.get("bear"):
        return f"▼ {t['bear']} {t['bear_met']}/{n}"
    if t.get("lean") == "upside":
        return f"↑ {t['bull_met']}/{n}"
    if t.get("lean") == "downside":
        return f"↓ {t['bear_met']}/{n}"
    return f"· {t.get('bull_met', 0)}/{n}"


def row_tag(row: dict) -> str:
    levels = [(a["level"], a["direction"]) for a in row.get("alerts", [])]
    if ("SIGNAL", "bull") in levels:
        return "bull_signal"
    if ("SIGNAL", "bear") in levels:
        return "bear_signal"
    if levels:
        return "watch"
    return "plain"


# ---------------------------------------------------------------- settings
# What the Settings window shows: (dotted key in config.yaml, default if missing).
SETTING_DEFAULTS = {
    "slack.alert_timeframes": ["1h", "2h", "4h", "1d"], "slack.alert_directions": ["bull"], "slack.charts": True,
    "slack.lost_messages": True, "daily_method.enabled": True, "daily_method.take_profit_note": True,
    "rules.rsi.require": "lead", "outlook.enabled": True, "heartbeat.enabled": True,
    "pattern_alerts.enabled": True, "pattern_alerts.no_edge": False, "pattern_alerts.no_edge_1h_at_close": True,
}


def _dig(cfg: dict, key: str, default):
    node = cfg
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def config_defaults() -> dict:
    """The values in config.yaml (what 'Reset' goes back to)."""
    try:
        import yaml
        cfg = yaml.safe_load(CONFIG_FILE.read_text()) or {}
    except Exception:
        cfg = {}
    return {k: _dig(cfg, k, v) for k, v in SETTING_DEFAULTS.items()}


def current_settings() -> dict:
    """config.yaml with the saved Settings on top."""
    saved = read_json(SETTINGS_FILE)
    return {**config_defaults(), **{k: v for k, v in saved.items() if k in SETTING_DEFAULTS}}


def save_settings(values: dict) -> None:
    """Save only what differs from config.yaml, so config.yaml edits still apply to the rest."""
    base = config_defaults()
    data = {k: v for k, v in values.items() if k in SETTING_DEFAULTS and v != base.get(k)}
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = SETTINGS_FILE.with_name(f"settings.json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2))
    for _ in range(20):
        try:
            os.replace(tmp, SETTINGS_FILE)
            return
        except PermissionError:
            time.sleep(0.05)
    raise OSError(f"Couldn't write {SETTINGS_FILE}")


class SettingsWindow(tk.Toplevel):
    """Choose what the scanner posts; saved to state/settings.json, used from the next scan."""

    TFS = (("1h", "1 hour"), ("2h", "2 hours"), ("4h", "4 hours"), ("1d", "Daily"))
    RSI_RULES = (("lead", "RSI 7 leads: RSI 7 past 30/70 with RSI 14 past 40/60"),
                 ("all", "Both: RSI 7 and RSI 14 past 30/70"),
                 ("any", "Either: RSI 7 or RSI 14 past 30/70"))

    def __init__(self, master):
        super().__init__(master)
        self.title("Settings")
        self.resizable(False, False)
        v = current_settings()
        f = ttk.Frame(self, padding=14)
        f.pack(fill="both", expand=True)
        row = 0

        def head(text, note=""):
            nonlocal row
            ttk.Label(f, text=text, font=("Segoe UI", 10, "bold")).grid(row=row, column=0, columnspan=4, sticky="w",
                                                                         pady=(10 if row else 0, 2))
            row += 1
            if note:
                ttk.Label(f, text=note, foreground=GREY, wraplength=520, justify="left").grid(
                    row=row, column=0, columnspan=4, sticky="w")
                row += 1

        head("Signal alerts posted to Slack",
             "The dashboard always shows every setup; this only decides what's posted. Long alerts are posted "
             "only when the 4h chart leans the same way: on its own a 1h/2h setup did no better than a random "
             "candle, but with that filter 1h/2h/4h longs made money in the 2024-2026 test. Shorts come from the "
             "separate quick-short alert, so Bearish is normally left off.")
        self.tf = {}
        for i, (key, label) in enumerate(self.TFS):
            var = tk.BooleanVar(value=key in v["slack.alert_timeframes"])
            ttk.Checkbutton(f, text=label, variable=var).grid(row=row, column=i, sticky="w")
            self.tf[key] = var
        row += 1
        self.dirs = {}
        for i, (key, label) in enumerate((("bull", "Bullish"), ("bear", "Bearish"))):
            var = tk.BooleanVar(value=key in v["slack.alert_directions"])
            ttk.Checkbutton(f, text=label, variable=var).grid(row=row, column=i, sticky="w")
            self.dirs[key] = var
        row += 1
        self.flags = {}

        def check(key, text, col=0, span=4):
            nonlocal row
            var = tk.BooleanVar(value=bool(v[key]))
            ttk.Checkbutton(f, text=text, variable=var).grid(row=row, column=col, columnspan=span, sticky="w")
            self.flags[key] = var
            row += 1

        check("slack.lost_messages", "\"Signal ended\" messages")
        check("slack.charts", "Chart images with alerts (needs the Slack bot token)")

        head("Daily long method", "Daily setup → entry when the 4h confirms (1h agrees) → exit when the daily MACD "
                                  "crosses back down.")
        check("daily_method.enabled", "Post daily long setups, confirmed entries and exits")
        check("daily_method.take_profit_note", "Also post \"consider taking profit\" when the daily turns down "
                                               "from overbought")

        head("Chart patterns", "Breakouts, setups and gaps on closed 1h / 4h / daily candles, each flagged EDGE, "
                               "WEAK EDGE or NO EDGE by the back-tests (see the Back-test scorecard tab).")
        check("pattern_alerts.enabled", "Post pattern, setup and gap alerts (EDGE and WEAK EDGE ones with a chart)")
        check("pattern_alerts.no_edge", "Also list the ones without an edge (grouped in one message)")
        check("pattern_alerts.no_edge_1h_at_close", "Hold the 1h no-edge list for one message after the close "
                                                    "(untick for one every hour)")

        head("RSI rule for oversold / overbought")
        self.rsi = tk.StringVar(value=v["rules.rsi.require"])
        for key, label in self.RSI_RULES:
            ttk.Radiobutton(f, text=label, value=key, variable=self.rsi).grid(row=row, column=0, columnspan=4, sticky="w")
            row += 1

        head("Other messages")
        check("outlook.enabled", "Morning market outlook (weekdays 08:00 ET)")
        check("heartbeat.enabled", "Heartbeat every 30 minutes")

        self.note = ttk.Label(f, text="Changes apply from the next scan (within 15 minutes); no restart needed.",
                              foreground=GREY)
        self.note.grid(row=row, column=0, columnspan=4, sticky="w", pady=(12, 4))
        row += 1
        bar = ttk.Frame(f)
        bar.grid(row=row, column=0, columnspan=4, sticky="w")
        ttk.Button(bar, text="Save", command=self.save).pack(side="left")
        ttk.Button(bar, text="Reset to config.yaml", command=self.reset).pack(side="left", padx=8)
        ttk.Button(bar, text="Close", command=self.destroy).pack(side="left")

    def values(self) -> dict:
        out = {"slack.alert_timeframes": [k for k, _ in self.TFS if self.tf[k].get()],
               "slack.alert_directions": [k for k in ("bull", "bear") if self.dirs[k].get()],
               "rules.rsi.require": self.rsi.get()}
        out.update({k: bool(var.get()) for k, var in self.flags.items()})
        return out

    def save(self):
        vals = self.values()
        if not vals["slack.alert_timeframes"] or not vals["slack.alert_directions"]:
            if not messagebox.askyesno("Settings", "No timeframe or no direction is ticked, so no signal alerts "
                                       "will be posted (the daily method still posts). Save anyway?", parent=self):
                return
        try:
            save_settings(vals)
        except OSError as exc:
            messagebox.showerror("Settings", str(exc), parent=self)
            return
        self.note.configure(text="Saved. The scanner uses these from its next scan.", foreground=GREEN)

    def reset(self):
        try:
            SETTINGS_FILE.unlink(missing_ok=True)
        except OSError as exc:
            messagebox.showerror("Settings", str(exc), parent=self)
            return
        self.destroy()
        self.master.settings_win = SettingsWindow(self.master)


def slack_text(d: dict) -> tuple[str, str]:
    """The dashboard's Slack line: alert webhook, then the heartbeat channel."""
    if not d.get("slack_webhook"):
        return "NO webhook saved, so nothing is posted. Run windows\\install.ps1 to add it.", RED
    text = "posting alerts and status messages via the saved webhook"
    if d.get("charts"):
        text += ("  ·  chart images on (bot token)" if d.get("slack_bot")
                 else "  ·  no chart images (no bot token saved)")
    every, chan = d.get("heartbeat_every"), d.get("heartbeat_channel") or "#heartbeat"
    if not every:
        return text, ""
    if not d.get("heartbeat_webhook"):
        return text + f"  ·  heartbeat: no webhook for {chan}", AMBER
    if d.get("heartbeat_error"):
        return text + f"  ·  heartbeat to {chan} FAILED: {d['heartbeat_error'][:80]}", RED
    t = parse_time(d.get("heartbeat_posted"))
    return text + f"  ·  heartbeat to {chan} every {every} min" + (f", last {t:%H:%M}" if t else ""), ""


def ended_row(g: dict) -> tuple:
    """Signals-table values for a signal that ended today (shown greyed out)."""
    t = parse_time(g.get("ended_at"))
    still = ", ".join(f"{lvl} on {tf}" for tf, lvl in (g.get("still") or {}).items())
    on = f"gone on {', '.join(g.get('lost') or [])}" + (f"; still {still}" if still else "")
    return (g.get("ticker", ""), "Bullish ▲" if g.get("direction") == "bull" else "Bearish ▼",
            g.get("level", "SIGNAL"), f"ended {t:%H:%M}" if t else "ended", on,
            ", ".join(g.get("funds") or []) or "none mapped")


def moves_summary_text(store: dict) -> str:
    a = ma_moves.summarize(store["closed"])["all"]
    n_open = len(store["open"])
    if not a["signals"]:
        text = "no finished moves yet (each new SIGNAL is followed until it reaches the 20 MA or gives up)"
    else:
        text = (f"{a['hits']} of {a['signals']} signals reached the 20 MA ({a['hit_rate']:.0f}%)  ·  "
                f"average best {a['avg_best_pct']:.0f}% of the way")
    return text + (f"  ·  {n_open} being followed now" if n_open else "")


def move_row(m: dict) -> tuple:
    t = parse_time(m.get("alerted_at")) or parse_time(m.get("signal_bar"))
    result = {"hit": "reached MA", "missed": "missed", "open": "following"}.get(m.get("result"), m.get("result", ""))
    candles = m.get("bars_to_hit") if m.get("result") == "hit" else m.get("bars_watched", 0)
    return (m["ticker"], "Bullish ▲" if m["direction"] == "bull" else "Bearish ▼", m["timeframe"],
            f"{t:%a %b %d %H:%M}" if t else "", f"{m['entry']:,.2f}", f"{m['ma_at_signal']:,.2f}",
            f"{m.get('distance_pct', 0):.2f}%", result, f"{m.get('best_pct', 0):.0f}%", str(candles),
            f"{m.get('against_pct', 0):.0f}%")


class MovesWindow(tk.Toplevel):
    """How far price moved back toward the 20 MA after each SIGNAL."""

    COLS = ("ticker", "setup", "tf", "when", "entry", "ma", "dist", "result", "best", "candles", "against")
    HEADS = ("Ticker", "Setup", "TF", "Signal", "Entry", "20 MA then", "Away", "Result", "Best % of way",
             "Candles", "Went against")

    def __init__(self, master):
        super().__init__(master)
        self.master_dash = master
        self.title("Moves back to the 20 MA")
        self.geometry("1060x600")
        top = ttk.Frame(self, padding=(12, 10, 12, 4))
        top.pack(fill="x")
        ttk.Label(top, wraplength=1000, justify="left", foreground=GREY, text=(
            "After each new SIGNAL the scanner follows price on that timeframe until a candle reaches its 20 MA "
            "(the middle Bollinger band) or the move gives up. 'Best % of way' = how much of the distance from the "
            "alert price to the 20 MA was covered (100% = reached it). 'Went against' = how far it moved the "
            "other way first, as % of that distance. Double-click a row for its chart.")).pack(anchor="w")
        bar = ttk.Frame(top)
        bar.pack(anchor="w", pady=(6, 0))
        ttk.Button(bar, text="Open CSV log", command=self.open_csv).pack(side="left")
        self.summary = ttk.Treeview(self, columns=("setup", "signals", "hits", "rate", "best", "bars", "against"),
                                    show="headings", height=6)
        for c, h, w in zip(self.summary["columns"],
                           ("Setup", "Signals", "Reached MA", "Hit rate", "Avg best", "Median candles to hit",
                            "Avg went against"), (140, 80, 100, 80, 90, 160, 130)):
            self.summary.heading(c, text=h)
            self.summary.column(c, width=w, anchor="w")
        self.summary.pack(fill="x", padx=12, pady=(8, 4))
        frame = ttk.Frame(self, padding=(12, 0, 12, 12))
        frame.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(frame, columns=self.COLS, show="headings")
        for c, h, w in zip(self.COLS, self.HEADS, (60, 85, 40, 130, 80, 85, 60, 90, 100, 65, 95)):
            self.tree.heading(c, text=h)
            self.tree.column(c, width=w, anchor="w")
        sb = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.tree.tag_configure("hit", background="#dafbe1")
        self.tree.tag_configure("missed", background="#ffebe9")
        self.tree.tag_configure("open", foreground=BLUE)
        self.tree.bind("<Double-1>", self.open_chart)
        self.fill()

    def fill(self):
        store = ma_moves.load()
        s = ma_moves.summarize(store["closed"])
        self.summary.delete(*self.summary.get_children())
        groups = [("All signals", s["all"])] + [
            (("Bullish " if k.startswith("bull") else "Bearish ") + k.split(":")[1], g) for k, g in s["groups"].items()]
        for name, g in groups:
            if not g["signals"]:
                continue
            self.summary.insert("", "end", values=(
                name, g["signals"], g["hits"], f"{g['hit_rate']:.0f}%", f"{g['avg_best_pct']:.0f}%",
                "" if g["median_bars_to_hit"] is None else g["median_bars_to_hit"], f"{g['avg_against_pct']:.0f}%"))
        if not self.summary.get_children():
            self.summary.insert("", "end", values=("No finished moves yet", "", "", "", "", "", ""))
        self.tree.delete(*self.tree.get_children())
        for m in list(reversed(store["open"])) + list(reversed(store["closed"])):
            self.tree.insert("", "end", tags=(m.get("result", "open"),), values=move_row(m))

    def open_chart(self, _event=None):
        sel = self.tree.selection()
        if sel:
            vals = self.tree.item(sel[0], "values")
            if vals and vals[0]:
                self.master_dash.open_chart(vals[0])

    def open_csv(self):
        if not ma_moves.LOG_FILE.exists():
            messagebox.showinfo("ETF Scanner", f"No finished moves logged yet.\n{ma_moves.LOG_FILE}", parent=self)
        elif os.name == "nt":
            os.startfile(ma_moves.LOG_FILE)        # noqa: S606 - opens in Excel / the default app
        else:
            subprocess.Popen(["xdg-open", str(ma_moves.LOG_FILE)])


def look_at(row: dict) -> str:
    out = []
    for a in row.get("alerts", []):
        funds = ", ".join(a.get("funds") or []) or "none mapped"
        out.append(("Bull: " if a["direction"] == "bull" else "Bear: ") + funds)
    return "  |  ".join(out)


# ---------------------------------------------------------------- look and small widgets
INK, MUTED, PAGE, CARD, LINE = "#1a1a19", "#6b6a63", "#f3f2ee", "#fcfcfb", "#e1e0d9"
HEAD_BG, HEAD_MUTED, HEAD_BTN = "#1f2328", "#b9b8b0", "#343a41"
GOOD, WARN, CRIT, INFO, IDLE = "#0ca30c", "#fab219", "#d03b3b", "#2a6fdb", "#8a897f"
TINT = {"bull_signal": "#e3f5e3", "bear_signal": "#fbe6e6", "watch": "#fdf3d7",
        "edge": "#e3f5e3", "weak": "#fdf3d7", "worse": "#fbe6e6"}
FONT = "Segoe UI"
WINDOW_FILE = SKILL_DIR / "state" / "dashboard_window.json"
FEED_FILE = SKILL_DIR / "state" / "alert_feed.jsonl"
EDGES_FILE = SKILL_DIR / "backtest_edges.json"
PATTERN_STATE_FILE = SKILL_DIR / "state" / "pattern_alerts.json"
GUIDE_FILE = SKILL_DIR / "docs" / "guide.html"
SCANNER_MODULES = ("scan", "pattern_alerts", "edges", "daily_method", "market_outlook", "ma_moves", "snapshot",
                   "patterns", "setups", "gaps", "trendlines", "webull_source", "alpaca_source")

EMOJI = {":white_check_mark:": "✔", ":large_yellow_circle:": "◐", ":white_circle:": "○", ":arrow_up_small:": "▲",
         ":arrow_down_small:": "▼", ":calendar:": "▦", ":warning:": "⚠", ":chart_with_upwards_trend:": "▲",
         ":chart_with_downwards_trend:": "▼", ":heavy_multiplication_x:": "✖", ":x:": "✖",
         ":large_blue_circle:": "●", ":red_circle:": "●", ":large_green_circle:": "●",
         ":arrows_counterclockwise:": "↻"}
VERDICTS = {"edge": "✔  EDGE", "weak": "◐  WEAK EDGE", "worse": "▼  Worse than average", "none": "○  No edge",
            "few": "…  Too few to tell"}
VERDICT_ORDER = {"edge": 0, "weak": 1, "worse": 2, "none": 3, "few": 4}
FEED_ICONS = {"EDGE": "✔", "WEAK EDGE": "◐", "No-edge list": "○", "No edge": "○", "Weekly": "▦", "Signal": "★", "Watch": "☆",
              "Signal ended": "✖", "Daily method": "◆", "Outlook": "☀", "Status": "·"}
ALERT_KINDS = ("EDGE", "WEAK EDGE", "Signal", "Daily method")       # what counts as an alert in the tiles


def plain_text(md: str) -> str:
    """A Slack message as plain text for the feed's detail pane."""
    import re
    for code, sym in EMOJI.items():
        md = md.replace(code, sym)
    md = re.sub(r":[a-z0-9_+-]+:", "", md).replace("**", "")
    return "\n".join(line.strip().strip("_") if line.strip().startswith("_") else line for line in md.split("\n"))


def load_feed() -> list[dict]:
    """state/alert_feed.jsonl (written by the scanner for every Slack message), newest first."""
    try:
        lines = FEED_FILE.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out[::-1]


def code_changed_at() -> dt.datetime | None:
    """When the code the scanner loads (not the dashboard or the back-tests) or config.yaml last
    changed on disk."""
    newest = 0.0
    for p in [*(SKILL_DIR / "scripts" / f"{m}.py" for m in SCANNER_MODULES), CONFIG_FILE]:
        try:
            newest = max(newest, p.stat().st_mtime)
        except OSError:
            pass
    return dt.datetime.fromtimestamp(newest, tz=ET) if newest else None


def scorecard_rows() -> tuple[list[dict], str]:
    """Every rule in backtest_edges.json as a table row, plus when the table was built."""
    t = read_json(EDGES_FILE)
    if not t:
        return [], ""
    import pattern_alerts as pa
    rows = []

    def add(area, rule, tf, s, result, versus, verdict=None):
        rows.append({"area": area, "rule": rule, "tf": tf, "verdict": verdict or s.get("verdict", "none"),
                     "n": s.get("n", ""), "result": result, "versus": versus,
                     "z": "" if s.get("z") is None else f"{s['z']:+.1f}", "events": s.get("events", "")})

    for key, s in (t.get("patterns") or {}).items():
        tf, kind, d = key.split("|")
        sg = 1 if d == "bull" else -1
        add("Chart pattern", pa.PATTERN_NAMES.get((kind, d), kind.replace("_", " ")), tf, s,
            f"{sg * s['ret5']:+.2f}% after 5 candles, {s['win5']:.0%} went its way", f"{sg * s['base5']:+.2f}% average candle")
    for key, s in (t.get("setups") or {}).items():
        tf, kind, leg, side = key.split("|")
        add("Setup", f"{pa.SETUP_NAMES.get((kind, leg), kind)} ({side})", tf, s,
            f"{s['avg']:+.2f}% per trade, target first {s['target']:.0%}", f"{s['random']:+.2f}% random entry")
    for key, s in (t.get("gaps") or {}).items():
        d, bucket = key.split("|")
        add("New gap", f"Gap {d} {bucket} fills within 20 days", "1d", s, f"{s['hit']:.0%} filled",
            f"{s['random']:.0%} random day")
    for key, s in (t.get("gap_targets") or {}).items():
        tf, kind, d = key.split("|")
        add("Gap target", f"{pa.PATTERN_NAMES.get((kind, d), kind)} reaches the nearest gap in 20 candles", tf, s,
            f"{s['hit']:.0%} reached it", f"{s['random']:.0%} random entry")
    for key, s in (t.get("weekly_rsi_gap") or {}).items():
        add("Gap target", f"Weekly RSI {key}: a falling day reaches the gap below in 20 days", "1d", s,
            f"{s['hit']:.0%} reached it", f"{s['random']:.0%} random entry")
    base = (t.get("weekly") or {}).get("all weeks")
    for key, s in (t.get("weekly") or {}).items():
        if key == "all weeks" or not base:
            continue
        add("Weekly", f"Friday close {pa.closed_where(key)}", "1wk", s,
            f"{s['fwd']:+.1f}% over {s['weeks']} weeks, higher {s['up']:.0%} of the time",
            f"{base['fwd']:+.1f}%, {base['up']:.0%} all weeks")
    mode = current_settings().get("rules.rsi.require", "lead")
    sig = t.get("signals") or {}
    mode = mode if any(k.startswith(mode + "|") for k in sig) else "lead"
    for key, s in sig.items():
        m, tf, d, level = key.split("|")
        if m != mode:
            continue
        sg = 1 if d == "bull" else -1
        add("Scanner alert", f"{'Bullish' if d == 'bull' else 'Bearish'} {level}", tf, s,
            f"{sg * s['ret5']:+.2f}% after 5 candles" + (f", {s['win5']:.0%} went its way" if s.get("win5") is not None else ""),
            f"{sg * s['base5']:+.2f}% average candle")
    meth = t.get("method") or {}
    o = meth.get("overall")
    if o:
        add("Daily method", "Daily long method (4h-confirmed entry, MACD exit)", "1d", o,
            f"{o['avg']:+.2f}% per trade, {o['win']:.0%} won, {o['days']:.0f} days", f"{o['hold_avg']:+.2f}% just holding")
    b = meth.get("bullish pattern before entry")
    v = ((b or {}).get("variants") or {}).get("full|4h-conf|macd-back")
    if b and v:
        add("Daily method", "…after a bullish breakout the week before (did worse)", "1d",
            {"n": v["with"], "z": b.get("z"), "events": v.get("events", "")},
            f"{v['with_avg']:+.2f}% per trade, {v['with_win']:.0%} won",
            f"{v['without_avg']:+.2f}% without one ({v['without']} trades)",
            verdict=("worse" if b.get("clear") else "weak") if b.get("verdict") == "worse" else "none")
    rows.sort(key=lambda r: (VERDICT_ORDER.get(r["verdict"], 9), r["area"], r["tf"], r["rule"]))
    built = parse_time(t.get("built"))
    return rows, (f"{built:%a %b %d %H:%M}" if built else "")


def recent_breakouts() -> dict[str, str]:
    """{ticker: 'the latest breakouts'} from the pattern alerts' state, for the ETF table."""
    import pattern_alerts as pa
    out = {}
    for ticker, items in (read_json(PATTERN_STATE_FILE).get("recent") or {}).items():
        latest = sorted(items, key=lambda r: r.get("known", ""), reverse=True)
        if latest:
            r = latest[0]
            t = parse_time(r.get("known"))
            name = pa.PATTERN_NAMES.get((r["kind"], r["direction"]), r["kind"].replace("_", " "))
            out[ticker] = (f"{'▲' if r['direction'] == 'bull' else '▼'} {r['tf']} {name}" + (f" · {t:%a %b %d}" if t else "")
                           + (f"   (+{len(latest) - 1} more)" if len(latest) > 1 else ""))
    return out


class Tip:
    """A small hover tooltip."""

    def __init__(self, widget, text: str):
        self.widget, self.text, self.win = widget, text, None
        widget.bind("<Enter>", self.show, add="+")
        widget.bind("<Leave>", self.hide, add="+")

    def show(self, _e=None):
        if self.win or not self.text:
            return
        self.win = w = tk.Toplevel(self.widget)
        w.wm_overrideredirect(True)
        w.wm_geometry(f"+{self.widget.winfo_rootx() + 12}+{self.widget.winfo_rooty() + self.widget.winfo_height() + 6}")
        tk.Label(w, text=self.text, bg=INK, fg="white", font=(FONT, 9), padx=8, pady=5, justify="left",
                 wraplength=380).pack()

    def hide(self, _e=None):
        if self.win:
            self.win.destroy()
            self.win = None


class Tile(tk.Frame):
    """A headline number: caption, big value, one line of context, and a status strip down the left
    edge. The value stays in ink; the strip plus the icon in the context line carry the status."""

    ICONS = {GOOD: "✔ ", WARN: "⚠ ", CRIT: "✖ ", INFO: "", IDLE: ""}

    def __init__(self, master, caption: str, tip: str = ""):
        super().__init__(master, bg=CARD, highlightthickness=1, highlightbackground=LINE)
        self.strip = tk.Frame(self, bg=IDLE, width=5)
        self.strip.pack(side="left", fill="y")
        body = tk.Frame(self, bg=CARD, padx=12, pady=8)
        body.pack(side="left", fill="both", expand=True)
        tk.Label(body, text=caption.upper(), bg=CARD, fg=MUTED, font=(FONT, 8, "bold"), anchor="w").pack(fill="x")
        self.value = tk.Label(body, text="—", bg=CARD, fg=INK, font=(FONT, 19, "bold"), anchor="w")
        self.value.pack(fill="x")
        self.sub = tk.Label(body, text="", bg=CARD, fg=MUTED, font=(FONT, 9), anchor="w")
        self.sub.pack(fill="x")
        if tip:
            for w in (self, body, self.value, self.sub):
                Tip(w, tip)

    def set(self, value: str, sub: str = "", status: str = IDLE):
        self.value.configure(text=value)
        self.sub.configure(text=self.ICONS.get(status, "") + sub)
        self.strip.configure(bg=status)


# ---------------------------------------------------------------- window
class Dashboard(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ETF Signal Scanner")
        self.geometry(read_json(WINDOW_FILE).get("geometry") or "1320x860")
        self.minsize(1040, 640)
        self.configure(bg=PAGE)
        if ICON_FILE.exists():
            try:
                self.iconbitmap(default=str(ICON_FILE))
            except tk.TclError:
                pass
        self.data: dict = {}
        self.shown_scan = None
        self.rows: list[dict] = []
        self.rows_by_ticker: dict[str, dict] = {}
        self.ended: list[dict] = []
        self.breakouts: dict[str, str] = {}
        self.charts: dict[str, tk.Toplevel] = {}
        self.task = None
        self.task_checked = 0.0
        self.notice_until = 0.0
        self.restarting = 0.0                   # time.time() a restart was requested, 0 = none
        self.settings_win = None
        self.login_proc = None
        self.moves_win = None
        self.moves_seen = None
        self.feed: list[dict] = []
        self.feed_seen = None
        self.score: list[dict] = []
        self.score_seen = None
        self.sort_col, self.sort_desc = None, False
        self.all = None
        self.all_timeframes: list[str] = []
        self.universe: list[dict] = []           # filled from dashboard.json (or config on demand)
        self.selection: list[str] | None = None  # ETFs chosen under "ETFs to scan"; None = all
        self.picker = None
        self.shown_positions = None
        self.check_results: queue.Queue = queue.Queue()
        self.checking = None
        self._style()
        self._build()
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.bind("<F5>", lambda e: self.scan_now())
        self.bind("<F1>", lambda e: self.open_guide())
        self.bind("<Control-f>", lambda e: self.search_box.focus_set())
        self.refresh()

    # ---- look
    def _style(self):
        st = ttk.Style(self)
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        st.configure(".", font=(FONT, 10), background=PAGE, foreground=INK)
        st.configure("TFrame", background=PAGE)
        st.configure("Card.TFrame", background=CARD)
        st.configure("TLabel", background=PAGE, foreground=INK)
        st.configure("Muted.TLabel", foreground=MUTED)
        st.configure("Card.TLabel", background=CARD)
        st.configure("TLabelframe", background=PAGE, bordercolor=LINE)
        st.configure("TLabelframe.Label", background=PAGE, foreground=MUTED, font=(FONT, 9, "bold"))
        st.configure("TCheckbutton", background=PAGE)
        st.configure("TRadiobutton", background=PAGE)
        st.configure("TButton", padding=(10, 5), background="#e9e8e2", bordercolor=LINE, focuscolor=PAGE)
        st.map("TButton", background=[("active", "#dddcd4"), ("disabled", "#efeee9")],
               foreground=[("disabled", "#a5a49b")])
        st.configure("Primary.TButton", padding=(14, 7), font=(FONT, 10, "bold"), background=INFO, foreground="white",
                     bordercolor=INFO)
        st.map("Primary.TButton", background=[("disabled", "#4a5058"), ("active", "#1f5cc0")],
               foreground=[("disabled", "#9aa0a6")])
        st.configure("Head.TButton", padding=(12, 7), background=HEAD_BTN, foreground="white", bordercolor=HEAD_BTN)
        st.map("Head.TButton", background=[("disabled", "#2a2f35"), ("active", "#454c55")],
               foreground=[("disabled", "#7d838a")])
        st.configure("Treeview", background=CARD, fieldbackground=CARD, foreground=INK, rowheight=27, bordercolor=LINE,
                     lightcolor=LINE, darkcolor=LINE)
        st.map("Treeview", background=[("selected", "#cfe0fb")], foreground=[("selected", INK)])
        st.configure("Treeview.Heading", font=(FONT, 9, "bold"), background="#ebeae4", foreground=INK, relief="flat",
                     padding=(6, 5))
        st.map("Treeview.Heading", background=[("active", "#dddcd4")])
        st.configure("TNotebook", background=PAGE, bordercolor=LINE, tabmargins=(0, 6, 0, 0))
        st.configure("TNotebook.Tab", padding=(18, 8), font=(FONT, 10), background="#e9e8e2", foreground=MUTED,
                     bordercolor=LINE)
        st.map("TNotebook.Tab", background=[("selected", CARD)], foreground=[("selected", INK)],
               font=[("selected", (FONT, 10, "bold"))])
        st.configure("TEntry", fieldbackground=CARD, bordercolor=LINE)
        st.configure("TCombobox", fieldbackground=CARD, bordercolor=LINE)

    # ---- layout
    def _build(self):
        head = tk.Frame(self, bg=HEAD_BG, padx=18, pady=12)
        head.pack(fill="x")
        right = tk.Frame(head, bg=HEAD_BG)          # packed first, so the buttons never get squeezed out
        right.pack(side="right", anchor="n")
        left = tk.Frame(head, bg=HEAD_BG)
        left.pack(side="left", fill="x", expand=True)
        line = tk.Frame(left, bg=HEAD_BG)
        line.pack(anchor="w")
        tk.Label(line, text="ETF Signal Scanner", bg=HEAD_BG, fg="white", font=(FONT, 16, "bold")).pack(side="left")
        self.pill = tk.Label(line, text="  ●  Loading…  ", bg=IDLE, fg="white", font=(FONT, 10, "bold"), padx=6, pady=3)
        self.pill.pack(side="left", padx=(14, 0))
        self.status_sub = tk.Label(left, text="", bg=HEAD_BG, fg=HEAD_MUTED, font=(FONT, 10), anchor="w", justify="left",
                                   wraplength=620)
        self.status_sub.pack(anchor="w", pady=(5, 0))

        main = tk.Frame(right, bg=HEAD_BG)
        main.pack(anchor="e")
        self.btn_start = ttk.Button(main, text="▶  Start", style="Primary.TButton", command=self.start)
        self.btn_pause = ttk.Button(main, text="❚❚  Pause", style="Head.TButton", command=self.pause)
        self.btn_scan = ttk.Button(main, text="⟳  Scan now", style="Head.TButton", command=self.scan_now)
        self.btn_restart = ttk.Button(main, text="↻  Restart", style="Head.TButton", command=self.restart)
        for b, tip in ((self.btn_start, "Start the scanner, or resume it after a pause."),
                       (self.btn_pause, "Stop scanning and posting until you press Start. The scanner stays loaded."),
                       (self.btn_scan, "Run a scan right now instead of waiting for the next one (F5)."),
                       (self.btn_restart, "Stop the scanner and start it again, so it loads the latest code and settings.")):
            b.pack(side="left", padx=(8, 0))
            Tip(b, tip)
        tools = tk.Frame(right, bg=HEAD_BG)
        tools.pack(anchor="e", pady=(8, 0))
        self.btn_pick = ttk.Button(tools, text=pick_label(None, 0), style="Head.TButton", command=self.choose_tickers)
        self.btn_settings = ttk.Button(tools, text="⚙  Settings", style="Head.TButton", command=self.open_settings)
        self.btn_moves = ttk.Button(tools, text="20 MA moves", style="Head.TButton", command=self.open_moves)
        self.btn_webull = ttk.Button(tools, text="Connect Webull", style="Head.TButton", command=self.connect_webull)
        self.btn_log = ttk.Button(tools, text="Open log", style="Head.TButton", command=self.open_log)
        self.btn_guide = ttk.Button(tools, text="?  Guide", style="Head.TButton", command=self.open_guide)
        for b, tip in ((self.btn_pick, "Choose which ETFs are scanned and alerted on."),
                       (self.btn_guide, "How to use the scanner and how everything works (F1)."),
                       (self.btn_settings, "Choose what gets posted to Slack."),
                       (self.btn_moves, "How far price moved back to the 20 MA after each SIGNAL."),
                       (self.btn_webull, "Renew the Webull data login (approve it in the Webull app)."),
                       (self.btn_log, "Open the scanner's log file.")):
            b.pack(side="left", padx=(8, 0))
            Tip(b, tip)

        # one line for whatever needs attention; hidden when there's nothing
        self.banner = tk.Frame(self, bg=WARN, padx=18, pady=7)
        self.banner_text = tk.Label(self.banner, text="", bg=WARN, fg="#0b0b0b", font=(FONT, 10), anchor="w",
                                    justify="left", wraplength=1050)
        self.banner_text.pack(side="left", fill="x", expand=True)
        self.banner_btn = ttk.Button(self.banner, text="Restart now", command=self.restart)
        self.banner_shown = False

        self.tiles_row = tk.Frame(self, bg=PAGE, padx=14)
        self.tiles_row.pack(fill="x", pady=(12, 4))
        self.tiles: dict[str, Tile] = {}
        for i, (key, caption, tip) in enumerate((
                ("signals", "Signals now", "ETFs with full confluence (all 4 conditions) in the last scan."),
                ("watches", "Watches now", "ETFs one condition short of a signal in the last scan."),
                ("alerts", "Alerts today", "Signals, EDGE / WEAK EDGE pattern alerts and daily-method posts sent to "
                                           "Slack today. The Alert feed tab lists them."),
                ("next", "Next check", "When the scanner looks at the market next."),
                ("data", "Market data", "Where candles come from. Webull needs its login renewed now and then."),
                ("errors", "Errors, last scan", "ETFs or timeframes the last scan couldn't read. Details in Health."))):
            t = Tile(self.tiles_row, caption, tip)
            t.grid(row=0, column=i, sticky="nsew", padx=4)
            self.tiles_row.columnconfigure(i, weight=1, uniform="tiles")
            self.tiles[key] = t

        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True, padx=18, pady=(8, 4))
        self._build_live()
        self._build_positions()
        self._build_feed()
        self._build_score()
        self._build_health()

        foot = tk.Frame(self, bg=PAGE, padx=18)
        foot.pack(fill="x", pady=(0, 8))
        self.notice_lbl = tk.Label(foot, text="", bg=PAGE, fg=INFO, font=(FONT, 10), anchor="w")
        self.notice_lbl.pack(side="left")
        tk.Label(foot, text="Closing this window doesn't stop the scanner.  ·  Screening only, not financial advice.",
                 bg=PAGE, fg=MUTED, font=(FONT, 9)).pack(side="right")

    def _tree(self, parent, cols, heads, widths, height=10, stretch=(), on_open=None):
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        tree = ttk.Treeview(frame, columns=cols, show="headings", height=height)
        for c, h, w in zip(cols, heads, widths):
            tree.heading(c, text=h, anchor="w")
            tree.column(c, width=w, minwidth=40, stretch=c in stretch, anchor="w")
        sb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        if on_open:
            tree.bind("<Double-1>", lambda e, t=tree: on_open(t, e))
            tree.bind("<Return>", lambda e, t=tree: on_open(t))
        for tag, color in TINT.items():
            tree.tag_configure(tag, background=color)
        tree.tag_configure("ended", foreground=MUTED)
        tree.tag_configure("muted", foreground=MUTED)
        return tree

    def _build_live(self):
        tab = ttk.Frame(self.tabs, padding=(12, 10))
        self.tabs.add(tab, text="  Live  ")
        bar = ttk.Frame(tab)
        bar.pack(fill="x", pady=(0, 8))
        ttk.Label(bar, text="Find").pack(side="left")
        self.search = tk.StringVar()
        self.search_box = ttk.Entry(bar, textvariable=self.search, width=22)
        self.search_box.pack(side="left", padx=(6, 14))
        Tip(self.search_box, "Type a ticker or part of a name to filter the ETF table (Ctrl+F).")
        self.only_setups = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Only ETFs with a setup", variable=self.only_setups,
                        command=self.fill_all).pack(side="left")
        self.search.trace_add("write", lambda *_: self.fill_all())
        ttk.Label(bar, style="Muted.TLabel", text=(
            "▲ / ▼ bullish / bearish setup, with conditions met out of 4   ·   ↑ / ↓ which way the candle leans   ·   "
            "double-click a row for its chart")).pack(side="right")

        panes = ttk.PanedWindow(tab, orient="vertical")
        panes.pack(fill="both", expand=True)
        sig_box = ttk.Labelframe(panes, text=" SIGNALS AND WATCHES IN THE LAST SCAN  ·  signals that ended today in grey ",
                                 padding=6)
        self.sig = self._tree(sig_box, ("ticker", "setup", "level", "new", "on", "bt", "look"),
                              ("Ticker", "Setup", "Level", "New?", "Triggered on", "Back-test says", "Look at"),
                              (70, 90, 80, 55, 190, 250, 380), height=7, stretch=("look",), on_open=self.open_chart_from)
        panes.add(sig_box, weight=2)
        self.all_box = ttk.Labelframe(panes, text=" ALL ETFS  ·  click a column heading to sort ", padding=6)
        panes.add(self.all_box, weight=3)

    def _build_positions(self):
        tab = ttk.Frame(self.tabs, padding=(12, 10))
        self.tabs.add(tab, text="  Check & positions  ")
        check = ttk.Labelframe(tab, text=" CHECK BEFORE BUYING  ·  does the 4h chart lean your way? ", padding=(10, 8))
        check.pack(fill="x")
        ttk.Label(check, text="Fund:").grid(row=0, column=0, sticky="w")
        self.check_var = tk.StringVar(self)
        self.check_entry = ttk.Entry(check, textvariable=self.check_var, width=10, font=(FONT, 11))
        self.check_entry.grid(row=0, column=1, sticky="w", padx=(6, 6))
        self.check_entry.bind("<Return>", lambda e: self.check_fund())
        self.btn_check = ttk.Button(check, text="Check", command=self.check_fund)
        self.btn_check.grid(row=0, column=2, sticky="w")
        ttk.Label(check, style="Muted.TLabel",
                  text="e.g. SOXL to go long semis, SOXS to go short; the ETF itself (SPY) counts as long.").grid(
            row=0, column=3, sticky="w", padx=(12, 0))
        self.check_head = ttk.Label(check, text="", font=(FONT, 11, "bold"))
        self.check_head.grid(row=1, column=0, columnspan=4, sticky="w", pady=(6, 0))
        self.check_body = ttk.Label(check, text="", foreground=GREY, justify="left")
        self.check_body.grid(row=2, column=0, columnspan=4, sticky="w")
        self.check_head.grid_remove()          # shown once there's a result
        self.check_body.grid_remove()
        check.columnconfigure(3, weight=1)

        pos_box = ttk.Labelframe(tab, text=" MY POSITIONS  ·  Slack warns you when one is down 10% or more from what you paid ",
                                 padding=8)
        pos_box.pack(fill="both", expand=True, pady=(10, 0))
        form = ttk.Frame(pos_box)
        form.pack(fill="x", pady=(0, 6))
        self.pos_vars = {k: tk.StringVar(self) for k in ("ticker", "price", "shares")}
        for i, (key, label, width) in enumerate((("ticker", "Fund", 8), ("price", "Price paid $", 10),
                                                 ("shares", "Shares (optional)", 8))):
            ttk.Label(form, text=label).grid(row=0, column=2 * i, sticky="w", padx=(0 if i == 0 else 12, 4))
            entry = ttk.Entry(form, textvariable=self.pos_vars[key], width=width)
            entry.grid(row=0, column=2 * i + 1, sticky="w")
            entry.bind("<Return>", lambda e: self.add_position())
        ttk.Button(form, text="Add position", command=self.add_position).grid(row=0, column=6, padx=(12, 0))
        self.btn_remove = ttk.Button(form, text="Remove selected (sold)", command=self.remove_positions)
        self.btn_remove.grid(row=0, column=7, padx=(8, 0))
        self.pos = self._tree(pos_box, ("ticker", "paid", "now", "change", "pnl", "held", "lean", "alert"),
                              ("Fund", "Paid", "Now", "Change", "P&L", "Held", "4h chart", "Alert"),
                              (70, 90, 110, 80, 90, 100, 110, 150), height=6, stretch=("alert",))

    def _build_all_tree(self, timeframes):
        for child in self.all_box.winfo_children():
            child.destroy()
        cols = ("ticker", "name", "price", *[f"tf_{tf}" for tf in timeframes], "breakouts", "look")
        heads = ("Ticker", "Name", "Price", *timeframes, "Latest breakouts (10 days)", "Look at")
        widths = (64, 170, 78, *[104] * len(timeframes), 360, 240)
        self.all = self._tree(self.all_box, cols, heads, widths, stretch=("look", "breakouts"),
                              on_open=self.open_chart_from)
        for c in cols:
            self.all.heading(c, command=lambda c=c: self.sort_by(c))
        self.all_timeframes = list(timeframes)

    def _build_feed(self):
        tab = ttk.Frame(self.tabs, padding=(12, 10))
        self.tabs.add(tab, text="  Alert feed  ")
        bar = ttk.Frame(tab)
        bar.pack(fill="x", pady=(0, 8))
        ttk.Label(bar, text="Show").pack(side="left")
        self.feed_kind = tk.StringVar(value="Alerts only")
        box = ttk.Combobox(bar, textvariable=self.feed_kind, state="readonly", width=18, values=(
            "Alerts only", "Everything", "EDGE", "WEAK EDGE", "Signal", "Daily method", "Weekly", "No edge", "No-edge list",
            "Outlook", "Status"))
        box.pack(side="left", padx=(6, 14))
        box.bind("<<ComboboxSelected>>", lambda e: self.fill_feed())
        ttk.Label(bar, text="Ticker").pack(side="left")
        self.feed_find = tk.StringVar()
        ttk.Entry(bar, textvariable=self.feed_find, width=10).pack(side="left", padx=(6, 14))
        self.feed_find.trace_add("write", lambda *_: self.fill_feed())
        self.feed_note = ttk.Label(bar, style="Muted.TLabel", text="")
        self.feed_note.pack(side="right")
        panes = ttk.PanedWindow(tab, orient="vertical")
        panes.pack(fill="both", expand=True)
        top = ttk.Frame(panes)
        self.feed_tree = self._tree(top, ("when", "kind", "ticker", "headline", "chart"),
                                    ("When", "Type", "Ticker", "What was posted to Slack", "Chart"),
                                    (130, 130, 70, 760, 60), height=12, stretch=("headline",))
        self.feed_tree.bind("<<TreeviewSelect>>", lambda e: self.show_feed_item())
        self.feed_tree.bind("<Double-1>", lambda e: self.open_feed_chart())
        panes.add(top, weight=3)
        bottom = ttk.Frame(panes, padding=(0, 8, 0, 0))
        tools = ttk.Frame(bottom)
        tools.pack(fill="x", pady=(0, 6))
        ttk.Label(tools, text="Full message", font=(FONT, 10, "bold")).pack(side="left")
        self.btn_feed_chart = ttk.Button(tools, text="Open chart image", command=self.open_feed_chart)
        self.btn_feed_chart.pack(side="right")
        self.btn_feed_live = ttk.Button(tools, text="Open live chart", command=self.open_feed_live)
        self.btn_feed_live.pack(side="right", padx=(0, 8))
        self.feed_text = tk.Text(bottom, height=9, wrap="word", bg=CARD, fg=INK, font=(FONT, 10), relief="flat",
                                 highlightthickness=1, highlightbackground=LINE, padx=10, pady=8)
        self.feed_text.pack(fill="both", expand=True)
        self.feed_text.configure(state="disabled")
        panes.add(bottom, weight=2)

    def _build_score(self):
        tab = ttk.Frame(self.tabs, padding=(12, 10))
        self.tabs.add(tab, text="  Back-test scorecard  ")
        self.score_summary = ttk.Label(tab, text="", font=(FONT, 11, "bold"))
        self.score_summary.pack(anchor="w")
        ttk.Label(tab, style="Muted.TLabel", wraplength=1200, justify="left", text=(
            "Every rule the scanner alerts on, and how it did in the back-tests. EDGE = it beat its comparison in both "
            "halves of the test AND the margin is clear of luck (2+ standard errors over 20+ separate events, counting "
            "alerts that fire close together as one). WEAK EDGE = it beat the comparison, but the margin could still be "
            "luck. Moves are on the plain ETF, in the alert's direction, without trading costs.")).pack(anchor="w", pady=(2, 8))
        bar = ttk.Frame(tab)
        bar.pack(fill="x", pady=(0, 8))
        ttk.Label(bar, text="Show").pack(side="left")
        self.score_verdict = tk.StringVar(value="EDGE and WEAK EDGE")
        v = ttk.Combobox(bar, textvariable=self.score_verdict, state="readonly", width=22, values=(
            "EDGE and WEAK EDGE", "Everything", "EDGE", "WEAK EDGE", "Worse than average", "No edge", "Too few to tell"))
        v.pack(side="left", padx=(6, 14))
        v.bind("<<ComboboxSelected>>", lambda e: self.fill_score())
        ttk.Label(bar, text="Area").pack(side="left")
        self.score_area = tk.StringVar(value="All")
        a = ttk.Combobox(bar, textvariable=self.score_area, state="readonly", width=16, values=(
            "All", "Scanner alert", "Daily method", "Chart pattern", "Setup", "New gap", "Gap target", "Weekly"))
        a.pack(side="left", padx=(6, 14))
        a.bind("<<ComboboxSelected>>", lambda e: self.fill_score())
        ttk.Label(bar, text="Timeframe").pack(side="left")
        self.score_tf = tk.StringVar(value="All")
        f = ttk.Combobox(bar, textvariable=self.score_tf, state="readonly", width=8,
                         values=("All", "1h", "2h", "4h", "1d", "1wk"))
        f.pack(side="left", padx=(6, 14))
        f.bind("<<ComboboxSelected>>", lambda e: self.fill_score())
        self.score_built = ttk.Label(bar, style="Muted.TLabel", text="")
        self.score_built.pack(side="right")
        self.score_tree = self._tree(tab, ("verdict", "area", "rule", "tf", "n", "result", "versus", "z", "events"),
                                     ("Verdict", "Area", "Rule", "TF", "Cases", "Result in the back-test", "Compared with",
                                      "Std errors", "Separate events"),
                                     (150, 105, 300, 42, 55, 250, 185, 75, 105), stretch=("rule", "result"))

    def _build_health(self):
        tab = ttk.Frame(self.tabs, padding=(16, 14))
        self.tabs.add(tab, text="  Health  ")
        grid = ttk.Frame(tab)
        grid.pack(fill="x")
        self.info: dict[str, ttk.Label] = {}
        for r, key in enumerate(("Scanner", "Last check", "Next check", "Last market scan", "Market data", "Slack",
                                 "Running code", "Back-test table", "Log file", "20 MA moves")):
            ttk.Label(grid, text=key, font=(FONT, 10, "bold")).grid(row=r, column=0, sticky="nw", padx=(0, 18), pady=4)
            lbl = ttk.Label(grid, text="", wraplength=1000, justify="left")
            lbl.grid(row=r, column=1, sticky="w", pady=4)
            self.info[key] = lbl
        ttk.Label(tab, text="Errors in the last scan", font=(FONT, 10, "bold")).pack(anchor="w", pady=(14, 4))
        self.err_text = tk.Text(tab, height=8, wrap="word", bg=CARD, fg=INK, font=(FONT, 10), relief="flat",
                                highlightthickness=1, highlightbackground=LINE, padx=10, pady=8)
        self.err_text.pack(fill="both", expand=True)
        self.err_text.configure(state="disabled")

    def _close(self):
        try:
            WINDOW_FILE.parent.mkdir(parents=True, exist_ok=True)
            WINDOW_FILE.write_text(json.dumps({"geometry": self.geometry()}))
        except OSError:
            pass
        self.destroy()

    # ---- actions
    def say(self, text: str, color: str = INFO, seconds: float = 15):
        self.notice_until = time.time() + seconds
        self.notice_lbl.configure(text=text, fg=color)

    def start(self):
        try:
            write_control(paused=False)
        except OSError as exc:
            messagebox.showerror("ETF Scanner", str(exc))
            return
        if scanner_alive(self.data):
            self.say("Starting… the scanner resumes within a few seconds and posts to Slack.")
        else:
            ok, out = run_task()
            self.task_checked = 0
            if not ok:
                messagebox.showerror("ETF Scanner", "Couldn't start the scheduled task "
                                     f"'{TASK_NAME}'.\n\n{out}\n\nIf it isn't installed, run "
                                     "windows\\install.ps1 as Administrator.")
                return
            if "currently running" in out.lower():
                self.say("Windows says the scanner task is already running but it isn't responding. "
                         "Check the log, or run windows\\install.ps1 again as Administrator.", CRIT, 60)
            else:
                self.say("Starting the scanner… it takes about 10-20 seconds to come up.")
        self.after(500, self.refresh_once)

    def restart(self):
        """Ask the scanner to shut down cleanly, then start the task again, so it
        runs the latest code and settings. No admin window needed."""
        if not scanner_alive(self.data):
            self.start()
            return
        try:
            write_control(restart=now_et().isoformat(timespec="seconds"))
        except OSError as exc:
            messagebox.showerror("ETF Scanner", str(exc))
            return
        self.restarting = time.time()
        self.btn_restart.state(["disabled"])
        self.say("Restarting… the scanner stops after its current step, then starts again (Slack confirms both).",
                 INFO, 120)
        self.after(1000, self._restart_wait)

    def _restart_wait(self):
        waited = time.time() - self.restarting
        d = read_json(DASHBOARD_FILE)
        stopped = d.get("state") == "stopped" or not scanner_alive(d)
        if stopped and task_state() != "Running":
            ok, out = run_task()
            self.restarting = 0.0
            self.task_checked = 0
            self.btn_restart.state(["!disabled"])
            if ok:
                self.say("Starting the scanner again… it takes about 10-20 seconds to come up.")
            else:
                messagebox.showerror("ETF Scanner", f"The scanner stopped but couldn't be started again.\n\n{out}\n\n"
                                     "Press Start, or run windows\\install.ps1 as Administrator.")
            self.after(500, self.refresh_once)
            return
        if waited > (20 * 60 if d.get("state") == "scanning" else 120):
            self.restarting = 0.0
            self.btn_restart.state(["!disabled"])
            self.say("The scanner didn't stop for the restart. Check the log, or run windows\\install.ps1 "
                     "again as Administrator.", CRIT, 60)
            return
        self.after(1000, self._restart_wait)

    def pause(self):
        try:
            write_control(paused=True)
        except OSError as exc:
            messagebox.showerror("ETF Scanner", str(exc))
            return
        self.say("Pausing… no scans or alerts until you press Start. (A Slack message confirms it.)", "#8a5a00")
        self.after(500, self.refresh_once)

    def scan_now(self):
        if not scanner_alive(self.data):
            messagebox.showinfo("ETF Scanner", "The scanner isn't running. Press Start first.")
            return
        if self.data.get("state") == "scanning":
            return
        try:
            write_control(scan_now=now_et().isoformat(timespec="seconds"))
        except OSError as exc:
            messagebox.showerror("ETF Scanner", str(exc))
            return
        self.say("Scan requested. It starts within 5 seconds and takes a minute or two; "
                 "new signals are posted to Slack as usual.")
        self.after(500, self.refresh_once)

    def check_fund(self):
        ticker = self.check_var.get().strip().upper()
        if not ticker or self.checking:
            return
        self.checking = ticker
        self.btn_check.state(["disabled"])
        self.check_head.configure(text=f"Checking {ticker}…", foreground=INFO)
        self.check_body.configure(text="")
        self.check_head.grid()
        self.check_body.grid()
        threading.Thread(target=lambda: self.check_results.put((ticker, *run_check(ticker))), daemon=True).start()
        self.after(100, self._check_done)

    def _check_done(self):
        try:
            ticker, result, lines = self.check_results.get_nowait()
        except queue.Empty:
            self.after(100, self._check_done)
            return
        self.checking = None
        self.btn_check.state(["!disabled"])
        color = CHECK_COLORS.get((result or {}).get("verdict"), RED)
        checked = parse_time((result or {}).get("checked_at"))
        self.check_head.configure(text=lines[0], foreground=color)
        note = (f"Checked {when(checked)}. Uses the last completed regular-hours 4h candle, so it can "
                "differ from the live 4h column on the Live tab.") if checked else ""
        self.check_body.configure(text="\n".join(lines[1:] + ([note] if note else [])))

    def add_position(self):
        pos, problem = parse_position(*(self.pos_vars[k].get() for k in ("ticker", "price", "shares")))
        if not pos:
            self.say(problem, RED, 15)
            return
        try:
            write_positions(read_positions() + [pos])
        except OSError as exc:
            messagebox.showerror("ETF Scanner", str(exc))
            return
        for v in self.pos_vars.values():
            v.set("")
        where = ("The scanner prices it within a few seconds and checks it every scan."
                 if scanner_alive(self.data) else "Prices and alerts start when the scanner is running.")
        self.say(f"Added {pos['ticker']} at ${pos['entry']:,.2f}. {where}", GREEN, 20)
        self.refresh_once()

    def remove_positions(self):
        ids = set(self.pos.selection())
        saved = read_positions()
        gone = [p for p in saved if p.get("id") in ids]
        if not gone:
            self.say("Select the position(s) you sold in the table first.", AMBER, 10)
            return
        names = ", ".join(f"{p['ticker']} (paid ${float(p['entry']):,.2f})" for p in gone)
        if not messagebox.askyesno("ETF Scanner", f"Remove {names}?\n\nDo this once you've sold it: "
                                   "the scanner stops watching it."):
            return
        try:
            write_positions([p for p in saved if p.get("id") not in ids])
        except OSError as exc:
            messagebox.showerror("ETF Scanner", str(exc))
            return
        self.say(f"Removed {names}.", GREY, 10)
        self.refresh_once()

    def fill_positions(self):
        rows = position_rows(read_positions(), self.data.get("positions") or [])
        key = json.dumps(rows, sort_keys=True, default=str)
        if key == self.shown_positions:
            return
        self.shown_positions = key
        keep = set(self.pos.selection())
        self.pos.delete(*self.pos.get_children())
        for r in rows:
            tag = "bear_signal" if r.get("alerted") else ("watch" if (r.get("change_pct") or 0) < 0 else "plain")
            self.pos.insert("", "end", iid=r["id"], tags=(tag,), values=position_values(r))
        self.pos.selection_set([i for i in keep if self.pos.exists(i)])
        if not rows:
            self.pos.insert("", "end", iid="__empty__", values=("", "", "", "", "", "", "", "No positions yet: add "
                                                                "what you buy with the form above."))

    def choose_tickers(self):
        if self.picker is not None and self.picker.winfo_exists():
            self.picker.lift()
            return
        if not self.universe:
            self.universe = load_universe()
        if not self.universe:
            messagebox.showerror("ETF Scanner", f"Couldn't read the ETF list from\n{CONFIG_FILE}")
            return
        self.picker = TickerPicker(self, self.btn_pick, self.universe, self.selection, self.apply_tickers)

    def apply_tickers(self, tickers: list[str] | None):
        try:
            write_control(tickers=tickers)
        except OSError as exc:
            messagebox.showerror("ETF Scanner", str(exc))
            return
        total = len(self.universe)
        what = f"all {total} ETFs" if not tickers else f"{len(tickers)} of {total} ETFs ({', '.join(tickers)})"
        if scanner_alive(self.data) and "universe" not in self.data:
            # a scanner started before this feature existed doesn't read the choice
            self.say(f"Saved: {what}. The running scanner is an older version: restart it "
                     "(run windows\\install.ps1 again) for this to take effect.", AMBER, 120)
        elif scanner_alive(self.data):
            self.say(f"Now scanning {what}. The scanner switches within a few seconds; "
                     "its next scan (and Slack alerts) cover only these.", GREEN, 30)
        else:
            self.say(f"Saved: {what}. It applies when the scanner is started.", AMBER, 30)
        self.after(100, self.refresh_once)

    def open_chart_from(self, tree, event=None):
        item = tree.identify_row(event.y) if event is not None else tree.focus()
        if not item:
            return
        ticker = (tree.item(item, "values") or [""])[0]
        if ticker:
            self.open_chart(ticker)

    def open_chart(self, ticker: str):
        win = self.charts.get(ticker)
        if win is not None and win.winfo_exists():
            win.deiconify()
            win.lift()
            win.focus_force()
            return
        row = self.rows_by_ticker.get(ticker, {})
        tf = "1h"
        for a in row.get("alerts", []):          # open on the timeframe that triggered
            tf = next(iter(a.get("triggers") or {}), tf)
            break
        self.charts[ticker] = chart.ChartWindow(self, ticker, row.get("name", ""), tf=tf)

    def connect_webull(self):
        """Run `scan.py --webull-login` in the background: it asks Webull for a login,
        waits while you approve it in the Webull app, then checks data access."""
        if self.login_proc and self.login_proc.poll() is None:
            return
        try:
            WEBULL_LOGIN_FILE.unlink(missing_ok=True)
            self.login_proc = subprocess.Popen([sys.executable, str(SCAN_SCRIPT), "--webull-login"],
                                               cwd=str(REPO_DIR), creationflags=NO_WINDOW,
                                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as exc:
            messagebox.showerror("ETF Scanner", f"Couldn't start the Webull login: {exc}")
            return
        self.btn_webull.state(["disabled"])
        self.say("Connecting to Webull… if the Webull app shows an OpenAPI login request, approve it "
                 "(waiting up to 5 minutes).", INFO, 330)
        self.after(1000, self._check_login)

    def _check_login(self):
        if self.login_proc and self.login_proc.poll() is None:
            self.after(1000, self._check_login)
            return
        self.btn_webull.state(["!disabled"])
        r = read_json(WEBULL_LOGIN_FILE)
        if r.get("ok"):
            exp = parse_time(r.get("token_expires"))
            self.say(f"Webull {r.get('message', 'connected')}" + (f"; login valid until {when(exp)}." if exp else "."),
                     GREEN, 60)
        else:
            self.say(f"Webull: {r.get('message') or 'the login did not finish'}", CRIT, 120)

    def _webull_expiry(self) -> dt.datetime | None:
        try:
            return dt.datetime.fromtimestamp(int(WEBULL_TOKEN_FILE.read_text().splitlines()[1]) / 1000, tz=ET)
        except (OSError, IndexError, ValueError):
            return None

    def _data_text(self, s: dict) -> tuple[str, str]:
        src, wanted, err = s.get("source"), s.get("requested_source"), s.get("source_error")
        if not src:
            if s.get("scanned_at"):
                return "Yahoo Finance (last scan was made before the Webull switch; restart the scanner to use Webull)", ""
            return "no scan yet", ""
        text = SOURCE_NAMES.get(src, src)
        if wanted in ("webull", "alpaca") and err:
            return f"{text} ({SOURCE_NAMES[wanted]} unavailable: {err[:160]})", RED
        if src == "webull":
            exp = self._webull_expiry()
            if exp:
                text += f"  ·  login valid until {when(exp)}"
                if (exp - now_et()).total_seconds() < 2 * 86400:
                    return text + " - press Connect Webull soon to renew it", AMBER
        return text, ""

    def open_settings(self):
        if self.settings_win is not None and self.settings_win.winfo_exists():
            self.settings_win.deiconify()
            self.settings_win.lift()
            return
        self.settings_win = SettingsWindow(self)

    def open_moves(self):
        if self.moves_win is not None and self.moves_win.winfo_exists():
            self.moves_win.deiconify()
            self.moves_win.lift()
            return
        self.moves_win = MovesWindow(self)

    def _moves_text(self):
        try:
            seen = ma_moves.STORE_FILE.stat().st_mtime
        except OSError:
            seen = None
        if seen == self.moves_seen and seen is not None:
            return
        self.moves_seen = seen
        self.info["20 MA moves"].configure(text=moves_summary_text(ma_moves.load()))
        if self.moves_win is not None and self.moves_win.winfo_exists():
            self.moves_win.fill()

    def open_guide(self):
        """The how-to and how-it-works guide, in the default browser."""
        if not GUIDE_FILE.exists():
            messagebox.showinfo("ETF Scanner", f"The guide isn't at {GUIDE_FILE}")
            return
        import webbrowser
        webbrowser.open(GUIDE_FILE.as_uri())

    def open_log(self):
        if not LOG_FILE.exists():
            messagebox.showinfo("ETF Scanner", f"No log yet at\n{LOG_FILE}")
            return
        if os.name == "nt":
            os.startfile(LOG_FILE)        # noqa: S606 - opens in the default text editor
        else:
            subprocess.Popen(["xdg-open", str(LOG_FILE)])

    # ---- alert feed
    def _feed_shown(self) -> list[dict]:
        kind, find = self.feed_kind.get(), self.feed_find.get().strip().upper()
        out = []
        for e in self.feed:
            if kind == "Alerts only" and e.get("kind") not in (*ALERT_KINDS, "Weekly", "Outlook", "Signal ended"):
                continue
            if kind not in ("Alerts only", "Everything") and e.get("kind") != kind:
                continue
            if find and find not in (e.get("ticker") or "").upper() and find not in (e.get("headline") or "").upper():
                continue
            out.append(e)
        return out

    def fill_feed(self):
        self.feed_tree.delete(*self.feed_tree.get_children())
        self.feed_rows = self._feed_shown()
        for i, e in enumerate(self.feed_rows):
            t = parse_time(e.get("at"))
            kind = e.get("kind", "")
            tag = {"EDGE": "edge", "WEAK EDGE": "weak", "Signal": "bull_signal"}.get(kind, "")
            self.feed_tree.insert("", "end", iid=str(i), tags=(tag,) if tag else (), values=(
                f"{t:%a %b %d  %H:%M}" if t else "", f"{FEED_ICONS.get(kind, '·')}  {kind}", e.get("ticker", ""),
                e.get("headline", "") + ("" if e.get("posted", True) else "   (NOT posted: Slack error)"),
                "✓" if e.get("image") and Path(e["image"]).exists() else ""))
        if not self.feed:
            self.feed_note.configure(text="Nothing recorded yet. Every Slack post is listed here from the scanner's next "
                                          "start; press Restart if it's running older code.")
        else:
            self.feed_note.configure(text=f"{len(self.feed_rows)} of {len(self.feed)} messages  ·  double-click for the chart")
        self.show_feed_item()

    def _feed_item(self) -> dict | None:
        sel = self.feed_tree.selection()
        return self.feed_rows[int(sel[0])] if sel and int(sel[0]) < len(self.feed_rows) else None

    def show_feed_item(self):
        e = self._feed_item()
        self.feed_text.configure(state="normal")
        self.feed_text.delete("1.0", "end")
        self.feed_text.insert("1.0", plain_text(e["text"]) if e else "Select a message above to read it in full.")
        self.feed_text.configure(state="disabled")
        has_img = bool(e and e.get("image") and Path(e["image"]).exists())
        self.btn_feed_chart.state(["!disabled"] if has_img else ["disabled"])
        self.btn_feed_live.state(["!disabled"] if e and e.get("ticker") else ["disabled"])

    def open_feed_chart(self):
        e = self._feed_item()
        if not e:
            return
        if e.get("image") and Path(e["image"]).exists():
            if os.name == "nt":
                os.startfile(e["image"])           # noqa: S606 - opens the PNG in the default viewer
            else:
                subprocess.Popen(["xdg-open", e["image"]])
        elif e.get("ticker"):
            self.open_chart(e["ticker"])

    def open_feed_live(self):
        e = self._feed_item()
        if e and e.get("ticker"):
            self.open_chart(e["ticker"])

    # ---- scorecard
    def fill_score(self):
        want = {"EDGE and WEAK EDGE": ("edge", "weak"), "Everything": None, "EDGE": ("edge",), "WEAK EDGE": ("weak",),
                "Worse than average": ("worse",), "No edge": ("none",), "Too few to tell": ("few",)}[self.score_verdict.get()]
        area, tf = self.score_area.get(), self.score_tf.get()
        self.score_tree.delete(*self.score_tree.get_children())
        for r in self.score:
            if (want and r["verdict"] not in want) or (area != "All" and r["area"] != area) or (tf != "All" and r["tf"] != tf):
                continue
            tag = r["verdict"] if r["verdict"] in TINT else ("muted" if r["verdict"] == "few" else "")
            self.score_tree.insert("", "end", tags=(tag,) if tag else (), values=(
                VERDICTS.get(r["verdict"], r["verdict"]), r["area"], r["rule"], r["tf"], r["n"], r["result"],
                r["versus"], r["z"], r["events"]))
        if not self.score_tree.get_children():
            self.score_tree.insert("", "end", values=("", "", "Nothing matches these filters.", "", "", "", "", "", ""))

    # ---- live tables
    def sort_by(self, col: str):
        self.sort_desc = not self.sort_desc if self.sort_col == col else False
        self.sort_col = col
        self.fill_all()

    def _signal_backtest(self, a: dict) -> str:
        """The scorecard's verdict for an alert's strongest trigger."""
        mode = current_settings().get("rules.rsi.require", "lead")
        best = None
        for tf, level in (a.get("triggers") or {}).items():
            s = (self.edges.get("signals") or {}).get(f"{mode}|{tf}|{a['direction']}|{level}")
            if s and (best is None or VERDICT_ORDER.get(s["verdict"], 9) < VERDICT_ORDER.get(best[1]["verdict"], 9)):
                best = (tf, s)
        if not best:
            return ""
        return f"{VERDICTS.get(best[1]['verdict'], '')}  ({best[0]}, {best[1]['n']} cases)"

    def fill_signals(self):
        self.sig.delete(*self.sig.get_children())
        order = {"bull_signal": 0, "bear_signal": 0, "watch": 1, "plain": 2}
        for row in sorted(self.rows, key=lambda r: (order[row_tag(r)], r["ticker"])):
            for a in row.get("alerts", []):
                on = ", ".join(f"{tf} ({lvl})" for tf, lvl in a["triggers"].items())
                self.sig.insert("", "end", tags=("bull_signal" if a["direction"] == "bull" else "bear_signal")
                                if a["level"] == "SIGNAL" else ("watch",), values=(
                    row["ticker"], "Bullish ▲" if a["direction"] == "bull" else "Bearish ▼",
                    a["level"], "new" if a.get("new") else "", on, self._signal_backtest(a),
                    ", ".join(a.get("funds") or []) or "none mapped"))
        if self.rows and not self.sig.get_children():
            self.sig.insert("", "end", values=("", "", "", "", "No signals or watches in the last scan.", "", ""))
        for g in self.ended:
            v = ended_row(g)
            self.sig.insert("", "end", tags=("ended",), values=(*v[:5], "", v[5]))

    def fill_all(self):
        if self.all is None:
            return
        self.all.delete(*self.all.get_children())
        find = self.search.get().strip().lower()
        tfs = self.all_timeframes
        order = {"bull_signal": 0, "bear_signal": 0, "watch": 1, "plain": 2}
        rows = [r for r in self.rows
                if (not find or find in r["ticker"].lower() or find in (r.get("name") or "").lower())
                and (not self.only_setups.get() or r.get("alerts"))]

        def key(r):
            c = self.sort_col
            if c == "price":
                return r.get("price") or 0
            if c == "name":
                return (r.get("name") or "").lower()
            if c and c.startswith("tf_"):
                t = (r["timeframes"].get(c[3:]) or {})
                return (-(2 if t.get("bull") or t.get("bear") else 0) - max(t.get("bull_met", 0), t.get("bear_met", 0)) / 10,
                        r["ticker"])
            if c == "breakouts":
                return (self.breakouts.get(r["ticker"], "") == "", r["ticker"])
            if c == "look":
                return look_at(r)
            if c == "ticker":
                return r["ticker"]
            return (order[row_tag(r)], r["ticker"])
        for row in sorted(rows, key=key, reverse=self.sort_desc):
            price = row.get("price")
            self.all.insert("", "end", tags=(row_tag(row),), values=(
                row["ticker"], row.get("name", ""), f"${price:,.2f}" if isinstance(price, (int, float)) else "",
                *[tf_cell(row["timeframes"].get(tf)) for tf in tfs], self.breakouts.get(row["ticker"], ""), look_at(row)))
        self.all_box.configure(text=f" {'YOUR CHOSEN ETFS' if self.selection else 'ALL ETFS'}  ·  showing {len(rows)} of {len(self.rows)}  ·  click a column heading to sort ")

    def fill_tables(self, s: dict, ended: list | None = None):
        tfs = s.get("timeframes") or ["1h", "2h", "4h", "1d"]
        if self.all is None or tfs != self.all_timeframes:
            self._build_all_tree(tfs)
        self.rows = s.get("rows") or []
        if self.selection:                 # show only the chosen ETFs, even before the next scan
            keep = set(self.selection)
            self.rows = [r for r in self.rows if r["ticker"] in keep]
        self.rows_by_ticker = {r["ticker"]: r for r in self.rows}
        self.ended = ended or []
        self.breakouts = recent_breakouts()
        self.fill_signals()
        self.fill_all()
        errs = s.get("errors") or []
        self.err_text.configure(state="normal")
        self.err_text.delete("1.0", "end")
        self.err_text.insert("1.0", "\n".join(
            f"{e['ticker']}{' / ' + e['timeframe'] if e.get('timeframe') else ''}:  {e['error']}" for e in errs)
            or "None. Every ETF and timeframe was read.")
        self.err_text.configure(state="disabled")

    # ---- refresh
    def refresh(self):
        try:
            self.refresh_once()
        finally:
            self.after(REFRESH_MS, self.refresh)

    def _attention(self, d: dict, s: dict, alive: bool) -> list[tuple[str, bool]]:
        """What needs the user, most important first: [(text, offer a Restart button)]."""
        out = []
        started, changed = parse_time(d.get("started_at")), code_changed_at()
        if alive and started and changed and changed > started + dt.timedelta(seconds=5):
            out.append((f"The scanner is still running the code it loaded {when(started)}. Its files changed "
                        f"{when(changed)}: press Restart so alerts use the latest version.", True))
        if d and not d.get("slack_webhook"):
            out.append(("No Slack webhook is saved, so nothing is being posted. Run windows\\install.ps1 to add it.", False))
        if d.get("heartbeat_error"):
            out.append((f"The heartbeat post to {d.get('heartbeat_channel') or '#heartbeat'} is failing: "
                        f"{d['heartbeat_error'][:120]}", False))
        wanted = s.get("requested_source")
        if wanted in ("webull", "alpaca") and s.get("source_error"):
            fix = "" if wanted == "webull" else " Run scan.py --alpaca-check to test the saved keys."
            out.append((f"{SOURCE_NAMES[wanted]} data is unavailable, so the last scan used "
                        f"{SOURCE_NAMES.get(s.get('source'), 'the backup source')}: {s['source_error'][:140]}.{fix}", False))
        exp = self._webull_expiry()
        if s.get("source") == "webull" and exp and (exp - now_et()).total_seconds() < 2 * 86400:
            out.append((f"The Webull login runs out {when(exp)}. Press Connect Webull to renew it.", False))
        if s.get("error_count"):
            e = (s.get("errors") or [{}])[0]
            out.append((f"{s['error_count']} error(s) in the last scan, e.g. {e.get('ticker', '')}"
                        f"{'/' + e['timeframe'] if e.get('timeframe') else ''}: {str(e.get('error', ''))[:110]}", False))
        if self.edges.get("missing"):
            out.append(("The back-test table is incomplete: " + "; ".join(self.edges["missing"])[:160], False))
        return out

    def refresh_once(self):
        d = self.data = read_json(DASHBOARD_FILE)
        control = read_json(CONTROL_FILE)
        alive = scanner_alive(d)
        want_paused = bool(control.get("paused"))
        if not alive and time.time() - self.task_checked > 15:
            self.task = task_state()
            self.task_checked = time.time()
        try:
            seen = EDGES_FILE.stat().st_mtime
        except OSError:
            seen = None
        if seen != self.score_seen or not hasattr(self, "edges"):
            self.score_seen = seen
            self.edges = read_json(EDGES_FILE)
            self.score, built = scorecard_rows()
            n = collections_count(r["verdict"] for r in self.score)
            self.score_summary.configure(text=(
                f"{len(self.score)} rules tested:   ✔ {n.get('edge', 0)} EDGE   ·   ◐ {n.get('weak', 0)} WEAK EDGE   ·   "
                f"▼ {n.get('worse', 0)} worse than average   ·   ○ {n.get('none', 0)} no edge   ·   "
                f"… {n.get('few', 0)} too few to tell") if self.score else "No back-test table yet (run the back-tests).")
            self.score_built.configure(text=f"Back-tests last rebuilt {built}" if built else "")
            self.fill_score()
            self.shown_scan = None                     # the signals table shows verdicts too

        hours = d.get("hours", "scan hours")
        interval = d.get("interval_minutes", 15)
        if not alive:
            if not d:
                head, sub, color = "Not running", "The scanner hasn't run on this PC yet. Press Start.", CRIT
            else:
                last = parse_time(d.get("heartbeat"))
                head, color = "Not running", CRIT
                sub = f"Last seen {when(last)} ({ago(last)}). Press Start to run it."
                if self.task is None and os.name == "nt":
                    sub += "  The scheduled task isn't installed: run windows\\install.ps1 as Administrator."
                elif self.task == "Running":
                    sub = (f"Windows says the task is running, but the scanner last responded {ago(last)}. "
                           "Check the log.")
        elif d.get("state") == "scanning":
            started = parse_time(d.get("scan_started"))
            head, sub, color = "Scanning now…", f"Started {when(started)}. Results appear here when it finishes.", INFO
        elif d.get("paused") or want_paused:
            if want_paused and not d.get("paused"):
                head, sub, color = "Pausing…", "", WARN
            else:
                head, sub, color = "Paused", "No scans or Slack alerts until you press Start.", WARN
        else:
            if not want_paused and d.get("paused"):
                head, sub, color = "Resuming…", "", INFO
            else:
                head, color = "Running", GOOD
                sub = f"Scans every {interval} min during {hours}, Mon-Fri. Alerts go to Slack."
                if d.get("last_result") == "market_closed":
                    head, color = "Running · market closed", IDLE
                    sub = f"Outside scan hours ({hours}); waiting for the next session. " + sub
        if self.restarting:
            head, sub, color = "Restarting…", "Stopping the scanner, then starting it again.", INFO
        self.pill.configure(text=f"  ●  {head}  ", bg=color, fg="#0b0b0b" if color == WARN else "white")
        self.status_sub.configure(text=sub)

        running = alive and not d.get("paused") and not want_paused
        self.btn_start.state(["disabled"] if running else ["!disabled"])
        self.btn_pause.state(["!disabled"] if alive and not want_paused else ["disabled"])
        self.btn_scan.state(["!disabled"] if alive and d.get("state") != "scanning" else ["disabled"])
        self.btn_restart.state(["!disabled"] if alive and not self.restarting else ["disabled"])

        s = d.get("last_scan") or {}
        # the feed (and what it adds to the tiles)
        try:
            seen = FEED_FILE.stat().st_mtime
        except OSError:
            seen = None
        if seen != self.feed_seen or not hasattr(self, "feed_rows"):
            self.feed_seen = seen
            self.feed = load_feed()
            self.fill_feed()
        today = now_et().date()
        todays = [e for e in self.feed if (parse_time(e.get("at")) or now_et()).date() == today and e.get("kind") in ALERT_KINDS]

        # attention banner
        notes = self._attention(d, s, alive)
        if notes:
            text, offer = notes[0]
            more = f"   (+{len(notes) - 1} more in the Health tab)" if len(notes) > 1 else ""
            self.banner_text.configure(text="⚠  " + text + more)
            if offer and not self.restarting:
                self.banner_btn.pack(side="right", padx=(12, 0))
            else:
                self.banner_btn.pack_forget()
            if not self.banner_shown:
                self.banner.pack(fill="x", before=self.tiles_row)
                self.banner_shown = True
        elif self.banner_shown:
            self.banner.pack_forget()
            self.banner_shown = False

        # tiles
        sig_n = s.get("signal_count", 0)
        watch_n = s.get("alert_count", 0) - sig_n
        sig_names = [r["ticker"] for r in s.get("rows") or [] if any(a["level"] == "SIGNAL" for a in r.get("alerts", []))]
        scanned = parse_time(s.get("scanned_at"))
        age = f"as of {when(scanned)}" if scanned else "no scan yet"
        self.tiles["signals"].set(str(sig_n) if scanned else "—", ", ".join(sig_names[:5]) or age, GOOD if sig_n else IDLE)
        self.tiles["watches"].set(str(watch_n) if scanned else "—", age, WARN if watch_n else IDLE)
        counts = collections_count(e["kind"] for e in todays)
        self.tiles["alerts"].set(str(len(todays)), "  ·  ".join(f"{v} {k}" for k, v in counts.items()) or "none posted today",
                                 INFO if todays else IDLE)
        nxt = parse_time(d.get("next_check"))
        if alive and nxt and not d.get("paused"):
            mins = max(0, int((nxt - now_et()).total_seconds() // 60))
            self.tiles["next"].set(f"{nxt:%H:%M}", "scanning now" if d.get("state") == "scanning" else
                                   ("in under a minute" if mins == 0 else f"in {mins} min"), INFO)
        else:
            self.tiles["next"].set("—", "paused" if alive else "scanner not running", WARN if alive else CRIT)
        src = s.get("source")
        if s.get("requested_source") in ("webull", "alpaca") and s.get("source_error"):
            self.tiles["data"].set(SOURCE_NAMES.get(src, src or "—"),
                                   f"{SOURCE_NAMES[s['requested_source']]} unavailable, using the backup", CRIT)
        elif src:
            exp = self._webull_expiry() if src == "webull" else None
            soon = bool(exp and (exp - now_et()).total_seconds() < 2 * 86400)
            self.tiles["data"].set(SOURCE_NAMES.get(src, src), (f"login valid until {exp:%b %d}" if exp else "connected"),
                                   WARN if soon else GOOD)
        else:
            self.tiles["data"].set("—", "no scan yet", IDLE)
        err_n = s.get("error_count", 0)
        first = (s.get("errors") or [{}])[0]
        self.tiles["errors"].set(str(err_n) if scanned else "—",
                                 (f"{first.get('ticker', '')}: {str(first.get('error', '')).split(': ', 1)[-1][:30]}…" if err_n else
                                  "every ETF was read" if scanned else ""), CRIT if err_n else (GOOD if scanned else IDLE))

        # health
        last_check = parse_time(d.get("last_check"))
        result = {"scanned": "scanned", "market_closed": "outside scan hours, skipped",
                  "paused": "paused, skipped", "failed": "FAILED"}.get(d.get("last_result"), "")
        started = parse_time(d.get("started_at"))
        self.info["Scanner"].configure(text=f"{head}  ·  process {d.get('pid', '?')} on {d.get('host', 'this PC')}"
                                            + (f", started {when(started)}" if started else ""))
        self.info["Last check"].configure(
            text=f"{when(last_check)}  ({ago(last_check)})  ·  {d.get('message') or result}" if last_check else "never",
            foreground=RED if d.get("last_result") == "failed" else INK)
        self.info["Next check"].configure(text=when(nxt) if alive and nxt and not d.get("paused") else "—")
        if scanned:
            self.info["Last market scan"].configure(text=(
                f"{when(scanned)} ({ago(scanned)})  ·  {s.get('tickers_scanned', 0)} ETFs  ·  "
                f"{sig_n} signal(s), {watch_n} watch(es)  ·  {err_n} error(s)" + ("  ·  from Scan now" if s.get("forced") else "")))
        else:
            self.info["Last market scan"].configure(text="none yet (scans run during market hours or with Scan now)")
        data_text, data_color = self._data_text(s)
        self.info["Market data"].configure(text=data_text, foreground=data_color or INK)
        if d:
            text, color = slack_text(d)
            self.info["Slack"].configure(text=text, foreground=color or INK)
        changed = code_changed_at()
        stale = bool(alive and started and changed and changed > started + dt.timedelta(seconds=5))
        self.info["Running code"].configure(
            text=(f"loaded {when(started)}; files last changed {when(changed)}" if started and changed else "—")
                 + ("  ·  OLDER than the files on disk: press Restart" if stale else "  ·  up to date" if alive else ""),
            foreground=AMBER if stale else INK)
        built = parse_time(self.edges.get("built"))
        self.info["Back-test table"].configure(text=(f"rebuilt {when(built)}  ·  {len(self.score)} rules" if built else "missing")
                                               + ("  ·  incomplete: " + "; ".join(self.edges.get("missing") or [])
                                                  if self.edges.get("missing") else ""))
        try:
            size = LOG_FILE.stat().st_size / 1e6
            self.info["Log file"].configure(text=f"{size:.1f} MB  ·  {LOG_FILE}"
                                            + ("  ·  moved aside at the next start once past 5 MB" if size > 5 else ""))
        except OSError:
            self.info["Log file"].configure(text="no log yet")
        self._moves_text()
        if self.notice_until and time.time() > self.notice_until:
            self.notice_lbl.configure(text="")
            self.notice_until = 0

        self.fill_positions()
        if d.get("universe"):
            self.universe = d["universe"]
        self.selection = chosen_tickers(control, self.universe)
        self.btn_pick.configure(text=pick_label(self.selection, len(self.universe)))
        key = (s.get("scanned_at"), s.get("forced"), len(d.get("recent_lost") or []), tuple(self.selection or ()))
        if key != self.shown_scan:
            self.shown_scan = key
            self.fill_tables(s, d.get("recent_lost") or [])


def collections_count(items) -> dict:
    out: dict = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="ETF Signal Scanner dashboard")
    ap.add_argument("--screenshot", metavar="PNG", help="(for testing) save a picture of the window and exit")
    ap.add_argument("--tab", type=int, default=0, help="(for testing) the tab to show in the screenshot")
    args = ap.parse_args(argv)
    if os.name == "nt":
        try:                                    # crisp text on high-DPI screens
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    app = Dashboard()
    if args.screenshot:
        def shoot():
            # PrintWindow asks the window to paint itself, so this works with the screen locked or covered
            import ctypes
            from ctypes import wintypes
            from PIL import Image
            app.update()
            user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
            for fn, res, arg in ((user32.GetParent, wintypes.HWND, [wintypes.HWND]),
                                 (user32.GetWindowDC, wintypes.HDC, [wintypes.HWND]),
                                 (gdi32.CreateCompatibleDC, wintypes.HDC, [wintypes.HDC]),
                                 (gdi32.CreateCompatibleBitmap, wintypes.HBITMAP, [wintypes.HDC, ctypes.c_int, ctypes.c_int]),
                                 (gdi32.SelectObject, wintypes.HGDIOBJ, [wintypes.HDC, wintypes.HGDIOBJ]),
                                 (user32.PrintWindow, wintypes.BOOL, [wintypes.HWND, wintypes.HDC, wintypes.UINT])):
                fn.restype, fn.argtypes = res, arg
            hwnd = user32.GetParent(app.winfo_id())
            rect = wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(rect))
            w, h = rect.right - rect.left, rect.bottom - rect.top
            wdc = user32.GetWindowDC(hwnd)
            mdc = gdi32.CreateCompatibleDC(wdc)
            bmp = gdi32.CreateCompatibleBitmap(wdc, w, h)
            gdi32.SelectObject(mdc, bmp)
            user32.PrintWindow(hwnd, mdc, 2)

            class BMI(ctypes.Structure):
                _fields_ = [("biSize", wintypes.DWORD), ("biWidth", ctypes.c_long), ("biHeight", ctypes.c_long),
                            ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                            ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", ctypes.c_long),
                            ("biYPelsPerMeter", ctypes.c_long), ("biClrUsed", wintypes.DWORD),
                            ("biClrImportant", wintypes.DWORD)]
            bmi = BMI(ctypes.sizeof(BMI), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
            buf = ctypes.create_string_buffer(w * h * 4)
            gdi32.GetDIBits.argtypes = [wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT, ctypes.c_void_p,
                                        ctypes.c_void_p, wintypes.UINT]
            gdi32.GetDIBits(mdc, bmp, 0, h, buf, ctypes.byref(bmi), 0)
            Image.frombuffer("RGB", (w, h), buf, "raw", "BGRX", 0, 1).save(args.screenshot)
            app.destroy()
        app.geometry("1320x860+40+40")
        app.attributes("-topmost", True)
        app.after(1500, lambda: app.tabs.select(args.tab))
        app.after(3500, shoot)
    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
