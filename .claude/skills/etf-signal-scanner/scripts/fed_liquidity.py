#!/usr/bin/env python3
"""Fed liquidity tracker: when the Federal Reserve adds or drains liquidity.

Free sources only, no API key:
  * FRED (St. Louis Fed) CSV downloads of the weekly H.4.1 balance sheet and the
    daily facility data:
      WALCL      total assets (balance sheet: QE grows it, QT shrinks it)    Wed level
      WDTGAL     Treasury General Account (cash the Treasury parks at the Fed) Wed level
      RRPONTSYD  overnight reverse repo (ON RRP) usage                       daily
      WRESBAL    bank reserves                                               weekly
      RPONTTLD   overnight repo the Fed lent (standing repo facility)        daily
      WLCFLPCL   discount window primary credit                              Wed level
  * The Fed's monetary-policy press release RSS feed (FOMC statements, implementation
    notes, facility and balance-sheet announcements, unscheduled actions).
  * The FOMC meeting calendar (fed.fomc_dates in config.yaml).

Net liquidity = balance sheet - TGA - ON RRP: the usual shorthand for the dollars
the Fed system leaves in markets. Its 4-week change gives the regime:
EXPANDING / NEUTRAL / DRAINING.

The --loop scanner calls `refresh()` every fed.refresh_minutes (more often around
an FOMC decision), saves state/fed_liquidity.json for the dashboard, and posts new
events to Slack. Trade alerts get a one-line Fed context (`context_line()`), and
with fed.blackout.enabled the scanner holds trade alerts around FOMC decisions.

    python scripts/scan.py --fed           # refresh now and print the summary
"""

from __future__ import annotations

import csv
import datetime as dt
import email.utils
import hashlib
import io
import json
import os
import re
import urllib.request
import xml.etree.ElementTree as ET_XML
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
SKILL_DIR = Path(__file__).resolve().parent.parent
STATE_FILE = SKILL_DIR / "state" / "fed_liquidity.json"
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={ids}&cosd={start}"
FED_RSS = "https://www.federalreserve.gov/feeds/press_monetary.xml"
USER_AGENT = "etf-signal-scanner/1.0 (fed liquidity tracker)"

# FRED id -> (label, unit as published: "M" millions, "B" billions, "auto" = guess from size)
SERIES = {
    "WALCL": ("Fed balance sheet", "M"),
    "WDTGAL": ("Treasury General Account", "auto"),
    "RRPONTSYD": ("Overnight reverse repo", "B"),
    "WRESBAL": ("Bank reserves", "auto"),
    "RPONTTLD": ("Standing repo facility", "B"),
    "WLCFLPCL": ("Discount window", "M"),
}

# Decision days (the second day of each meeting; statement at 14:00 ET).
# From federalreserve.gov/monetarypolicy/fomccalendars.htm and the 2026-11-12
# release of the revised 2027 schedule. Oct 26-27, 2027 is a strategy meeting
# with no policy decision, so it isn't listed. Override with fed.fomc_dates.
FOMC_DECISIONS = [
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16",
    "2026-10-28", "2026-12-09",
    "2027-01-27", "2027-03-17", "2027-04-28", "2027-06-09", "2027-07-28", "2027-09-15",
    "2027-11-17",
    "2028-01-26",
]
DECISION_TIME = dt.time(14, 0)

DEFAULTS = {
    "enabled": True,
    "post_slack": True,
    "refresh_minutes": 30,
    "fomc_day_refresh_minutes": 5,      # 13:55-15:30 ET on decision days, to catch the statement fast
    "history_weeks": 26,
    "regime_weeks": 4,
    "regime_threshold_b": 75,           # 4-week net liquidity change ($B) for EXPANDING / DRAINING
    "thresholds_b": {                   # an event when a reading moves at least this much ($B)
        "balance_sheet_week": 25,       # WALCL week over week
        "tga_week": 75,                 # TGA week over week (up = drains, down = adds)
        "rrp_day": 50,                  # ON RRP day over day
        "reserves_week": 75,
        "repo_usage": 5,                # standing repo lent that day (any big use = funding stress)
        "discount_window_week": 5,
    },
    "fomc_dates": None,                 # null = the built-in list above
    "fomc_reminder_days": 1,            # remind the trading day before and on the decision day
    "blackout": {"enabled": False, "before_hours": 24, "after_hours": 18},
    "context_in_alerts": True,
}

# Press-release titles: (regex, kind, impact). First match wins; anything else
# from the monetary-policy feed is kept as "Fed release" (shown, not posted).
RELEASE_RULES = [
    (r"FOMC statement|issues FOMC", "FOMC statement", "event"),
    (r"implementation note", "Implementation note", "event"),
    (r"balance sheet|securities holdings|reinvest|runoff|quantitative|asset purchase", "Balance sheet", "event"),
    (r"liquidity|facility|standing repo|repurchase|swap line|lending|funding|discount window|emergency",
     "Liquidity facility", "event"),
    (r"unscheduled|notation vote|intermeeting", "Unscheduled action", "event"),
    (r"discount rate", "Discount rate", "info"),
    (r"minutes", "Minutes", "info"),
]


def settings(cfg: dict) -> dict:
    f = dict(DEFAULTS)
    user = (cfg or {}).get("fed") or {}
    for k, v in user.items():
        if isinstance(v, dict) and isinstance(f.get(k), dict):
            f[k] = {**f[k], **v}
        elif v is not None:
            f[k] = v
    return f


# ---------------------------------------------------------------- fetching
def _get(url: str, timeout: float = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def parse_fred_csv(text: str) -> dict[str, list[tuple[str, float]]]:
    """fredgraph.csv -> {series: [(YYYY-MM-DD, value), ...]} oldest first.
    The first column is the date (FRED has called it DATE and observation_date);
    missing values are '.' or empty and are skipped."""
    rows = list(csv.reader(io.StringIO(text.strip())))
    if not rows or len(rows[0]) < 2:
        raise ValueError("FRED returned no CSV columns")
    names = [h.strip() for h in rows[0][1:]]
    out: dict[str, list[tuple[str, float]]] = {n: [] for n in names}
    for row in rows[1:]:
        if not row or not re.match(r"\d{4}-\d{2}-\d{2}$", row[0].strip()):
            continue
        for n, v in zip(names, row[1:]):
            try:
                out[n].append((row[0].strip(), float(v)))
            except ValueError:
                pass
    return out


def to_billions(points: list[tuple[str, float]], unit: str) -> list[tuple[str, float]]:
    if unit == "auto":        # a level in billions never gets near 20,000 for these series
        vals = sorted(abs(v) for _, v in points)
        unit = "M" if vals and vals[len(vals) // 2] > 20_000 else "B"
    k = 1000.0 if unit == "M" else 1.0
    return [(d, v / k) for d, v in points]


def fetch_series(start: dt.date, get=_get) -> dict[str, list[tuple[str, float]]]:
    text = get(FRED_CSV.format(ids=",".join(SERIES), start=start.isoformat()))
    raw = parse_fred_csv(text)
    return {sid: to_billions(raw.get(sid, []), unit) for sid, (_, unit) in SERIES.items()}


def classify_release(title: str) -> tuple[str, str]:
    for pattern, kind, impact in RELEASE_RULES:
        if re.search(pattern, title, re.I):
            return kind, impact
    return "Fed release", "info"


def parse_rss(text: str) -> list[dict]:
    """The Fed's RSS feed -> [{id, at, title, link, kind, impact}] newest first."""
    root = ET_XML.fromstring(text.encode("utf-8") if isinstance(text, str) else text)
    items = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        link = (it.findtext("link") or it.findtext("guid") or "").strip()
        when = it.findtext("pubDate")
        try:
            at = email.utils.parsedate_to_datetime(when).astimezone(ET) if when else None
        except (TypeError, ValueError):
            at = None
        if not title:
            continue
        kind, impact = classify_release(title)
        items.append({"id": "rss:" + (link or hashlib.sha1(title.encode()).hexdigest()[:16]),
                      "at": at.isoformat(timespec="seconds") if at else None,
                      "title": title, "link": link, "kind": kind, "impact": impact, "source": "Fed press release"})
    items.sort(key=lambda x: x["at"] or "", reverse=True)
    return items


# ---------------------------------------------------------------- analysis
def _on_or_before(points: list[tuple[str, float]], day: str) -> float | None:
    v = None
    for d, x in points:
        if d > day:
            break
        v = x
    return v


def net_liquidity(series: dict) -> list[tuple[str, float]]:
    """Weekly (Wednesday) balance sheet - TGA - ON RRP, in $B."""
    out = []
    for d, assets in series.get("WALCL", []):
        tga = _on_or_before(series.get("WDTGAL", []), d)
        rrp = _on_or_before(series.get("RRPONTSYD", []), d)
        if tga is None or rrp is None:
            continue
        out.append((d, round(assets - tga - rrp, 1)))
    return out


def regime(net: list[tuple[str, float]], weeks: int = 4, threshold: float = 75) -> dict:
    if len(net) <= weeks:
        return {"regime": "UNKNOWN", "change_b": None, "weeks": weeks}
    change = net[-1][1] - net[-1 - weeks][1]
    name = "EXPANDING" if change >= threshold else "DRAINING" if change <= -threshold else "NEUTRAL"
    return {"regime": name, "change_b": round(change, 1), "weeks": weeks, "as_of": net[-1][0]}


def _b(v: float) -> str:
    a = abs(v)
    return f"${a / 1000:.2f}T" if a >= 1000 else f"${a:,.0f}B" if a >= 100 else f"${a:,.1f}B"


def data_events(series: dict, th: dict) -> list[dict]:
    """Liquidity moves in the latest readings that cross the thresholds."""
    ev = []

    def last_two(sid):
        pts = series.get(sid) or []
        return (pts[-2], pts[-1]) if len(pts) >= 2 else (None, None)

    def add(sid, day, title, detail, impact):
        # weekly H.4.1 data comes out Thursday 16:30 ET; daily facility data the same afternoon
        released = dt.datetime.combine(dt.date.fromisoformat(day) + dt.timedelta(days=1 if sid.startswith("W") else 0),
                                       dt.time(16, 30) if sid.startswith("W") else dt.time(13, 30), tzinfo=ET)
        ev.append({"id": f"fred:{sid}:{day}", "at": released.isoformat(timespec="seconds"),
                   "day": day, "title": title, "detail": detail, "impact": impact, "kind": SERIES[sid][0],
                   "source": "FRED (H.4.1)" if sid.startswith("W") else "FRED (NY Fed)",
                   "link": f"https://fred.stlouisfed.org/series/{sid}"})

    prev, cur = last_two("WALCL")
    if cur and abs(cur[1] - prev[1]) >= th["balance_sheet_week"]:
        up = cur[1] > prev[1]
        add("WALCL", cur[0], f"Fed balance sheet {'grew' if up else 'shrank'} {_b(cur[1] - prev[1])} in a week",
            f"Now {_b(cur[1])} (week of {cur[0]}). {'Asset growth adds' if up else 'Runoff drains'} liquidity.",
            "adds" if up else "drains")
    prev, cur = last_two("WDTGAL")
    if cur and abs(cur[1] - prev[1]) >= th["tga_week"]:
        up = cur[1] > prev[1]
        add("WDTGAL", cur[0], f"Treasury cash at the Fed {'rose' if up else 'fell'} {_b(cur[1] - prev[1])}",
            f"TGA {_b(cur[1])}. {'A rising TGA pulls' if up else 'A falling TGA pushes'} cash "
            f"{'out of' if up else 'into'} markets.", "drains" if up else "adds")
    prev, cur = last_two("RRPONTSYD")
    if cur and abs(cur[1] - prev[1]) >= th["rrp_day"]:
        up = cur[1] > prev[1]
        add("RRPONTSYD", cur[0], f"Reverse repo usage {'jumped' if up else 'dropped'} {_b(cur[1] - prev[1])}",
            f"ON RRP {_b(cur[1])}. Money {'parked at' if up else 'leaving'} the Fed "
            f"{'drains' if up else 'adds'} market liquidity.", "drains" if up else "adds")
    prev, cur = last_two("WRESBAL")
    if cur and abs(cur[1] - prev[1]) >= th["reserves_week"]:
        up = cur[1] > prev[1]
        add("WRESBAL", cur[0], f"Bank reserves {'rose' if up else 'fell'} {_b(cur[1] - prev[1])}",
            f"Reserves {_b(cur[1])}.", "adds" if up else "drains")
    pts = series.get("RPONTTLD") or []
    if pts and pts[-1][1] >= th["repo_usage"]:
        d, v = pts[-1]
        add("RPONTTLD", d, f"Banks borrowed {_b(v)} from the Fed's standing repo facility",
            "Heavy use means short-term funding is tight: the Fed is injecting cash, often a stress sign.", "adds")
    prev, cur = last_two("WLCFLPCL")
    if cur and cur[1] - prev[1] >= th["discount_window_week"]:
        add("WLCFLPCL", cur[0], f"Discount window borrowing up {_b(cur[1] - prev[1])}",
            f"Primary credit {_b(cur[1])}. A jump usually means a bank needs emergency cash.", "adds")
    return ev


def fomc_dates(f: dict) -> list[dt.date]:
    return sorted(dt.date.fromisoformat(str(d)) for d in (f.get("fomc_dates") or FOMC_DECISIONS))


def next_fomc(now: dt.datetime, f: dict) -> dict | None:
    """The next decision not yet an hour old (so the decision day shows 'today' until 15:00)."""
    for d in fomc_dates(f):
        at = dt.datetime.combine(d, DECISION_TIME, tzinfo=ET)
        if at + dt.timedelta(hours=1) >= now:
            return {"date": d.isoformat(), "at": at.isoformat(timespec="minutes"),
                    "hours": round((at - now).total_seconds() / 3600, 1),
                    "days": (d - now.date()).days}
    return None


def blackout(now: dt.datetime, f: dict) -> dict | None:
    """The FOMC window that holds trade alerts, if fed.blackout is on and now is in it."""
    b = f.get("blackout") or {}
    if not b.get("enabled"):
        return None
    for d in fomc_dates(f):
        at = dt.datetime.combine(d, DECISION_TIME, tzinfo=ET)
        start = at - dt.timedelta(hours=float(b.get("before_hours", 24)))
        end = at + dt.timedelta(hours=float(b.get("after_hours", 18)))
        if start <= now <= end:
            return {"decision": at.isoformat(timespec="minutes"), "until": end.isoformat(timespec="minutes")}
    return None


def fomc_events(now: dt.datetime, f: dict) -> list[dict]:
    """Reminders: the day(s) before a decision and the decision day itself."""
    nxt = next_fomc(now, f)
    if not nxt:
        return []
    days = nxt["days"]
    if days < 0 or days > int(f.get("fomc_reminder_days", 1)):
        return []
    d = dt.date.fromisoformat(nxt["date"])
    when = "today" if days == 0 else "tomorrow" if days == 1 else f"in {days} days"
    return [{"id": f"fomc:{d}:{days}", "at": now.isoformat(timespec="seconds"), "day": now.date().isoformat(),
             "title": f"FOMC decision {when}, {d:%a %b %d} 14:00 ET",
             "detail": "Rate decision and statement at 14:00, press conference 14:30. Moves in leveraged ETFs "
                       "can be large and fast either way.", "impact": "event", "kind": "FOMC meeting",
             "source": "FOMC calendar", "link": "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"}]


# ---------------------------------------------------------------- state
def read_state(path: Path = STATE_FILE) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_state(data: dict, path: Path = STATE_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def due(now: dt.datetime, state: dict, f: dict) -> bool:
    last = state.get("checked_at")
    if not last:
        return True
    try:
        age = (now - dt.datetime.fromisoformat(last)).total_seconds() / 60
    except ValueError:
        return True
    every = float(f["refresh_minutes"])
    if now.date().isoformat() in {d.isoformat() for d in fomc_dates(f)} and dt.time(13, 55) <= now.time() <= dt.time(15, 30):
        every = float(f["fomc_day_refresh_minutes"])
    return age >= every


def refresh(cfg: dict, now: dt.datetime | None = None, state: dict | None = None,
            get=_get, path: Path = STATE_FILE) -> tuple[dict, list[dict]]:
    """Fetch, rebuild the summary and return (state, new events to announce).
    A failed source keeps its last good data and records the error. The first run
    only marks what it finds as seen (no flood of old news), except an FOMC reminder."""
    f = settings(cfg)
    now = now or dt.datetime.now(tz=ET)
    state = dict(state if state is not None else read_state(path))
    first_run = not state.get("seen")
    seen = set(state.get("seen") or [])
    errors = {}
    series = state.get("series") or {}
    try:
        start = now.date() - dt.timedelta(weeks=int(f["history_weeks"]) + int(f["regime_weeks"]) + 2)
        fresh = fetch_series(start, get)
        if any(fresh.values()):
            series = fresh
        else:
            errors["fred"] = "FRED returned no data"
    except Exception as exc:
        errors["fred"] = f"{type(exc).__name__}: {exc}"[:200]
    releases = state.get("releases") or []
    try:
        releases = parse_rss(get(FED_RSS))[:30]
    except Exception as exc:
        errors["rss"] = f"{type(exc).__name__}: {exc}"[:200]

    net = net_liquidity(series)
    reg = regime(net, int(f["regime_weeks"]), float(f["regime_threshold_b"]))
    candidates = data_events(series, f["thresholds_b"]) if series else []
    candidates += [r for r in releases if r["impact"] == "event"]
    candidates += fomc_events(now, f)
    if reg["regime"] in ("EXPANDING", "DRAINING") and reg["regime"] != state.get("regime", {}).get("regime"):
        candidates.append({"id": f"regime:{reg['regime']}:{reg['as_of']}", "at": now.isoformat(timespec="seconds"),
                           "day": reg["as_of"], "title": f"Net liquidity now {reg['regime']}",
                           "detail": f"{'+' if reg['change_b'] > 0 else '-'}{_b(reg['change_b'])} over {reg['weeks']} weeks "
                                     f"(balance sheet - TGA - reverse repo).",
                           "impact": "adds" if reg["regime"] == "EXPANDING" else "drains", "kind": "Liquidity regime",
                           "source": "FRED", "link": "https://fred.stlouisfed.org/series/WALCL"})
    new = [e for e in candidates if e["id"] not in seen]
    announce = [e for e in new if not first_run or e["kind"] == "FOMC meeting"]
    seen |= {e["id"] for e in new}

    events = new + [e for e in (state.get("events") or []) if e["id"] not in {n["id"] for n in new}]
    events.sort(key=lambda e: e.get("at") or "", reverse=True)
    latest = {sid: {"label": SERIES[sid][0], "date": pts[-1][0], "value_b": round(pts[-1][1], 1),
                    "change_b": round(pts[-1][1] - pts[-2][1], 1) if len(pts) > 1 else None}
              for sid, pts in series.items() if pts}
    state.update({
        "checked_at": now.isoformat(timespec="seconds"),
        "ok_at": now.isoformat(timespec="seconds") if not errors else state.get("ok_at"),
        "errors": errors,
        "series": series,
        "latest": latest,
        "net_liquidity": net[-int(f["history_weeks"]):],
        "regime": reg,
        "next_fomc": next_fomc(now, f),
        "blackout": blackout(now, f),
        "releases": releases,
        "events": events[:60],
        "seen": sorted(seen)[-500:],
    })
    write_state(state, path)
    return state, announce


# ---------------------------------------------------------------- text
IMPACT_ICON = {"adds": ":droplet:", "drains": ":small_red_triangle_down:", "event": ":bank:", "info": ":page_facing_up:"}


def event_message(e: dict) -> str:
    """One Slack post per event. The first line is what the dashboard feed shows."""
    head = f"{IMPACT_ICON.get(e['impact'], ':bank:')} **Fed liquidity: {e['title']}**"
    lines = [head]
    if e.get("detail"):
        lines.append(e["detail"])
    if e["impact"] in ("adds", "drains"):
        lines.append(f"_Effect: {'adds liquidity (tailwind for risk / long funds)' if e['impact'] == 'adds' else 'drains liquidity (headwind for risk / long funds)'}._")
    if e.get("link"):
        lines.append(f"<{e['link']}|{e.get('source') or 'source'}>")
    return "\n".join(lines)


def context_line(state: dict, now: dt.datetime) -> str | None:
    """One line for trade alerts and the morning outlook: next FOMC if close, regime."""
    if not state:
        return None
    parts = []
    nxt = state.get("next_fomc")
    if nxt:
        hours = (dt.datetime.fromisoformat(nxt["at"]) - now).total_seconds() / 3600
        d = dt.date.fromisoformat(nxt["date"])
        if -1 <= hours <= 0:
            parts.append("FOMC decision just out (14:00 ET), expect whipsaw")
        elif hours <= 72:
            when = "today" if d == now.date() else "tomorrow" if (d - now.date()).days == 1 else f"{d:%a}"
            parts.append(f"FOMC decision {when} 14:00 ET")
    reg = state.get("regime") or {}
    if reg.get("regime") in ("EXPANDING", "DRAINING", "NEUTRAL") and reg.get("change_b") is not None:
        sign = "+" if reg["change_b"] >= 0 else "-"
        parts.append(f"net liquidity {reg['regime'].lower()} ({sign}{_b(reg['change_b'])} in {reg['weeks']} wks)")
    rp = (state.get("latest") or {}).get("RPONTTLD")
    if rp and rp.get("value_b", 0) >= 5:
        parts.append(f"standing repo use {_b(rp['value_b'])}")
    if not parts:
        return None
    return ":bank: Fed: " + " · ".join(parts)


def summary_text(state: dict, now: dt.datetime) -> str:
    lines = ["Fed liquidity"]
    reg = state.get("regime") or {}
    net = state.get("net_liquidity") or []
    if net:
        lines.append(f"  Net liquidity {_b(net[-1][1])} (week of {net[-1][0]}), regime {reg.get('regime')}"
                     + (f", {reg['change_b']:+,.0f}B over {reg['weeks']} weeks" if reg.get("change_b") is not None else ""))
    for sid, x in (state.get("latest") or {}).items():
        ch = f" ({x['change_b']:+,.1f}B)" if x.get("change_b") is not None else ""
        lines.append(f"  {x['label']:<26} {x['value_b']:>10,.1f}B{ch}  {x['date']}")
    nxt = state.get("next_fomc")
    if nxt:
        lines.append(f"  Next FOMC decision {nxt['date']} 14:00 ET ({nxt['days']} days)")
    if state.get("blackout"):
        lines.append(f"  Trade alerts held until {state['blackout']['until']} (fed.blackout)")
    for e in (state.get("events") or [])[:8]:
        lines.append(f"  - {(e.get('at') or '')[:10]} {e['title']}")
    for k, v in (state.get("errors") or {}).items():
        lines.append(f"  ! {k}: {v}")
    return "\n".join(lines)
