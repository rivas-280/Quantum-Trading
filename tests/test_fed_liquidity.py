"""Fed liquidity tracker (scripts/fed_liquidity.py) and its hooks in scan.py: no network."""
import datetime as dt
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / ".claude" / "skills" / "etf-signal-scanner" / "scripts"))

import fed_liquidity as fl  # noqa: E402
import scan  # noqa: E402

ET = fl.ET

# Wednesdays; WALCL in millions, TGA in millions (auto), RRP / repo in billions.
CSV = """observation_date,WALCL,WDTGAL,RRPONTSYD,WRESBAL,RPONTTLD,WLCFLPCL
2026-10-28,6600000,850000,150,3000,0,2000
2026-10-29,,,140,,0,
2026-11-04,6590000,860000,130,2990,.,2100
2026-11-11,6580000,870000,120,2980,0,2100
2026-11-18,6570000,880000,110,2970,0,2100
2026-11-25,6540000,960000,40,2870,12.5,9000
"""

RSS = """<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0"><channel><title>FRB: Press Release - Monetary Policy</title>
<item><title>Federal Reserve issues FOMC statement</title><link><![CDATA[https://www.federalreserve.gov/a.htm]]></link>
<pubDate><![CDATA[Wed, 28 Oct 2026 18:00:00 GMT]]></pubDate><category>Monetary Policy</category></item>
<item><title>Minutes of the Federal Open Market Committee, October 27-28, 2026</title><link><![CDATA[https://www.federalreserve.gov/b.htm]]></link>
<pubDate><![CDATA[Wed, 18 Nov 2026 19:00:00 GMT]]></pubDate></item>
<item><title>Federal Reserve announces changes to standing repo facility</title><link><![CDATA[https://www.federalreserve.gov/c.htm]]></link>
<pubDate><![CDATA[Mon, 30 Nov 2026 20:00:00 GMT]]></pubDate></item>
</channel></rss>"""


def fake_get(csv_text=CSV, rss_text=RSS):
    def get(url, timeout=20):
        if "fred" in url:
            if isinstance(csv_text, Exception):
                raise csv_text
            return csv_text
        if isinstance(rss_text, Exception):
            raise rss_text
        return rss_text
    return get


def test_fred_csv_parses_and_converts_to_billions():
    raw = fl.parse_fred_csv(CSV)
    assert raw["WALCL"][0] == ("2026-10-28", 6600000.0)
    assert ("2026-11-04", 0.0) not in raw["RPONTTLD"]            # "." skipped
    s = fl.fetch_series(dt.date(2026, 10, 1), fake_get())
    assert s["WALCL"][-1] == ("2026-11-25", 6540.0)
    assert s["WDTGAL"][-1][1] == 960.0                             # millions detected from size
    assert s["WRESBAL"][-1][1] == 2870.0                           # already billions
    assert s["WLCFLPCL"][-1][1] == 9.0


def test_old_date_header_still_works():
    raw = fl.parse_fred_csv("DATE,WALCL\n2026-11-25,6540000\n")
    assert raw["WALCL"] == [("2026-11-25", 6540000.0)]


def test_net_liquidity_and_regime():
    s = fl.fetch_series(dt.date(2026, 10, 1), fake_get())
    net = fl.net_liquidity(s)
    assert net[0] == ("2026-10-28", 6600 - 850 - 150)
    assert net[-1] == ("2026-11-25", 6540 - 960 - 40)
    r = fl.regime(net, weeks=4, threshold=75)
    assert r["change_b"] == pytest.approx((6540 - 960 - 40) - (6600 - 850 - 150))   # -60
    assert r["regime"] == "NEUTRAL"
    assert fl.regime(net, weeks=4, threshold=50)["regime"] == "DRAINING"
    assert fl.regime(net[:2], weeks=4)["regime"] == "UNKNOWN"


def test_data_events_flag_big_moves():
    s = fl.fetch_series(dt.date(2026, 10, 1), fake_get())
    ev = {e["kind"]: e for e in fl.data_events(s, fl.DEFAULTS["thresholds_b"])}
    assert ev["Fed balance sheet"]["impact"] == "drains"            # -30B week
    assert ev["Treasury General Account"]["impact"] == "drains"     # +80B TGA
    assert ev["Overnight reverse repo"]["impact"] == "adds"         # -70B RRP
    assert ev["Bank reserves"]["impact"] == "drains"                # -100B
    assert "12.5" in ev["Standing repo facility"]["title"]
    assert ev["Discount window"]["impact"] == "adds"
    assert ev["Fed balance sheet"]["at"].startswith("2026-11-26T16:30")   # H.4.1 is out Thursday


def test_rss_classification():
    items = fl.parse_rss(RSS)
    assert [i["kind"] for i in items] == ["Liquidity facility", "Minutes", "FOMC statement"]
    assert items[0]["impact"] == "event" and items[1]["impact"] == "info"
    assert items[0]["link"] == "https://www.federalreserve.gov/c.htm"


def test_next_fomc_and_strategy_meeting_skipped():
    f = fl.settings({})
    n = fl.next_fomc(dt.datetime(2026, 12, 2, 18, 0, tzinfo=ET), f)
    assert n["date"] == "2026-12-09" and n["days"] == 7
    assert fl.next_fomc(dt.datetime(2026, 12, 9, 14, 30, tzinfo=ET), f)["date"] == "2026-12-09"   # today until 15:00
    assert fl.next_fomc(dt.datetime(2026, 12, 9, 15, 30, tzinfo=ET), f)["date"] == "2027-01-27"
    assert fl.next_fomc(dt.datetime(2027, 10, 1, tzinfo=ET), f)["date"] == "2027-11-17"          # Oct 2027 = strategy only


def test_blackout_only_when_enabled():
    at = dt.datetime(2026, 12, 9, 10, 0, tzinfo=ET)
    assert fl.blackout(at, fl.settings({})) is None                                     # inform only by default
    on = fl.settings({"fed": {"blackout": {"enabled": True}}})
    assert fl.blackout(at, on)["until"].startswith("2026-12-10T08:00")
    assert fl.blackout(dt.datetime(2026, 12, 7, 10, 0, tzinfo=ET), on) is None


def test_refresh_first_run_is_quiet_then_announces_new(tmp_path):
    path = tmp_path / "fed.json"
    now = dt.datetime(2026, 12, 2, 18, 0, tzinfo=ET)
    state, new = fl.refresh({}, now, state={}, get=fake_get(), path=path)
    assert new == []                                        # first run: seed, don't flood Slack
    assert state["net_liquidity"][-1][1] == 5540
    assert state["next_fomc"]["date"] == "2026-12-09"
    assert path.exists()
    # next day: the FOMC reminder (day before) and a new release
    rss2 = RSS.replace("<channel><title>FRB: Press Release - Monetary Policy</title>",
                       "<channel><title>x</title><item><title>Federal Reserve announces emergency lending facility</title>"
                       "<link>https://www.federalreserve.gov/d.htm</link><pubDate>Tue, 08 Dec 2026 15:00:00 GMT</pubDate></item>")
    later = dt.datetime(2026, 12, 8, 9, 0, tzinfo=ET)
    state, new = fl.refresh({}, later, state=state, get=fake_get(rss_text=rss2), path=path)
    titles = [e["title"] for e in new]
    assert any("FOMC decision tomorrow" in t for t in titles)
    assert any("emergency lending" in t for t in titles)
    state, again = fl.refresh({}, later, state=state, get=fake_get(rss_text=rss2), path=path)
    assert again == []                                      # seen events aren't repeated


def test_refresh_keeps_last_data_when_a_source_fails(tmp_path):
    path = tmp_path / "fed.json"
    now = dt.datetime(2026, 12, 2, 18, 0, tzinfo=ET)
    state, _ = fl.refresh({}, now, state={}, get=fake_get(), path=path)
    state, _ = fl.refresh({}, now, state=state, get=fake_get(csv_text=OSError("blocked"), rss_text=OSError("down")), path=path)
    assert "blocked" in state["errors"]["fred"] and "down" in state["errors"]["rss"]
    assert state["net_liquidity"][-1][1] == 5540


def test_due_runs_faster_on_decision_afternoon():
    f = fl.settings({})
    st = {"checked_at": dt.datetime(2026, 12, 9, 14, 0, tzinfo=ET).isoformat()}
    assert fl.due(dt.datetime(2026, 12, 9, 14, 6, tzinfo=ET), st, f)
    st = {"checked_at": dt.datetime(2026, 12, 8, 14, 0, tzinfo=ET).isoformat()}
    assert not fl.due(dt.datetime(2026, 12, 8, 14, 6, tzinfo=ET), st, f)
    assert fl.due(dt.datetime(2026, 12, 8, 14, 31, tzinfo=ET), st, f)


def test_context_line_and_alert_hook():
    now = dt.datetime(2026, 12, 8, 10, 0, tzinfo=ET)
    state = {"next_fomc": {"date": "2026-12-09", "at": "2026-12-09T14:00-05:00"},
             "regime": {"regime": "DRAINING", "change_b": -120.0, "weeks": 4},
             "latest": {"RPONTTLD": {"value_b": 12.5}}}
    line = fl.context_line(state, now)
    assert "FOMC decision tomorrow 14:00 ET" in line and "draining (-$120B in 4 wks)" in line and "standing repo" in line
    msg = scan.with_fed("head\nbody\n_Screening alert, not financial advice._", {"line": line})
    assert msg.splitlines()[-2] == line and msg.splitlines()[-1].startswith("_Screening")
    assert scan.with_fed("x", {"line": None}) == "x"
    assert fl.context_line({}, now) is None


def test_fed_context_respects_switches():
    now = dt.datetime(2026, 12, 9, 10, 0, tzinfo=ET)
    state = {"next_fomc": {"date": "2026-12-09", "at": "2026-12-09T14:00-05:00"}}
    assert scan.fed_context({"fed": {"enabled": False}}, now, state) == {"line": None, "blackout": None}
    c = scan.fed_context({}, now, state)
    assert "today" in c["line"] and c["blackout"] is None
    c = scan.fed_context({"fed": {"blackout": {"enabled": True}}}, now, state)
    assert c["blackout"] is not None


def test_event_message_feed_kind():
    e = {"title": "Fed balance sheet shrank $30B in a week", "detail": "d", "impact": "drains",
         "link": "https://fred.stlouisfed.org/series/WALCL", "source": "FRED (H.4.1)"}
    text = fl.event_message(e)
    assert "headwind" in text
    assert scan.feed_entry(text)["kind"] == "Fed"
