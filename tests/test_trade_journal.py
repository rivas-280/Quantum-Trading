import datetime as dt
import json

import pytest

import trade_journal as tj
import web_dashboard as web
from test_web_dashboard import _post, server, state, write  # noqa: F401  (fixtures)

ET = tj.ET
T0 = dt.datetime(2026, 12, 1, 10, 0, tzinfo=ET)


def at(hours: float) -> dt.datetime:
    return T0 + dt.timedelta(hours=hours)


def pos(ticker, entry, shares, pid=None, source="webull", opened=None):
    return {"id": pid or f"webull-{ticker}", "ticker": ticker, "entry": entry, "shares": shares, "source": source,
            "opened": (opened or T0).isoformat()}


def run(steps):
    """[(hours, positions, prices, exit_prices)] -> journal after each step."""
    j = tj.load(tj.JOURNAL_FILE)
    for h, positions, prices, exits in steps:
        j, _ = tj.apply(j, positions, prices, at(h), exits)
    return j


def test_first_look_seeds_buys_at_cost_and_when_opened():
    j = run([(0, [pos("SOXL", 30.0, 100, opened=at(-5))], {"SOXL": 31.0}, None)])
    [f] = j["fills"]
    assert (f["side"], f["ticker"], f["shares"], f["price"], f["estimated"]) == ("buy", "SOXL", 100, 30.0, False)
    assert f["at"] == at(-5).isoformat() and "journal started" in f["note"]
    assert tj.diff(j, [pos("SOXL", 30.0, 100)], {}, at(1)) == []           # nothing changed: nothing recorded


def test_add_reduce_and_close_with_average_cost_pnl():
    j = run([
        (0, [], {}, None),
        (1, [pos("SOXL", 30.0, 100)], {"SOXL": 30.0}, None),                  # bought 100 @ 30
        (2, [pos("SOXL", 32.0, 200)], {"SOXL": 34.0}, None),                  # +100 @ 34 -> avg 32
        (3, [pos("SOXL", 32.0, 50)], {"SOXL": 36.0}, None),                   # sold 150 @ 36 (estimated)
        (4, [], {"SOXL": 30.0}, {"SOXL": 31.0}),                              # sold last 50 @ 31 (given)
    ])
    sides = [(f["side"], f["shares"], f["price"], f["estimated"]) for f in j["fills"]]
    assert sides == [("buy", 100, 30.0, False), ("buy", 100, 34.0, False), ("sell", 150, 36.0, True), ("sell", 50, 31.0, False)]
    trips, open_trips, realized = tj.round_trips(j["fills"])
    assert not open_trips and len(trips) == 1
    tr = trips[0]
    assert tr["pnl"] == pytest.approx(150 * 4 + 50 * -1) and tr["estimated"]
    assert tr["entry"] == pytest.approx(32.0) and tr["exit"] == pytest.approx((150 * 36 + 50 * 31) / 200)
    assert realized["SOXL"] == pytest.approx(550)
    assert tr["hours"] == 3


def test_manual_entry_replaced_by_webull_is_not_a_sale():
    manual = pos("SOXL", 30.0, 100, pid="SOXL-x", source=None)
    j = run([(0, [], {}, None), (1, [manual], {}, None), (2, [pos("SOXL", 30.0, 100)], {"SOXL": 33.0}, None)])
    assert [f["side"] for f in j["fills"]] == ["buy"]


def test_sell_without_a_price_falls_back_to_last_seen_then_cost():
    j = run([(0, [], {}, None), (1, [pos("TQQQ", 70.0, 10)], {"TQQQ": 72.0}, None), (2, [], {}, None)])
    assert j["fills"][-1]["price"] == 72.0 and j["fills"][-1]["estimated"]
    j = run([(0, [], {}, None), (1, [pos("UGL", 40.0, 5)], {}, None), (2, [], {}, None)])
    assert j["fills"][-1]["price"] == 40.0


def test_unsized_positions_give_percent_only():
    j = run([(0, [], {}, None), (1, [pos("SOXS", 20.0, None, pid="m1", source=None)], {}, None),
             (2, [], {}, {"SOXS": 22.0})])
    [tr], _, realized = tj.round_trips(j["fills"])
    assert tr["pnl"] is None and tr["pct"] == pytest.approx(10.0) and "SOXS" not in realized


def test_summarize_per_asset():
    j = run([
        (0, [], {}, None),
        (1, [pos("SOXL", 30.0, 100)], {}, None), (2, [], {}, {"SOXL": 33.0}),         # won +300
        (3, [pos("SOXL", 35.0, 10)], {}, None), (4, [], {}, {"SOXL": 34.0}),          # lost -10
        (5, [pos("SOXL", 40.0, 20), pos("SOXS", 10.0, 50)], {}, None),                # open now
    ])
    rows = [{"ticker": "SOXL", "shares": 20, "entry": 40.0, "price": 42.0, "pnl": 40.0, "market_value": 840.0},
            {"ticker": "SOXS", "shares": 50, "entry": 10.0, "price": 9.0, "pnl": -50.0, "market_value": 450.0}]
    s = tj.summarize(j["fills"], rows, at(6))
    soxl = next(a for a in s["assets"] if a["ticker"] == "SOXL")
    assert soxl["realized"] == 290 and soxl["unrealized"] == 40 and soxl["total"] == 330
    assert soxl["trades"] == 2 and soxl["wins"] == 1 and soxl["win_rate"] == 50.0 and soxl["open"]
    assert soxl["avg_cost"] == 40.0 and soxl["unrealized_pct"] == pytest.approx(5.0)
    assert soxl["realized_today"] == 290
    assert s["total"]["realized"] == 290 and s["total"]["unrealized"] == -10 and s["total"]["trades"] == 2
    assert [t["pnl"] for t in s["trades"]] == [-10, 300]                    # newest first
    assert {t["ticker"] for t in s["open"]} == {"SOXL", "SOXS"}


def test_record_and_forget_on_disk(tmp_path):
    p = tmp_path / "j.json"
    manual = pos("TNA", 40.0, 10, pid="TNA-1", source=None)
    tj.record([], {}, at(0), path=p)
    assert [f["side"] for f in tj.record([manual], {}, at(1), path=p)] == ["buy"]
    assert tj.forget("TNA-1", [], path=p) == 1
    j = tj.load(p)
    assert j["fills"] == [] and j["snapshot"] == {}


def test_web_close_records_sale_and_delete_does_not(server, state):  # noqa: F811
    write(state / "positions.json", {"positions": []})
    tj.record([], {}, at(0))
    assert _post(server, "/api/positions", {"add": {"ticker": "soxl", "price": "30", "shares": "100"}})[0] == 200
    pid = json.loads((state / "positions.json").read_text())["positions"][0]["id"]
    assert _post(server, "/api/positions", {"close": pid, "price": "abc"})[0] == 400
    code, body = _post(server, "/api/positions", {"close": pid, "price": "$33.50"})
    assert code == 200 and json.loads(body)["estimated"] is False
    fills = tj.load()["fills"]
    assert [(f["side"], f["price"], f["estimated"]) for f in fills] == [("buy", 30.0, False), ("sell", 33.5, False)]
    assert _post(server, "/api/positions", {"add": {"ticker": "tna", "price": "40", "shares": "1"}})[0] == 200
    pid = json.loads((state / "positions.json").read_text())["positions"][0]["id"]
    assert _post(server, "/api/positions", {"remove": pid})[0] == 200
    assert len(tj.load()["fills"]) == 2                                      # the mistaken TNA buy is gone
    got = web.build_state(at(1))
    soxl = got["pnl"]["assets"][0]
    assert soxl["ticker"] == "SOXL" and soxl["realized"] == 350.0 and not soxl["open"]
