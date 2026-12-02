import datetime as dt
import json
import sys
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parents[1] / ".claude" / "skills" / "etf-signal-scanner"
sys.path.insert(0, str(SKILL / "scripts"))
import scan  # noqa: E402
import webull_account as wa  # noqa: E402

ET = scan.ET
NOW = dt.datetime(2026, 12, 1, 10, 0, tzinfo=ET)


def test_parse_positions_v2_layout():
    body = [{"symbol": "SOXL", "instrument_type": "EQUITY", "quantity": "100", "cost_price": "31.25",
             "last_price": "33.10", "market_value": "3310", "unrealized_profit_loss": "185"},
            {"symbol": "AAPL250117C00200000", "instrument_type": "OPTION", "quantity": "1", "cost_price": "2.5"},
            {"symbol": "TQQQ", "instrument_type": "ETF", "quantity": "0", "cost_price": "50"}]
    assert wa.parse_positions(body) == [{"ticker": "SOXL", "shares": 100.0, "cost": 31.25, "price": 33.1,
                                         "market_value": 3310.0, "unrealized_pl": 185.0}]


def test_parse_positions_v1_layout_with_nested_instrument():
    body = {"holdings": [{"instrument": {"symbol": "erx"}, "qty": 40, "unit_cost": 61.5}], "has_next": False}
    got = wa.parse_positions(body)
    assert got[0]["ticker"] == "ERX" and got[0]["shares"] == 40 and got[0]["cost"] == 61.5


def test_parse_accounts_and_balance():
    assert wa.parse_accounts([{"account_id": "A1", "account_type": "MARGIN"}, {"account_id": "A1"}]) == ["A1"]
    assert wa.parse_accounts({"data": [{"subscription_id": "9", "account_id": "B2"}]}) == ["B2"]
    assert wa.parse_balance({"total_asset": "25000.5", "total_cash_balance": "1200"}) == \
        {"account_value": 25000.5, "cash": 1200.0}
    nested = {"account_currency_assets": [{"currency": "USD", "net_liquidation_value": "18000", "cash_balance": "50"}]}
    assert wa.parse_balance(nested) == {"account_value": 18000.0, "cash": 50.0}


def test_fetch_picks_the_account_that_holds_positions(monkeypatch):
    accounts = [{"account_id": "CASH1", "account_class": "INDIVIDUAL_CASH"},
                {"account_id": "FUT2", "account_type": "MARGIN", "account_class": "FUTURES"},
                {"account_id": "MRG3", "account_class": "INDIVIDUAL_MARGIN"}]
    assert wa.stock_accounts_first(accounts) == ["CASH1", "MRG3", "FUT2"]
    held = {"MRG3": [{"symbol": "SOXS", "instrument_type": "EQUITY", "quantity": "79", "cost_price": "20"}]}
    calls = []

    class V2:
        get_account_list = staticmethod(lambda: accounts)
        get_account_position = staticmethod(lambda a: calls.append(a) or held.get(a, []))
        get_account_balance = staticmethod(lambda a: {"total_asset": "2600" if a == "MRG3" else "0"})

    monkeypatch.setattr(wa, "trade_client", lambda: type("TC", (), {"account_v2": V2})())
    monkeypatch.setattr(wa.time, "sleep", lambda s: None)
    got = wa.fetch()
    assert calls == ["CASH1", "MRG3"]          # futures never asked; stops at the first with holdings
    assert got["account_id_suffix"] == "MRG3" and got["account_value"] == 2600.0
    assert [p["ticker"] for p in got["positions"]] == ["SOXS"]
    held.clear()
    assert wa.fetch()["account_id_suffix"] == "ASH1"   # nothing held anywhere: first stock account


def test_field_names_never_include_values():
    names = wa.field_names([{"symbol": "SECRET", "nested": {"cost_price": 1}}])
    assert names == ["[].symbol", "[].nested", "[].nested.cost_price"]
    assert "SECRET" not in json.dumps(names)


def test_merge_positions_replaces_manual_duplicates_and_keeps_opened():
    existing = [{"id": "SOXL-1", "ticker": "SOXL", "entry": 30, "shares": 50, "opened": "2026-11-20"},
                {"id": "TNA-1", "ticker": "TNA", "entry": 40, "opened": "2026-11-25"},
                {"id": "webull-ERX", "ticker": "ERX", "entry": 60, "shares": 10, "opened": "2026-11-28T10:00:00-05:00",
                 "source": "webull"},
                {"id": "webull-FAS", "ticker": "FAS", "entry": 90, "shares": 5, "opened": "2026-11-27", "source": "webull"}]
    held = [{"ticker": "SOXL", "shares": 100.0, "cost": 31.25}, {"ticker": "ERX", "shares": 12.0, "cost": 61.0}]
    merged, summary = wa.merge_positions(existing, held, NOW)
    by_id = {p["id"]: p for p in merged}
    assert set(by_id) == {"webull-ERX", "webull-SOXL", "TNA-1"}
    assert by_id["webull-ERX"]["opened"] == "2026-11-28T10:00:00-05:00" and by_id["webull-ERX"]["shares"] == 12.0
    assert by_id["webull-SOXL"]["opened"] == "2026-12-01T10:00:00-05:00" and by_id["webull-SOXL"]["entry"] == 31.25
    assert summary == {"webull": 2, "manual_kept": 1, "manual_replaced": 1, "closed": ["webull-FAS"]}


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.setattr(scan, "POSITIONS_FILE", tmp_path / "positions.json")
    monkeypatch.setattr(scan, "ACCOUNT_FILE", tmp_path / "account.json")
    return tmp_path


def test_sync_writes_positions_and_account_value_and_respects_interval(files, monkeypatch):
    cfg = {"webull_account": {"enabled": True, "sync_minutes": 15}, "risk": {}}
    calls = []
    monkeypatch.setattr(wa, "fetch", lambda aid, show_fields=False: calls.append(aid) or {
        "account_id_suffix": "1234", "accounts": 1, "account_value": 25000.0, "cash": 500.0,
        "positions": [{"ticker": "SOXL", "shares": 100.0, "cost": 31.25}]})
    out = scan.sync_webull_account(cfg, NOW)
    assert out["webull"] == 1 and out["account_value"] == 25000.0
    assert [p["ticker"] for p in scan.read_positions()] == ["SOXL"]
    assert scan.account_value(cfg) == 25000.0
    assert json.loads((files / "account.json").read_text())["account"] == "...1234"
    assert scan.sync_webull_account(cfg, NOW + dt.timedelta(minutes=5)) is None          # not due yet
    assert scan.sync_webull_account(cfg, NOW + dt.timedelta(minutes=16)) is not None
    assert len(calls) == 2
    history = json.loads((files / "account.json").read_text())["history"]
    assert [v for _, v in history] == [25000.0, 25000.0]                       # for the web dashboard chart
    assert scan.account_value({"risk": {"account_value": 1000}}) == 1000.0               # config wins


def test_sync_failure_keeps_positions_and_never_raises(files, monkeypatch):
    cfg = {"webull_account": {"enabled": True}}
    scan.write_json_atomic(scan.POSITIONS_FILE, {"positions": [{"id": "TNA-1", "ticker": "TNA", "entry": 40}]})

    def boom(aid, show_fields=False):
        raise wa.AccountError("login failed: token expired")
    monkeypatch.setattr(wa, "fetch", boom)
    out = scan.sync_webull_account(cfg, NOW)
    assert "token expired" in out["error"]
    assert [p["ticker"] for p in scan.read_positions()] == ["TNA"]
    assert scan.sync_webull_account({"webull_account": {"enabled": False}}, NOW + dt.timedelta(hours=1)) is None


def test_cli_prints_positions_without_saving(files, monkeypatch, capsys):
    monkeypatch.setattr(wa, "fetch", lambda aid, show_fields=False: {
        "account_id_suffix": "1234", "accounts": 1, "account_value": 25000.0, "cash": None,
        "positions": [{"ticker": "SOXL", "shares": 100.0, "cost": 31.25, "price": 33.1, "unrealized_pl": 185.0}],
        "fields": {"positions": ["[].symbol"]} if show_fields else None})
    assert scan.main(["--webull-positions", "--no-state", "--show-fields"]) == 0
    out = capsys.readouterr().out
    assert "$25,000.00" in out and "SOXL" in out and "185.00" in out and "positions fields: [].symbol" in out
    assert not (files / "positions.json").exists() and not (files / "account.json").exists()


def test_trade_plan_sizes_in_dollars_from_synced_account(files, tmp_path, monkeypatch):
    scan.write_json_atomic(scan.ACCOUNT_FILE, {"account_value": 20000.0})
    cfg = scan.load_config(SKILL / "config.yaml")
    assert cfg["webull_account"]["enabled"] is False and scan.account_value(cfg) == 20000.0
