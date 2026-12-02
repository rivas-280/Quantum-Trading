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
    import webull_source
    (tmp_path / "webull_credentials.yaml").write_text("app_key: k\napp_secret: s\n")      # dummy, never sent
    monkeypatch.setattr(webull_source, "CREDENTIALS_FILE", tmp_path / "webull_credentials.yaml")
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
    assert cfg["webull_account"]["enabled"] is True and scan.account_value(cfg) == 20000.0


class _Res:
    def __init__(self, body, status=200):
        self._body, self.status_code = body, status

    def json(self):
        return self._body


class _FakeTrade:
    """Three accounts like a real key: cash (empty), futures (empty), margin (holdings)."""

    def __init__(self, calls, limited=0):
        accounts = [{"account_id": "A0001", "account_type": "CASH", "account_label": "Individual Cash"},
                    {"account_id": "F0002", "account_type": "MARGIN", "account_class": "FUTURES", "account_label": "Futures"},
                    {"account_id": "M0003", "account_type": "MARGIN", "account_label": "Individual Margin"}]
        holdings = {"M0003": [{"symbol": "SOXS", "instrument_type": "EQUITY", "quantity": "79", "cost": "1500",
                               "cost_price": "18.99", "last_price": "18.40", "market_value": "1453.6"},
                              {"symbol": "SPY", "instrument_type": "EQUITY", "quantity": "0.0016", "cost_price": "600"}]}
        balances = {"M0003": {"total_net_liquidation_value": "2600.92", "total_cash_balance": "-881.79"}}
        self.limited = limited

        def positions(aid):
            calls.append(("positions", aid))
            if self.limited:
                self.limited -= 1
                raise RuntimeError("TOO_MANY_REQUESTS: slow down")
            return _Res(holdings.get(aid, []))

        def balance(aid):
            calls.append(("balance", aid))
            return _Res(balances.get(aid, {"total_net_liquidation_value": "0", "total_cash_balance": "0"}))

        self.account_v2 = type("V2", (), {})()
        self.account_v2.get_account_list = lambda: calls.append(("list",)) or _Res(accounts)
        self.account_v2.get_account_position = positions
        self.account_v2.get_account_balance = balance


@pytest.fixture
def fake_trade(monkeypatch):
    calls = []
    holder = {}
    monkeypatch.setattr(wa, "trade_client", lambda *a, **k: holder.setdefault("tc", _FakeTrade(calls)))
    monkeypatch.setattr(wa.time, "sleep", lambda s: None)
    monkeypatch.setattr(wa, "_preferred", None)
    return calls, holder


def test_fetch_picks_the_account_with_holdings_and_skips_futures(fake_trade):
    calls, _ = fake_trade
    got = wa.fetch()
    assert got["account_id_suffix"] == "0003" and got["account_label"] == "Individual Margin"
    assert got["account_value"] == 2600.92 and got["cash"] == -881.79
    assert [(p["ticker"], p["shares"], p["cost"]) for p in got["positions"]] == [("SOXS", 79.0, 18.99)]   # SPY dust dropped
    assert ("positions", "F0002") not in calls                             # futures account never read
    assert [c["suffix"] for c in got["checked"]] == ["0001", "0003"]
    calls.clear()
    wa.fetch()                                                             # remembered: straight to the margin account
    assert calls == [("list",), ("positions", "M0003"), ("balance", "M0003")]


def test_fetch_with_account_id_reads_only_that_one(fake_trade):
    calls, _ = fake_trade
    got = wa.fetch("A0001")
    assert got["positions"] == [] and calls == [("positions", "A0001"), ("balance", "A0001")]


def test_fetch_retries_when_rate_limited(fake_trade):
    calls, holder = fake_trade
    holder["tc"] = _FakeTrade(calls, limited=1)
    assert wa.fetch()["account_id_suffix"] == "0003"


def test_pick_account_without_holdings_takes_the_largest():
    got = wa.pick_account([{"id": "1", "positions": [], "account_value": 0.0},
                           {"id": "2", "positions": [], "account_value": 50.0}])
    assert got["id"] == "2" and wa.pick_account([]) is None


def test_parse_balance_reads_total_net_liquidation_value():
    assert wa.parse_balance({"total_net_liquidation_value": "2600.92", "total_cash_balance": "-881.79",
                             "account_currency_assets": [{"net_liquidation_value": "1"}]}) == \
        {"account_value": 2600.92, "cash": -881.79}


def test_sync_skips_quietly_without_a_webull_key(files, monkeypatch):
    (files / "webull_credentials.yaml").unlink()
    monkeypatch.setattr(wa, "fetch", lambda *a, **k: pytest.fail("must not call Webull"))
    assert scan.sync_webull_account({"webull_account": {"enabled": True}}, NOW) is None
