"""Read-only Webull account data for the scanner: positions and account value.

Uses the same App Key / App Secret (../webull_credentials.yaml) and approved
login token (../state/webull_token/) as webull_source.py. Only account-list,
balance and positions requests are made: nothing here can place, change or
cancel an order.

What it's used for:
  * state/positions.json gets your Webull holdings (ticker, average cost,
    shares), so the dashboard, the -10% loss alerts and the trade-plan
    "you hold ..." warnings work without typing positions in;
  * state/account.json gets the account value, which sizes trade plans in
    dollars (config risk.account_value overrides it).

Which account: webull_account.account_id if set; otherwise the first account
(futures ones skipped) that holds stock / ETF positions, else the one with the
most value. The pick is remembered while the scanner runs, so a normal sync is
two calls, spaced a second apart for Webull's rate limit.

Webull's response layout differs between API versions, so parsing accepts the
common field names (symbol/ticker, quantity/qty, cost_price/unit_cost, ...).
`scan.py --webull-positions --show-fields` prints the field NAMES a response
used (never values) when something isn't recognised.
"""

from __future__ import annotations

import datetime as dt
import math
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import webull_source as wb

ET = ZoneInfo("America/New_York")
SKILL_DIR = Path(__file__).resolve().parent.parent
ACCOUNT_FILE = SKILL_DIR / "state" / "account.json"

SYMBOL_KEYS = ("symbol", "ticker", "disp_symbol", "instrument_symbol")
QTY_KEYS = ("quantity", "qty", "position", "total_quantity", "holding_quantity")
COST_KEYS = ("cost_price", "unit_cost", "avg_cost", "average_cost", "avg_price", "cost_basis_price")
LAST_KEYS = ("last_price", "price", "market_price", "close_price")
VALUE_KEYS = ("market_value", "position_market_value", "total_market_value")
PL_KEYS = ("unrealized_profit_loss", "unrealized_pl", "unrealized_pnl", "unrealized_profit")
TYPE_KEYS = ("instrument_type", "asset_type", "sec_type", "category")
ACCOUNT_VALUE_KEYS = ("total_net_liquidation_value", "net_liquidation_value", "net_liquidation", "total_asset", "total_assets",
                      "total_net_asset", "account_value", "net_account_value")
CASH_KEYS = ("total_cash_balance", "cash_balance", "cash", "settled_cash")
MIN_POSITION_USD = 5.0
LIST_KEYS = ("holdings", "positions", "position_list", "items", "data", "list", "result")


class AccountError(wb.WebullError):
    """Anything that stops reading the account."""


# ---------------------------------------------------------------- parsing (pure, tested)

def _first(d: dict, keys: tuple[str, ...]):
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    for v in d.values():                       # e.g. {"instrument": {"symbol": ...}}
        if isinstance(v, dict):
            got = _first(v, keys)
            if got is not None:
                return got
    return None


def _float(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _records(body) -> list[dict]:
    """The list of row dicts in a response: a bare list, or the first list under a usual key."""
    if isinstance(body, list):
        return [r for r in body if isinstance(r, dict)]
    if isinstance(body, dict):
        for k in LIST_KEYS:
            if k in body:
                got = _records(body[k])
                if got:
                    return got
        for v in body.values():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return _records(v)
    return []


def parse_account_list(body) -> list[dict]:
    """[{id, kind, label}] from an account-list (or app-subscriptions) response, in Webull's order.
    kind is account_type / account_class upper-cased (e.g. CASH, MARGIN); label e.g. "Individual Margin"."""
    out, seen = [], set()
    for r in _records(body):
        aid = r.get("account_id") or r.get("accountId") or r.get("id")
        if not aid or str(aid) in seen:
            continue
        seen.add(str(aid))
        kind = " ".join(str(r.get(k) or "") for k in ("account_type", "account_class")).strip().upper()
        out.append({"id": str(aid), "kind": kind, "label": str(r.get("account_label") or r.get("account_type") or "")})
    return out


def parse_accounts(body) -> list[str]:
    """Account ids from an account-list (or app-subscriptions) response."""
    return [a["id"] for a in parse_account_list(body)]


def is_futures(account: dict) -> bool:
    """Futures, crypto or options-only accounts can't hold the ETFs the scanner tracks."""
    text = f"{account.get('kind', '')} {account.get('label', '')}".upper()
    return any(k in text for k in ("FUTURE", "CRYPTO", "OPTION"))


def pick_account(checked: list[dict]) -> dict | None:
    """Of the accounts read ({id, label, positions, account_value, ...}), the one to use: the first
    holding stock / ETF positions, else the one with the largest account value, else the first."""
    if not checked:
        return None
    with_positions = [a for a in checked if a.get("positions")]
    if with_positions:
        return with_positions[0]
    return max(checked, key=lambda a: a.get("account_value") or 0)


def parse_positions(body) -> list[dict]:
    """[{ticker, shares, cost, price, market_value, unrealized_pl}] for long stock/ETF holdings."""
    out = []
    for r in _records(body):
        kind = str(_first(r, TYPE_KEYS) or "").upper()
        if kind and not any(k in kind for k in ("STOCK", "EQUITY", "ETF", "EQ")):
            continue                           # options, crypto, ...: not something the scanner prices
        ticker = str(_first(r, SYMBOL_KEYS) or "").strip().upper()
        shares, cost = _float(_first(r, QTY_KEYS)), _float(_first(r, COST_KEYS))
        if not ticker or not shares or shares <= 0 or not cost or cost <= 0:
            continue
        if shares * cost < MIN_POSITION_USD:
            continue                           # a fractional leftover (e.g. 0.0016 SPY): not worth alerts
        out.append({"ticker": ticker, "shares": shares, "cost": cost,
                    "price": _float(_first(r, LAST_KEYS)), "market_value": _float(_first(r, VALUE_KEYS)),
                    "unrealized_pl": _float(_first(r, PL_KEYS))})
    return out


def parse_balance(body) -> dict:
    """{account_value, cash} from a balance response (None where not found)."""
    row = body if isinstance(body, dict) else {}
    value = _float(_first(row, ACCOUNT_VALUE_KEYS))
    cash = _float(_first(row, CASH_KEYS))
    if value is None:                          # e.g. {"account_currency_assets": [{...}]}
        for r in _records(row):
            value = value if value is not None else _float(_first(r, ACCOUNT_VALUE_KEYS))
            cash = cash if cash is not None else _float(_first(r, CASH_KEYS))
    return {"account_value": value, "cash": cash}


def field_names(body, depth: int = 0) -> list[str]:
    """Key names in a response (never values), for diagnosing an unrecognised layout."""
    names: list[str] = []
    if depth > 3:
        return names
    if isinstance(body, dict):
        for k, v in body.items():
            names.append(k)
            names += [f"{k}.{n}" for n in field_names(v, depth + 1)]
    elif isinstance(body, list) and body:
        names += [f"[].{n}" for n in field_names(body[0], depth + 1)]
    return names


def merge_positions(existing: list[dict], held: list[dict], now: dt.datetime) -> tuple[list[dict], dict]:
    """New positions.json list: Webull holdings (id webull-TICKER, keeping when each was
    first seen), plus manual entries for tickers Webull doesn't hold. A manual entry for
    a ticker Webull holds is replaced, since it would double-count it."""
    stamp = now.astimezone(ET).isoformat(timespec="seconds")
    prev = {p.get("id"): p for p in existing if p.get("source") == "webull"}
    webull_tickers = {h["ticker"] for h in held}
    out = []
    for h in sorted(held, key=lambda x: x["ticker"]):
        pid = f"webull-{h['ticker']}"
        out.append({"id": pid, "ticker": h["ticker"], "entry": round(h["cost"], 4), "shares": h["shares"],
                    "opened": (prev.get(pid) or {}).get("opened") or stamp, "source": "webull"})
    manual = [p for p in existing if p.get("source") != "webull"]
    kept = [p for p in manual if str(p.get("ticker", "")).upper() not in webull_tickers]
    summary = {"webull": len(out), "manual_kept": len(kept), "manual_replaced": len(manual) - len(kept),
               "closed": sorted(set(prev) - {p["id"] for p in out})}
    return out + kept, summary


# ---------------------------------------------------------------- Webull calls

def trade_client(token_wait: int = wb.SCAN_TOKEN_WAIT):
    """A logged-in, read-only-used Webull TradeClient (same keys and token as the data client)."""
    creds = wb.load_credentials()
    wb._quiet_sdk_logging()
    try:
        from webull.core.client import ApiClient
        from webull.trade.trade_client import TradeClient
    except ImportError:
        raise AccountError("the Webull SDK isn't installed: run windows\\install.ps1 again "
                           "(or pip install webull-openapi-python-sdk)") from None
    api = ApiClient(creds["app_key"], creds["app_secret"], creds["region"],
                    token_check_duration_seconds=max(5, int(token_wait)), token_check_interval_seconds=5)
    api.add_endpoint(creds["region"], creds["endpoint"])
    wb.TOKEN_DIR.mkdir(parents=True, exist_ok=True)
    api.set_token_dir(str(wb.TOKEN_DIR))
    api._stream_logger_set = True              # no console / file logging of request headers
    api._file_logger_set = True
    try:
        return TradeClient(api)
    except Exception as exc:
        raise AccountError(f"login failed: {wb.describe_error(exc)}") from None


def _body(response):
    if hasattr(response, "json"):
        return response.json()
    return response


def _call(fn, *args, retries: int = 2):
    for attempt in range(retries + 1):
        try:
            res = fn(*args)
        except Exception as exc:
            if attempt < retries and "TOO_MANY_REQUESTS" in str(exc).upper():
                time.sleep(2 * (attempt + 1))       # Webull's per-second limit: wait and try again
                continue
            raise AccountError(wb.describe_error(exc)) from None
        if getattr(res, "status_code", 200) == 429 and attempt < retries:
            time.sleep(2 * (attempt + 1))
            continue
        break
    status = getattr(res, "status_code", 200)
    if status != 200:
        text = getattr(res, "text", "")
        raise AccountError(f"HTTP {status}: {wb.describe_error(RuntimeError(str(text)[:300]))}")
    return _body(res)


_preferred: str | None = None          # the account picked last time: read first, so a sync is 2 calls


def fetch(account_id: str | None = None, show_fields: bool = False, pause: float = 1.0) -> dict:
    """Positions and balance of one account: account_id if given, else the one holding your
    stock / ETF positions (futures accounts are skipped), else the one with the most value."""
    global _preferred
    tc = trade_client()
    raw: dict = {}

    def read(acct: dict) -> dict:
        raw[f"positions {acct['id'][-4:]}"] = pos = _call(tc.account_v2.get_account_position, acct["id"])
        time.sleep(pause)
        raw[f"balance {acct['id'][-4:]}"] = bal = _call(tc.account_v2.get_account_balance, acct["id"])
        return {**acct, "positions": parse_positions(pos), **parse_balance(bal)}

    if account_id:
        accounts = [{"id": str(account_id), "kind": "", "label": ""}]
    else:
        raw["accounts"] = _call(tc.account_v2.get_account_list)
        accounts = parse_account_list(raw["accounts"])
        if not accounts:
            raw["subscriptions"] = _call(tc.account.get_app_subscriptions)
            accounts = parse_account_list(raw["subscriptions"])
    if not accounts:
        raise AccountError("Webull returned no accounts for this App Key")
    candidates = [a for a in accounts if not is_futures(a)] or accounts
    candidates.sort(key=lambda a: a["id"] != _preferred)          # last time's pick first
    checked = []
    for acct in candidates:
        if checked:
            time.sleep(pause)
        checked.append(read(acct))
        if checked[-1]["positions"] and not show_fields:
            break                                  # found the account with holdings
    got = pick_account(checked)
    _preferred = got["id"]
    out = {"account_id_suffix": got["id"][-4:], "account_label": got.get("label") or "", "accounts": len(accounts),
           "positions": got["positions"], "account_value": got["account_value"], "cash": got["cash"],
           "checked": [{"suffix": a["id"][-4:], "label": a.get("label") or "", "positions": len(a["positions"]),
                        "account_value": a["account_value"]} for a in checked]}
    if show_fields:
        out["fields"] = {k: field_names(v) for k, v in raw.items()}
    return out
