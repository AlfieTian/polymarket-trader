"""Offline CLOB fixtures: no network, credentials, or trading calls."""
from copy import deepcopy
import sys
from types import ModuleType, SimpleNamespace

import pytest

from src.execution.fill_ledger import aggregate_order_fills, hydrate_order_fill


@pytest.fixture
def taker():
    return {"id": "t1", "taker_order_id": "ours", "asset_id": "token",
            "side": "BUY", "size": "2", "price": "0.4",
            "status": "CONFIRMED", "fee_rate_bps": "0", "maker_orders": []}


@pytest.fixture
def maker(taker):
    trade = deepcopy(taker)
    trade.update(taker_order_id="other", side="SELL", size="100", price="0.9")
    trade["maker_orders"] = [{"order_id": "ours", "asset_id": "token",
                              "matched_amount": "2", "price": "0.3", "side": "BUY"}]
    return trade


def agg(trades, size="2"):
    return aggregate_order_fills("ours", "BUY", "token", size, trades)


def test_taker_confirmed_unknown_fee(taker):
    fill = agg([taker])
    assert fill["filled_size"] == 2
    assert fill["vwap"] == .4
    assert fill["confirmed"] is True
    assert fill["fee_usdc"] is None and fill["fee_known"] is False
    assert fill["provenance"]["trades"][0]["role"] == "taker"


def test_maker_uses_own_price_and_amount(maker):
    fill = agg([maker])
    assert fill["vwap"] == .3
    assert fill["notional"] == .6
    assert fill["provenance"]["trades"][0]["role"] == "maker"


def test_complementary_token_maker(maker):
    maker.update(asset_id="complement", side="BUY")
    assert agg([maker])["vwap"] == .3
    del maker["maker_orders"][0]["side"]
    assert agg([maker]) is None


def test_legacy_same_token_maker_side(maker):
    del maker["maker_orders"][0]["side"]
    assert agg([maker])["confirmed"]


def test_vwap_duplicate_and_status_progression(taker):
    second = dict(taker, id="t2", size="3", price="0.6")
    pending = dict(taker, status="MATCHED")
    fill = agg([pending, second, taker, taker], "5")
    assert fill["vwap"] == .52
    assert fill["confirmed"]
    assert len(fill["provenance"]["trades"]) == 2
    assert agg([taker, dict(taker, price="0.8")]) is None


@pytest.mark.parametrize("status", ["FAILED", "RETRYING", "UNKNOWN", "", None])
def test_bad_status_never_confirms(taker, status):
    assert agg([dict(taker, status=status)]) is None
    assert agg([taker, dict(taker, status=status)]) is None


@pytest.mark.parametrize("status", ["MATCHED", "MINED"])
def test_provisional_not_settled(taker, status):
    fill = agg([dict(taker, status=status)])
    assert fill["confirmed"] is False
    assert fill["confirmed_size"] == 0
    assert fill["confirmation_status"] == "UNCONFIRMED"


def test_mixed_confirmation(taker):
    fill = agg([taker, dict(taker, id="t2", status="MATCHED")], "4")
    assert fill["confirmed_size"] == 2 and not fill["confirmed"]


@pytest.mark.parametrize("field,value", [("asset_id", "wrong"), ("side", "SELL"),
    ("id", ""), ("size", None), ("size", "NaN"), ("size", "0"),
    ("price", None), ("price", "Infinity"), ("price", "1.1")])
def test_invalid_taker(taker, field, value):
    assert agg([dict(taker, **{field: value})]) is None


def test_maker_missing_price_no_top_level_fallback(maker):
    del maker["maker_orders"][0]["price"]
    assert agg([maker]) is None


def test_wrong_maker_token(maker):
    maker["maker_orders"][0]["asset_id"] = "wrong"
    assert agg([maker]) is None


@pytest.mark.parametrize("expected", ["1", "3", "2.000001", None, "NaN", "0"])
def test_missing_or_quantity_mismatch(taker, expected):
    assert agg([taker], expected) is None


def test_unrelated_order_and_missing(taker):
    assert agg([]) is None
    other = dict(taker, id="irrelevant", taker_order_id="unrelated")
    assert agg([other]) is None
    assert agg([other, taker])["filled_size"] == 2


@pytest.fixture
def sdk(monkeypatch):
    # Mimics the TradeParams shape inspected in installed py_clob_client_v2.
    # Avoid importing a client or depending on SDK installation to run fixtures.
    package = ModuleType("py_clob_client_v2")
    module = ModuleType("py_clob_client_v2.clob_types")
    module.TradeParams = SimpleNamespace
    monkeypatch.setitem(sys.modules, "py_clob_client_v2", package)
    monkeypatch.setitem(sys.modules, "py_clob_client_v2.clob_types", module)


@pytest.fixture
def order():
    return {"id": "ours", "asset_id": "token", "side": "BUY",
            "size_matched": "2", "associate_trades": ["t1", "t1"]}


class ReadOnlyClient:
    def __init__(self, order, records):
        self.order, self.records, self.calls = order, records, []

    def get_order(self, order_id):
        self.calls.append(("order", order_id))
        return self.order

    def get_trades(self, *, params):
        assert vars(params) == {"id": "t1"}  # no maker/taker asset filter
        self.calls.append(("trade", params.id))
        return self.records


def test_hydrate_read_only_ids_dedup(sdk, order, taker):
    client = ReadOnlyClient(order, [taker])
    fill = hydrate_order_fill(client, "ours", None, "BUY", "token", "2")
    assert fill["confirmed"]
    assert client.calls == [("order", "ours"), ("trade", "t1")]
    assert fill["provenance"]["associate_trades"] == ["t1"]


@pytest.mark.parametrize("records", [[], [{"id": "different"}], {"data": []}])
def test_hydrate_missing_records(sdk, order, records):
    assert hydrate_order_fill(ReadOnlyClient(order, records), "ours", order,
                              "BUY", "token", "2") is None


@pytest.mark.parametrize("field,value", [("id", "other"), ("asset_id", "wrong"),
    ("side", "SELL"), ("size_matched", "3"), ("associate_trades", []),
    ("associate_trades", [None]), ("associate_trades", "t1")])
def test_hydrate_bad_order(sdk, order, taker, field, value):
    order[field] = value
    client = ReadOnlyClient(order, [taker])
    assert hydrate_order_fill(client, "ours", order, "BUY", "token", "2") is None
    assert client.calls == []


def test_hydrate_failure_and_unrelated_association(sdk, order, taker):
    client = ReadOnlyClient(order, [dict(taker, taker_order_id="other")])
    assert hydrate_order_fill(client, "ours", order, "BUY", "token", "2") is None

    def fail(**kwargs):
        raise RuntimeError("offline failure")

    client.get_trades = fail
    assert hydrate_order_fill(client, "ours", order, "BUY", "token", "2") is None
