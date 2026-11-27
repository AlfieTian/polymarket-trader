"""Offline execution safety regressions. No credentials, files or network required."""
from unittest.mock import Mock

import pytest

from src.execution.clob_executor import CLOBExecutor, Order, OrderSide, OrderStatus
from src.execution.redeemer import Redeemer

META = {"minimum_tick_size": "0.01", "minimum_order_size": "5", "neg_risk": False}
SPEC = {"tick_size": "0.01", "min_order_size": 5, "neg_risk": False}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    import socket
    def blocked(*args, **kwargs):
        raise AssertionError("network forbidden")
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)


def live():
    executor = CLOBExecutor(dry_run=False)
    executor._clob_client = Mock()
    executor._clob_client.get_market.return_value = META
    executor._clob_client.get_open_orders.return_value = []
    executor._clob_client.create_and_post_order.return_value = {"orderID": "new", "status": "LIVE"}
    executor._onchain_usdc_balance = Mock(return_value=100)
    executor._onchain_token_balance = Mock(return_value=10)
    return executor


def order():
    return Order("old", "token", OrderSide.BUY, .6, 10, status=OrderStatus.OPEN)


def test_dry_run_send_boundary_and_helpers_never_use_injected_client():
    ex = CLOBExecutor(dry_run=True, private_key="not-a-key")
    ex._clob_client = Mock()
    with pytest.raises(RuntimeError, match="dry_run"):
        ex._send_order(object(), object())
    ex._init_clob_client()
    ex._sync_clob_balance()
    assert ex._cancel_remote_ids(["old"]) == set()
    assert ex._cancel_existing_orders("token")
    placed = ex.place_order("token", OrderSide.BUY, .6, 10)
    assert placed.dry_run and placed.status == OrderStatus.OPEN
    assert ex.cancel_order(placed.order_id)
    assert ex.cancel_all_live_orders() == 0
    assert ex.fetch_market_meta("cid") == SPEC
    assert ex._clob_client.mock_calls == []


@pytest.mark.parametrize("explicit", [False, True])
def test_redeemer_default_and_explicit_dry_run_block_low_level_send(explicit):
    r = Redeemer("not-a-key", "not-an-address", **({"dry_run": True} if explicit else {}))
    r._w3 = Mock()
    r._ensure_connected = Mock(side_effect=AssertionError("must not connect"))
    assert r.redeem("invalid") == 0
    assert r._build_and_send_redeem_tx("invalid", False, "token", b"") == (False, 0)
    assert r._w3.mock_calls == []
    r._ensure_connected.assert_not_called()


@pytest.mark.parametrize("side,size,price", [(OrderSide.BUY, 4.999, .5), (OrderSide.SELL, 4.999, .5), (OrderSide.BUY, 5, .1)])
def test_minimums_reject_instead_of_upsizing(side, size, price):
    ex = live()
    placed = ex.place_order("token", side, price, size, "cid")
    assert placed.status == OrderStatus.FAILED
    assert placed.size == size
    ex._clob_client.create_and_post_order.assert_not_called()
    ex._clob_client.cancel_orders.assert_not_called()


@pytest.mark.parametrize("side,expected", [(OrderSide.BUY, .5), (OrderSide.SELL, .55)])
def test_preflight_uses_tick_multiples_and_floors_quantity(side, expected):
    ex = CLOBExecutor()
    spec = ex.prepare_order("token", side, .529, 10.999, market_meta={**SPEC, "tick_size": ".05"})
    assert spec["price"] == expected
    assert spec["size"] == 10.99


@pytest.mark.parametrize("side,price", [(OrderSide.BUY, .005), (OrderSide.SELL, .995)])
def test_price_outside_bounds_is_not_clamped(side, price):
    with pytest.raises(ValueError):
        CLOBExecutor().prepare_order("token", side, price, 10, market_meta=SPEC)


@pytest.mark.parametrize("size", [float("nan"), float("inf"), -1, 0])
def test_nonfinite_or_invalid_size_rejected(size):
    with pytest.raises(ValueError):
        CLOBExecutor().prepare_order("token", OrderSide.BUY, .5, size, market_meta=SPEC)


def test_sell_does_not_exceed_balance():
    ex = live()
    ex._onchain_token_balance.return_value = 4.9999
    placed = ex.place_order("token", OrderSide.SELL, .6, 5, "cid")
    assert placed.status == OrderStatus.FAILED
    assert placed.error_reason == "insufficient_balance"
    ex._clob_client.create_and_post_order.assert_not_called()


def test_live_specs_are_required_and_fetch_failure_is_closed():
    ex = live()
    assert ex.place_order("token", OrderSide.BUY, .5, 5).status == OrderStatus.FAILED
    ex._clob_client.get_market.side_effect = RuntimeError("offline")
    assert ex.place_order("token", OrderSide.BUY, .5, 5, "cid").status == OrderStatus.FAILED
    ex._clob_client.create_and_post_order.assert_not_called()


def test_actual_specs_and_submitted_size_are_reflected_in_order():
    ex = live()
    placed = ex.place_order("token", OrderSide.BUY, .529, 10.999, "cid")
    assert placed.status == OrderStatus.OPEN
    assert (placed.price, placed.size) == (.52, 10.99)
    args, options = ex._clob_client.create_and_post_order.call_args.args
    assert (args.price, args.size) == (placed.price, placed.size)
    assert options.tick_size == ".01" or options.tick_size == "0.01"


@pytest.mark.parametrize("response", [None, {}, {"success": True}, {"canceled": [], "not_canceled": {"old": "already matched"}}, {"canceled": ["other"]}, {"success": False, "canceled": ["old"]}])
def test_cancel_rejections_do_not_change_local_state_or_permit_replacement(response):
    ex = live()
    original = order()
    ex._orders[original.order_id] = original
    ex._clob_client.get_open_orders.return_value = [{"id": "old", "asset_id": "token", "status": "LIVE"}]
    ex._clob_client.cancel_orders.return_value = response
    ex._clob_client.cancel_order.return_value = response
    assert not ex.cancel_order("old")
    assert original.status == OrderStatus.OPEN
    assert ex.cancel_all() == 0
    assert original.status == OrderStatus.OPEN
    replacement = ex.place_order("token", OrderSide.BUY, .5, 10, "cid")
    assert replacement.status == OrderStatus.FAILED
    assert replacement.error_reason == "existing_active_order"
    ex._clob_client.create_and_post_order.assert_not_called()
    ex._clob_client.cancel_all.assert_not_called()


def test_cancel_all_counts_only_confirmed_ids():
    ex = live()
    first, second = order(), order()
    second.order_id = "second"
    ex._orders = {"old": first, "second": second}
    ex._clob_client.get_open_orders.return_value = [{"id": oid, "status": "LIVE"} for oid in ex._orders]
    ex._clob_client.cancel_orders.return_value = {"canceled": ["old"], "not_canceled": {"second": "cannot cancel"}}
    ex._clob_client.cancel_order.side_effect = RuntimeError("offline")
    assert ex.cancel_all() == 1
    assert first.status == OrderStatus.CANCELLED
    assert second.status == OrderStatus.OPEN


@pytest.mark.parametrize("status,qty,expected", [("LIVE", 3, OrderStatus.PARTIALLY_FILLED), ("MATCHED", 10, OrderStatus.FILLED), ("CANCELED", 3, OrderStatus.CANCELLED), ("UNMATCHED", 0, OrderStatus.OPEN), ("UNFILLED", 0, OrderStatus.OPEN), ("MATCHED", None, OrderStatus.PENDING)])
def test_real_status_and_size_matched_parsing(status, qty, expected):
    ex = live()
    o = order()
    data = {"status": status, "price": ".6"}
    if qty is not None:
        data["size_matched"] = str(qty)
    ex._clob_client.get_order.return_value = data
    ex.refresh_order_status(o)
    assert o.status == expected
    assert o.filled_size == (qty or 0)
    assert o.filled_avg_price == 0  # Limit price is not a confirmed VWAP.


def test_average_is_invalidated_on_new_unpriced_fill_but_not_missing_poll():
    ex = live()
    o = order()
    ex._apply_order_update(o, {"status": "LIVE", "size_matched": "2", "avg_fill_price": ".51"})
    assert o.filled_avg_price == .51
    ex._apply_order_update(o, {"status": "LIVE"})
    assert (o.filled_size, o.filled_avg_price) == (2, .51)
    ex._apply_order_update(o, {"status": "LIVE", "size_matched": "4", "price": ".6"})
    assert (o.filled_size, o.filled_avg_price) == (4, 0)
    ex._apply_order_update(o, {"size_matched": "2", "avg_fill_price": ".2"})
    assert (o.filled_size, o.filled_avg_price) == (4, 0)
    ex._apply_order_update(o, {"size_matched": "4", "avg_fill_price": ".53"})
    assert (o.filled_size, o.filled_avg_price) == (4, .53)


def test_dry_run_refresh_does_not_fill_a_cancelled_order():
    ex = CLOBExecutor()
    placed = ex.place_order("token", OrderSide.BUY, .5, 10)
    assert ex.cancel_order(placed.order_id)
    assert ex.refresh_order_status(placed).status == OrderStatus.CANCELLED
    assert placed.filled_size == 0


@pytest.mark.parametrize("balance", [None, float("nan"), float("inf"), 0])
def test_unknown_sell_balance_fails_closed(balance):
    ex = live()
    ex._onchain_token_balance.return_value = balance
    assert not ex.has_sufficient_balance(OrderSide.SELL, .5, 5, "token")


def test_tick_specs_are_refetched_in_live_mode():
    ex = live()
    first = ex.prepare_order("token", OrderSide.BUY, .529, 10, "cid")
    ex._clob_client.get_market.return_value = {**META, "minimum_tick_size": ".1"}
    second = ex.prepare_order("token", OrderSide.BUY, .529, 10, "cid")
    assert (first["price"], second["price"]) == (.52, .5)


def test_place_response_parses_immediate_match():
    ex = live()
    ex._clob_client.create_and_post_order.return_value = {"orderID": "new", "status": "MATCHED", "size_matched": "10", "avg_fill_price": ".48"}
    placed = ex.place_order("token", OrderSide.BUY, .5, 10, "cid")
    # MATCHED acknowledgement is provisional; execution price waits for CONFIRMED trades.
    assert (placed.status, placed.filled_size, placed.filled_avg_price) == (OrderStatus.FILLED, 10, 0)
