"""Offline submission/cumulative-fill certainty regressions."""
from unittest.mock import Mock

import pytest

from src.execution.clob_executor import CLOBExecutor, Order, OrderSide, OrderStatus


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("network forbidden")
    monkeypatch.setattr("socket.socket.connect", blocked)
    monkeypatch.setattr("socket.create_connection", blocked)


@pytest.fixture
def executor():
    ex = CLOBExecutor(dry_run=False)
    ex._clob_client = Mock()
    ex._clob_client.get_market.return_value = {
        "minimum_tick_size": "0.01", "minimum_order_size": "5", "neg_risk": False,
    }
    ex._clob_client.get_open_orders.return_value = []
    ex._clob_client.create_and_post_order.return_value = {"orderID": "remote", "status": "LIVE"}
    ex.has_sufficient_balance = Mock(return_value=True)
    return ex


def place(ex, size=10):
    return ex.place_order("token", OrderSide.BUY, .5, size, "cid")


@pytest.mark.parametrize("failure", ["size", "balance", "inventory", "client"])
def test_local_failure_has_no_remote_identity(executor, failure):
    if failure == "balance":
        executor.has_sufficient_balance.return_value = False
    if failure == "inventory":
        executor._clob_client.get_open_orders.side_effect = RuntimeError("offline")
    if failure == "client":
        executor._clob_client = None
    result = place(executor, 1 if failure == "size" else 10)
    assert result.order_id == ""
    assert result.submission_state == "not_submitted"
    assert result.status == OrderStatus.FAILED
    assert not result.fill_quantity_known


@pytest.mark.parametrize("response", [None, {}, {"success": True}, {"orderID": 123}])
def test_ambiguous_ack_is_unknown(executor, response):
    executor._clob_client.create_and_post_order.return_value = response
    result = place(executor)
    assert result.submission_state == "unknown"
    assert result.order_id == ""
    assert result.status == OrderStatus.PENDING


def test_timeout_after_send_is_unknown(executor):
    executor._send_order = Mock(side_effect=TimeoutError("post timed out"))
    result = place(executor)
    assert result.submission_state == "unknown"
    assert result.order_id == ""
    assert result.status == OrderStatus.PENDING


@pytest.mark.parametrize("response", [{"success": False}, {"errorMsg": "rejected"}, {"status": "REJECTED"}])
def test_explicit_rejection_is_distinct_from_unknown(executor, response):
    executor._clob_client.create_and_post_order.return_value = response
    result = place(executor)
    assert result.submission_state == "rejected"
    assert result.status == OrderStatus.FAILED
    assert result.order_id == ""


def test_submission_is_unknown_before_posting(executor, monkeypatch):
    captured = []
    def capture_order(*args, **kwargs):
        result = Order(*args, **kwargs)
        captured.append(result)
        return result
    monkeypatch.setattr("src.execution.clob_executor.Order", capture_order)
    def send(*args):
        assert captured[0].submission_state == "unknown"
        assert captured[0].order_id == ""
        return {"orderID": "remote", "status": "LIVE"}
    executor._send_order = send
    assert place(executor).submission_state == "accepted"


def test_only_ack_supplies_remote_identity(executor):
    result = place(executor)
    assert result.submission_state == "accepted"
    assert result.order_id == "remote"
    assert not result.fill_quantity_known


@pytest.mark.parametrize("status", ["LIVE", "PENDING", "PARTIALLY_FILLED", ""])
def test_existing_order_is_not_cancel_replaced(executor, status):
    executor._clob_client.get_open_orders.return_value = [
        {"id": "old", "asset_id": "token", "status": status},
    ]
    executor._clob_client.cancel_orders.return_value = {"canceled": ["old"]}
    result = place(executor)
    assert result.submission_state == "not_submitted"
    assert result.order_id == ""
    executor._clob_client.cancel_orders.assert_not_called()
    executor._clob_client.cancel_order.assert_not_called()
    executor._clob_client.create_and_post_order.assert_not_called()


@pytest.mark.parametrize("quantity", [None, "bad", "nan", "inf", -1, 11, True, [], {}])
def test_invalid_cancel_quantity_is_not_terminal(executor, quantity):
    result = Order("remote", "token", OrderSide.BUY, .5, 10, status=OrderStatus.OPEN)
    executor._apply_order_update(result, {"status": "LIVE", "size_matched": "2"})
    assert result.fill_quantity_known
    data = {"status": "CANCELED"}
    if quantity is not None:
        data["size_matched"] = quantity
    executor._apply_order_update(result, data)
    assert not result.fill_quantity_known
    assert result.status != OrderStatus.CANCELLED
    assert result.filled_size == 2


@pytest.mark.parametrize("quantity", [0, 2, 10])
def test_explicit_cancel_quantity_is_known(executor, quantity):
    result = Order("remote", "token", OrderSide.BUY, .5, 10)
    executor._apply_order_update(result, {"status": "CANCELED", "size_matched": str(quantity)})
    assert result.fill_quantity_known
    assert result.status == OrderStatus.CANCELLED
    assert result.filled_size == quantity


def test_regressing_quantity_cannot_confirm_cancel(executor):
    result = Order("remote", "token", OrderSide.BUY, .5, 10)
    executor._apply_order_update(result, {"status": "LIVE", "size_matched": 3})
    executor._apply_order_update(result, {"status": "CANCELED", "size_matched": 2})
    assert not result.fill_quantity_known
    assert result.status != OrderStatus.CANCELLED
    assert result.filled_size == 3


def test_cancel_unknown_remote_id_without_cache(executor):
    executor._clob_client.cancel_orders.return_value = {"canceled": ["recovered"]}
    assert executor.cancel_order("recovered")
    executor._clob_client.cancel_orders.assert_called_once_with(["recovered"])


def test_cancel_ack_invalidates_previous_quantity(executor):
    result = place(executor)
    executor._apply_order_update(result, {"status": "LIVE", "size_matched": 0})
    executor._clob_client.cancel_orders.return_value = {"canceled": ["remote"]}
    assert executor.cancel_order("remote")
    assert not result.fill_quantity_known  # ACK does not describe fills racing cancellation.


def test_dry_run_is_known_and_never_touches_network():
    ex = CLOBExecutor(dry_run=True)
    ex._clob_client = Mock()
    result = ex.place_order("token", OrderSide.BUY, .5, 10)
    assert result.fill_quantity_known
    assert result.submission_state == "not_submitted"
    assert ex.cancel_order(result.order_id)
    assert not ex.cancel_order("recovered")
    assert ex._clob_client.mock_calls == []
