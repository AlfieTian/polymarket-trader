"""Offline Data API inventory contract regressions; never initialize trading."""
import asyncio
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from src.data.polymarket_client import PolymarketClient


WALLET = "0xabc"


def row(token="1", size=2, **extra):
    result = dict(token_id=token, condition_id="condition", proxy_wallet=WALLET,
                  current_size=size, avg_price=0.25, current_price=0.5,
                  entry_cost_usdc=0.5, current_value=1, unrealized_pnl=0.5)
    result.update(extra)
    return result


def page(rows=None, cursor=None):
    return {"data": rows or [], "pagination": {
        "limit": 500, "offset": 0, "has_more": cursor is not None,
        "next_cursor": cursor}}


def client():
    # Bypass credentials/env and SDK entirely.
    c = PolymarketClient.__new__(PolymarketClient)
    c.mock = False
    c._rate_limit = AsyncMock()
    return c


def test_inventory_pagination_aliases_and_lifecycle():
    c = client()
    c._get_json = AsyncMock(side_effect=[
        page([row()], "a"), page([], "b"), page([row("2", 0.001)]),
        page([row(), row("3", redeemable=True)]),
        page([row("4", current_value=0, current_price=0, redeemable=True), row("5", 0)]),
    ])
    result = asyncio.run(c.get_wallet_positions("0xAbC"))
    assert [p["asset"] for p in result] == ["1", "2", "3", "4"]
    assert result[0]["size"] == 2
    assert result[0]["conditionId"] == "condition"
    assert result[0]["avgPrice"] == 0.25
    assert result[0]["curPrice"] == 0.5
    assert result[0]["initialValue"] == 0.5
    assert result[0]["currentValue"] == 1
    assert result[0]["cashPnl"] == 0.5
    assert result[0]["token_id"] == "1"
    params = [call.kwargs["params"] for call in c._get_json.call_args_list]
    assert [p["status"] for p in params] == ["OPEN"] * 3 + ["REDEEMABLE", "REDEEMABLE_LOST"]
    assert [p.get("cursor") for p in params] == [None, "a", "b", None, None]
    for call, p in zip(c._get_json.call_args_list, params):
        assert call.args[0].endswith("/v2/positions")
        assert p["user"] == WALLET
        assert p["filter_amount"] == 0
        assert p["filter_type"] == "TOKENS"
        assert p["include_archived"] == "true"
        assert "offset" not in p


@pytest.mark.parametrize("payload", [
    [], {}, {"data": None, "pagination": page()["pagination"]},
    {"data": [], "pagination": {}},
    {"data": [], "pagination": {"has_more": False}},
    page([None]), page([{}]), page([row(size=None)]),
    page([row(size=float("nan"))]), page([row(size=float("inf"))]),
    page([row(size=-1)]), page([row(size=True)]), page([row(token="")]),
    page([row(proxy_wallet="0xother")]), page([row(condition_id=None)]),
    page([row(size="2")]),
    {"data": [], "pagination": {"has_more": False, "next_cursor": "x"}},
    {"data": [], "pagination": {"has_more": True, "next_cursor": None}},
    {"data": [], "pagination": {"has_more": 1, "next_cursor": "x"}},
    page(cursor=""), page(cursor=123),
])
def test_malformed_inventory_raises(payload):
    c = client()
    c._get_json = AsyncMock(return_value=payload)
    with pytest.raises(ValueError):
        asyncio.run(c.get_wallet_positions(WALLET))


@pytest.mark.parametrize("cursors", [["a", "a"], ["a", "b", "a"]])
def test_cursor_cycles_raise(cursors):
    c = client()
    c._get_json = AsyncMock(side_effect=[page(cursor=x) for x in cursors])
    with pytest.raises(ValueError, match="cursor"):
        asyncio.run(c.get_wallet_positions(WALLET))
    assert c._get_json.await_count == len(cursors)


def test_page_budget_raises_not_partial():
    c = client()
    c.DATA_API_MAX_PAGES = 2
    c._get_json = AsyncMock(side_effect=[page([row()], "a"), page(cursor="b")])
    with pytest.raises(ValueError, match="page"):
        asyncio.run(c.get_wallet_positions(WALLET))


def test_later_failure_never_returns_partial_inventory():
    c = client()
    c._get_json = AsyncMock(side_effect=[page([row()]), RuntimeError("unavailable")])
    with pytest.raises(RuntimeError, match="unavailable"):
        asyncio.run(c.get_wallet_positions(WALLET))


def test_empty_and_mock():
    c = client()
    c._get_json = AsyncMock(return_value=page())
    assert asyncio.run(c.get_wallet_positions(WALLET)) == []
    assert c._get_json.await_count == 3
    c.mock = True
    c._get_json.reset_mock()
    assert asyncio.run(c.get_wallet_positions(WALLET)) == []
    c._get_json.assert_not_called()


@pytest.mark.parametrize("status,attempts", [(400, 1), (401, 1), (403, 1),
    (404, 1), (410, 1), (422, 1), (408, 3), (429, 3), (500, 3), (503, 3)])
def test_http_retries(status, attempts):
    async def run():
        c = client()
        calls = []
        def handler(request):
            calls.append(request)
            return httpx.Response(status, json={"error": "failure"})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            c._get_http = AsyncMock(return_value=http)
            with patch("src.data.polymarket_client.asyncio.sleep", new_callable=AsyncMock):
                with pytest.raises(httpx.HTTPStatusError):
                    await c._get_json("https://example.test/v2/positions")
        assert len(calls) == attempts
    asyncio.run(run())


def test_transport_retry_then_success():
    async def run():
        c = client()
        http = AsyncMock()
        request = httpx.Request("GET", "https://example.test")
        http.get.side_effect = [httpx.ConnectError("offline"),
            httpx.Response(200, json=page(), request=request)]
        c._get_http = AsyncMock(return_value=http)
        with patch("src.data.polymarket_client.asyncio.sleep", new_callable=AsyncMock):
            assert await c._get_json(str(request.url)) == page()
        assert http.get.await_count == 2
    asyncio.run(run())
