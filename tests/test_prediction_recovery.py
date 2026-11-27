"""Offline prediction diagnostics and recovery; no trader imports or live requests."""
import asyncio
import json
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import httpx
import pytest

from src.data.news_feed import NewsArticle, NewsFeed


def market():
    return SimpleNamespace(id="recovery", question="Example launch?", yes_price=0.4,
                           description="Official launch resolves YES",
                           end_date=datetime.fromtimestamp(time.time()+86400, timezone.utc).isoformat())


def completion():
    return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
        "probability": 0.7, "confidence": 0.8, "reasoning": "dated evidence", "abstain": False})}}]}


def test_endpoint_cooldown_recovers_without_market_backoff(monkeypatch):
    async def run():
        clock = [time.time()]
        monkeypatch.setattr(time, "time", lambda: clock[0])
        feed, m = NewsFeed(), market()
        feed._openai_key = "secret"
        calls = []
        async def search(question):
            return [NewsArticle("Example", "wire", "https://example.test/1", clock[0])]
        def handler(request):
            calls.append(request)
            return (httpx.Response(429, headers={"Retry-After": "120"}) if len(calls) == 1
                    else httpx.Response(200, json=completion()))
        feed._search_news = search
        feed._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        for _ in range(10):
            assert await feed.get_prediction(m) is None
            assert feed.prediction_status[m.id] == "http_429"
        assert len(calls) == 1
        assert "market:"+m.id not in feed._failures
        clock[0] += 121
        assert (await feed.get_prediction(m)).is_fresh()
        assert feed.prediction_status[m.id] == "ok"
        assert not feed._cooldown and not feed._failures
        await feed.close()
    asyncio.run(run())


def test_news_abstention_is_bounded_and_recovers(monkeypatch):
    async def run():
        clock = [time.time()]
        monkeypatch.setattr(time, "time", lambda: clock[0])
        feed, m = NewsFeed(), market()
        feed._openai_key = "fake"
        found = []
        async def search(question):
            return found
        feed._search_news = search
        feed._http = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=completion())))
        for _ in range(12):
            assert await feed.get_prediction(m) is None
            assert feed.prediction_status[m.id] == "no_fresh_relevant_news"
            assert not feed._failures
            clock[0] += 301
        found.append(NewsArticle("Example", "wire", "https://example.test/1", clock[0]))
        assert await feed.get_prediction(m) is not None
        await feed.close()
    asyncio.run(run())


def test_all_news_sources_failed_distinguished():
    async def run():
        feed, m = NewsFeed(), market()
        feed._openai_key = "fake"
        feed._http = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda request: httpx.Response(503)))
        assert await feed.get_prediction(m) is None
        assert feed.prediction_status[m.id] == "news_sources_unavailable"
        await feed.close()
    asyncio.run(run())


@pytest.mark.parametrize("payload,reason", [
    ("not JSON", "invalid_forecast_json"),
    ('{"abstain":true}', "model_abstained"),
    ('{"abstain":false,"confidence":0.2}', "low_confidence"),
    ('{"abstain":false}', "invalid_forecast_fields"),
    ('{"abstain":false,"abstain":true}', "invalid_forecast_json"),
])
def test_parse_diagnostics(payload, reason):
    feed = NewsFeed()
    assert feed._parse_llm_response(payload, "m", []) is None
    assert feed.prediction_status["m"] == reason


def test_transport_diagnostic_no_secret_leak_and_recovery(monkeypatch, caplog):
    async def run():
        clock = [time.time()]
        monkeypatch.setattr(time, "time", lambda: clock[0])
        feed = NewsFeed()
        feed._openai_base_url = "https://user:password@example.test/private-secret"
        calls = []
        def handler(request):
            calls.append(request)
            if len(calls) == 1:
                raise httpx.ConnectError("Bearer highly-secret-token", request=request)
            return httpx.Response(200, json=completion())
        feed._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        assert await feed._call_openai("p", "m", []) is None
        assert feed.prediction_status["m"] == "transport_ConnectError"
        assert "password" not in caplog.text and "secret" not in caplog.text
        clock[0] += 31
        assert await feed._call_openai("p", "m", []) is not None
        await feed.close()
    asyncio.run(run())


@pytest.mark.parametrize("payload,reason", [
    ({"choices": [None]}, "invalid_provider_response"),
    ({"choices": [{"finish_reason": "length"}]}, "completion_truncated"),
    ({"choices": [{"finish_reason": "stop", "message": {"refusal": "no"}}]}, "model_refused"),
])
def test_provider_envelope_fail_closed(payload, reason):
    async def run():
        feed = NewsFeed()
        feed._http = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=payload)))
        assert await feed._call_openai("p", "m", []) is None
        assert feed.prediction_status["m"] == reason
        await feed.close()
    asyncio.run(run())
