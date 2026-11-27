"""Offline safety regressions; no configuration/state files or external I/O."""
import asyncio
import json
import socket
import sys
import time
from datetime import datetime, timezone
from email.utils import format_datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data.news_feed import LLMAnalysis, NewsArticle, NewsFeed
from src.signals.bayesian_engine import BayesianEngine, Signal, SignalType


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("Network forbidden")
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "BRAVE_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def market():
    return SimpleNamespace(id="m", question="Will Example launch?", yes_price=0.2,
                           end_date=datetime.fromtimestamp(time.time()+3600, timezone.utc).isoformat(),
                           description="Resolves YES only on an official Example launch announcement.")


def response(**updates):
    obj = {"probability": 0.7, "confidence": 0.8, "reasoning": "Dated evidence", "abstain": False}
    obj.update(updates)
    return json.dumps(obj)


@pytest.mark.parametrize("value", [None, True, "0.6", [], {}, float("nan"), float("inf"), -0.1, 1.1])
@pytest.mark.parametrize("field", ["probability", "confidence"])
def test_strict_llm_numbers(field, value):
    assert NewsFeed()._parse_llm_response(response(**{field: value}), "m", []) is None


@pytest.mark.parametrize("text", ["null", "[]", "{}", "not JSON", None,
    response(abstain=True), response(abstain="false"), response(reasoning=None),
    response(reasoning=""), response(confidence=0.49),
    '{"probability":0.4,"probability":0.8,"confidence":0.8,"reasoning":"x","abstain":false}'])
def test_abstain_and_malformed(text):
    assert NewsFeed()._parse_llm_response(text, "m", []) is None


def test_valid_probability_not_clipped_and_confidence_capped():
    analysis = NewsFeed()._parse_llm_response(response(probability=0, confidence=1), "m", [])
    assert analysis.estimated_probability == 0
    assert analysis.confidence == 0.8
    assert analysis.is_fresh()


@pytest.mark.parametrize("value", [None, True, "0.6", float("nan"), float("inf"), -1, 2])
def test_signal_validation(value):
    with pytest.raises(ValueError):
        Signal(SignalType.NEWS_SENTIMENT, value, 0.4)


def test_replace_not_compound_and_pool_from_market():
    engine = BayesianEngine()
    now = time.time()
    for _ in range(20):
        belief = engine.set_absolute_prediction("m", 0.7, 0.8, timestamp=now, expires_at=now+300)
        assert belief.p_yes == pytest.approx(0.7)
        assert belief.n_updates == 1
    for _ in range(20):
        belief = engine.set_absolute_prediction("m", 0.7, 0.8, timestamp=now, expires_at=now+300,
                                                market_price=0.2, model_weight=0.5)
        assert belief.p_yes == pytest.approx(0.45)
    assert engine.get_fresh_prediction("m") is belief
    with pytest.raises(ValueError):
        engine.update("m", Signal(SignalType.EXPERT_FORECAST, 0.7, 0.3))


def test_expiry_abstention_and_invalid_refresh_invalidate(monkeypatch):
    engine = BayesianEngine()
    now = time.time()
    engine.set_absolute_prediction("m", 0.7, 0.8, timestamp=now, expires_at=now+300)
    assert engine.is_tradeable("m")
    engine.invalidate_prediction("m")
    assert not engine.is_tradeable("m")
    engine.set_absolute_prediction("m", 0.7, 0.8, timestamp=now, expires_at=now+300)
    with pytest.raises(ValueError):
        engine.set_absolute_prediction("m", float("nan"), 0.8, timestamp=now, expires_at=now+300)
    assert engine.get_fresh_prediction("m") is None
    engine.set_absolute_prediction("m", 0.7, 0.8, timestamp=now, expires_at=now+300)
    monkeypatch.setattr(time, "time", lambda: now+301)
    assert not engine.is_tradeable("m")
    assert engine.get_fresh_prediction("m") is None


def test_absolute_extreme_not_artificially_clipped():
    engine = BayesianEngine()
    now = time.time()
    belief = engine.set_absolute_prediction("m", 0.01, 0.8, timestamp=now, expires_at=now+300)
    assert belief.p_hat == pytest.approx(0.01)


def test_analysis_slots_and_same_market_singleflight():
    async def run():
        feed = NewsFeed()
        feed._openai_key = "fake"
        active, maximum, calls = 0, 0, 0
        async def search(question):
            return [NewsArticle("Example", "wire", "https://example.test", time.time())]
        async def analyze(m, articles):
            nonlocal active, maximum, calls
            calls += 1
            active += 1
            maximum = max(maximum, active)
            await asyncio.sleep(0)
            active -= 1
            return feed._parse_llm_response(response(), m.id, [])
        feed._search_news, feed._analyze_with_llm = search, analyze
        markets = [market() for _ in range(6)]
        for i, m in enumerate(markets):
            m.id = str(i)
        results = await asyncio.gather(*(feed.get_prediction(m) for m in markets for _ in range(3)))
        assert all(a.is_fresh() for a in results)
        assert maximum <= 2 and calls == 6
    asyncio.run(run())


def test_legacy_llm_likelihood_rejected():
    engine = BayesianEngine()
    engine.init_belief("m", 0.2)
    with pytest.raises(ValueError):
        engine.update("m", Signal(SignalType.EXPERT_FORECAST, 0.7, 0.3,
                                  metadata={"source": "llm_analysis"}))
    assert asyncio.run(NewsFeed().get_llm_signals(market())) == []


def test_forecast_prompt_cache_deadline_and_missing_rules():
    async def run():
        feed, m = NewsFeed(), market()
        feed._openai_key = "fake"
        article = NewsArticle("Example launches", "Test wire", "https://example.test/1", time.time()-20)
        calls = []
        async def search(question):
            return [article]
        async def call(prompt, mid, headlines):
            calls.append(prompt)
            assert "current_utc" in prompt and m.end_date in prompt
            assert m.description in prompt and "published_utc" in prompt and article.source in prompt
            return feed._parse_llm_response(response(), mid, headlines)
        feed._search_news, feed._call_openai = search, call
        first = await feed.get_prediction(m)
        assert first.is_fresh()
        assert await feed.get_prediction(m) is first
        assert len(calls) == 1
        m.description += " Only official announcements count."
        assert await feed.get_prediction(m) is not first
        assert len(calls) == 2
        m.description = ""
        assert await feed.get_prediction(m) is None
        assert m.id not in feed._llm_cache
    asyncio.run(run())


def test_stale_evidence_no_llm_and_failure_cooldown():
    async def run():
        feed, m = NewsFeed(), market()
        feed._openai_key = "fake"
        calls = []
        async def search(question):
            calls.append(question)
            return []
        feed._search_news = search
        feed._llm_cache[m.id] = LLMAnalysis("m", 0.9, 0.8, "old", [], time.time()-4000, time.time()-1)
        assert await feed.get_prediction(m) is None
        assert await feed.get_prediction(m) is None
        assert len(calls) == 1 and m.id not in feed._llm_cache
        stale = NewsArticle("Example", "wire", "https://example.test", time.time()-90000)
        assert await feed._analyze_with_llm(m, [stale]) is None
    asyncio.run(run())


def test_rss_shared_cache_dedup_dates_and_bounded_concurrency():
    async def run():
        feed = NewsFeed()
        calls, active, maximum = [], 0, 0
        now = format_datetime(datetime.now(timezone.utc))
        xml = f'''<rss><channel>
        <item><title>Example launches</title><link>https://example.test/1</link><pubDate>{now}</pubDate></item>
        <item><title>Example launches</title><link>https://example.test/2</link><pubDate>{now}</pubDate></item>
        <item><title>Example undated</title><link>https://example.test/3</link></item>
        <item><title>Example ancient</title><link>https://example.test/4</link><pubDate>Mon, 01 Jan 2001 00:00:00 GMT</pubDate></item>
        </channel></rss>'''
        async def handler(request):
            nonlocal active, maximum
            calls.append(str(request.url))
            active += 1
            maximum = max(maximum, active)
            await asyncio.sleep(0)
            active -= 1
            return httpx.Response(200, text=xml)
        feed._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        results = await asyncio.gather(*(feed._search_news("Example launch") for _ in range(8)))
        assert len(calls) == len(feed.RSS_FEEDS)
        assert maximum <= 3
        assert all(len(r) == 1 and r[0].published_at > 0 and r[0].source for r in results)
        await feed.close()
    asyncio.run(run())


def test_429_endpoint_backoff_shared_across_markets():
    async def run():
        feed, calls = NewsFeed(), []
        def handler(request):
            calls.append(request)
            return httpx.Response(429, headers={"Retry-After": "120"})
        feed._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        assert await feed._call_openai("p", "a", []) is None
        assert await feed._call_openai("p", "b", []) is None
        assert len(calls) == 1
        url = feed._openai_base_url + "/chat/completions"
        assert feed._cooldown[url] > time.time()+110
        await feed.close()
    asyncio.run(run())


def test_structured_output_compatibility_fallback():
    async def run():
        feed, calls = NewsFeed(), []
        def handler(request):
            calls.append(json.loads(request.content))
            if len(calls) == 1:
                return httpx.Response(400, text="response_format json_schema unsupported")
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                "message": {"content": response()}}]})
        feed._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        assert (await feed._call_openai("p", "m", [])).is_fresh()
        assert "response_format" in calls[0] and "response_format" not in calls[1]
        assert not feed._structured_output
        await feed.close()
    asyncio.run(run())


def test_malformed_and_refused_provider_responses():
    async def run():
        feed = NewsFeed()
        for payload in ({}, {"choices": []}, {"choices": [{"finish_reason": "length",
            "message": {"content": response()}}]}, {"choices": [{"finish_reason": "stop",
            "message": {"content": response(), "refusal": "no"}}]}):
            feed._http = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload)))
            assert await feed._call_openai("p", "m", []) is None
            await feed.close()
    asyncio.run(run())
