import asyncio
from pathlib import Path

import httpx
import pytest

from bot.client import DailyAskLimiter, FirstlightAPIClient, FirstlightAPIError
from storage.db import insert_articles, record_spend
from tests.test_api import _make_test_app
from tests.test_briefing import FakeStructuredLLM
from ingestion.models import Article
from workflows.models import RankedCandidate


def test_firstlight_api_client_roundtrip_and_errors(tmp_path: Path):
    now_ts = 1798070400
    art = Article(
        article_id="art_1",
        title="LangChain 1.7.0",
        source="LangChain Releases",
        source_type="github_release",
        url="https://github.com/langchain-ai/langchain/releases/tag/1.7.0",
        published_timestamp=now_ts - 600,
        content_hash="hash_1",
        full_text="Release notes for LangChain 1.7.0.",
    )
    fake_llm = FakeStructuredLLM(
        [
            RankedCandidate(
                article_id="art_1",
                title="LangChain 1.7.0",
                summary="New release.",
                stack_impact="Check release.",
                priority="Medium",
                source_url=art.url,
            )
        ]
    )
    test_client, deps = _make_test_app(tmp_path, now_ts=now_ts, llm=fake_llm)
    insert_articles([art], deps.db_path)

    async def _exercise() -> None:
        transport = httpx.ASGITransport(app=test_client.app)
        async with FirstlightAPIClient(
            base_url="http://testserver",
            transport=transport,
        ) as client:
            health = await client.get_health()
            assert health["status"] == "ok"

            brief = await client.post_brief(auto_ingest=False)
            assert len(brief["stories"]) == 1

            confirmed = await client.confirm_brief(brief["briefing_id"])
            assert confirmed["cursor_advanced"] is True

            usage = await client.get_usage()
            assert usage["monthly_budget_usd"] == 2.0

            with pytest.raises(FirstlightAPIError) as exc_404:
                await client.confirm_brief("missing_id")
            assert exc_404.value.status_code == 404

            record_spend(
                category="normal",
                model="gemini-3.1-flash-lite",
                input_tokens=1000,
                output_tokens=1000,
                estimated_cost_usd=1.999,
                db_path=deps.db_path,
                created_at=now_ts,
            )
            with pytest.raises(FirstlightAPIError) as exc_429:
                await client.post_brief(auto_ingest=False, since_hours=24)
            assert exc_429.value.status_code == 429

    asyncio.run(_exercise())


def test_daily_ask_limiter_enforces_limit_and_resets_next_pht_day():
    # 2026-12-18 23:55:00 PHT -> 1797609300
    current_ts = 1797609300
    limiter = DailyAskLimiter(daily_limit=2, now_timestamp_fn=lambda: current_ts)

    assert limiter.can_ask() is True
    assert limiter.remaining() == 2
    assert limiter.record_ask() == 1
    assert limiter.record_ask() == 2
    assert limiter.can_ask() is False
    assert limiter.remaining() == 0

    # Advance 10 minutes -> 2026-12-19 00:05:00 PHT
    current_ts += 600
    assert limiter.can_ask() is True
    assert limiter.remaining() == 2

    with pytest.raises(ValueError):
        DailyAskLimiter(daily_limit=0)
