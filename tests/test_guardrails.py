import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx

from bot.client import FirstlightAPIClient
from bot.telegram_bot import FirstlightTelegramBot
from ingestion.models import Article, IngestSummary
from storage.db import get_app_state, insert_articles, set_app_state
from tests.test_api import _make_test_app
from tests.test_briefing import FakeStructuredLLM
from tests.test_telegram_bot import _make_update
from workflows.models import RankedCandidate


def test_e2e_partial_delivery_failure_preserves_cursor_until_retry_succeeds(tmp_path: Path):
    now_ts = 1798070400
    articles = [
        Article(
            article_id=f"art_{i}",
            title=f"LangChain Update {i}",
            source="LangChain Releases",
            source_type="github_release",
            url=f"https://github.com/langchain-ai/langchain/releases/tag/{i}",
            published_timestamp=now_ts - (i * 100),
            content_hash=f"hash_{i}",
            full_text=("Detailed breaking change description. " * 6),
        )
        for i in range(1, 4)
    ]
    ranked = [
        RankedCandidate(
            article_id=a.article_id,
            title=a.title,
            summary="Important breaking change summary. " * 4,
            stack_impact="Review your LangChain integration immediately. " * 3,
            priority="High",
            source_url=a.url,
        )
        for a in articles
    ]

    test_client, deps = _make_test_app(
        tmp_path,
        now_ts=now_ts,
        llm=FakeStructuredLLM(ranked),
    )
    insert_articles(articles, deps.db_path)

    async def _run() -> None:
        transport = httpx.ASGITransport(app=test_client.app)
        async with FirstlightAPIClient(
            base_url="http://testserver",
            transport=transport,
        ) as api_client:
            bot = FirstlightTelegramBot(
                api_client=api_client,
                allowed_user_id=999,
                max_chars=350,
            )

            # First attempt fails on chunk 2 -> cursor must NOT advance
            fail_update = _make_update(999, "/brief", fail_on_call=2)
            await bot.handle_brief(fail_update, SimpleNamespace(args=[]))
            assert get_app_state("last_confirmed_briefing_at", deps.db_path) is None
            assert "cursor was not advanced" in fail_update.message.sent[-1]["text"]

            # Retry succeeds -> cursor advances to now_ts
            ok_update = _make_update(999, "/brief")
            await bot.handle_brief(ok_update, SimpleNamespace(args=[]))
            assert len(ok_update.message.sent) >= 2
            assert get_app_state("last_confirmed_briefing_at", deps.db_path) == str(now_ts)

    asyncio.run(_run())


def test_e2e_manual_since_hours_does_not_overwrite_cursor_and_feed_failure_flags_warning(
    tmp_path: Path,
):
    now_ts = 1798070400
    old_cursor = now_ts - 3600
    art = Article(
        article_id="art_manual",
        title="FastAPI 0.169.0",
        source="FastAPI Releases",
        source_type="github_release",
        url="https://github.com/fastapi/fastapi/releases/tag/0.169.0",
        published_timestamp=now_ts - (30 * 3600),
        content_hash="hash_manual",
        full_text="Adds structured validation helpers.",
    )
    fake_llm = FakeStructuredLLM(
        [
            RankedCandidate(
                article_id="art_manual",
                title="FastAPI 0.169.0",
                summary="Adds validation helpers.",
                stack_impact="Optional upgrade for FastAPI.",
                priority="Medium",
                source_url=art.url,
            )
        ]
    )

    manual_dir = tmp_path / "manual"
    manual_dir.mkdir(parents=True, exist_ok=True)
    test_client, deps = _make_test_app(
        manual_dir,
        now_ts=now_ts,
        llm=fake_llm,
    )
    insert_articles([art], deps.db_path)
    set_app_state("last_confirmed_briefing_at", str(old_cursor), deps.db_path)

    async def _run_manual() -> None:
        transport = httpx.ASGITransport(app=test_client.app)
        async with FirstlightAPIClient(
            base_url="http://testserver",
            transport=transport,
        ) as api_client:
            bot = FirstlightTelegramBot(api_client=api_client, allowed_user_id=999)
            update = _make_update(999, "/brief 48")
            await bot.handle_brief(update, SimpleNamespace(args=["48"]))
            assert "FastAPI 0.169.0" in update.message.sent[0]["text"]
            assert get_app_state("last_confirmed_briefing_at", deps.db_path) == str(
                old_cursor
            )

    asyncio.run(_run_manual())

    # Feed failure must emit partial_ingest_warning instead of Quiet window
    def failing_ingest(**_kwargs: Any) -> IngestSummary:
        return IngestSummary(feed_errors=["OpenAI News: HTTP 503"])

    feed_fail_dir = tmp_path / "feed_fail"
    feed_fail_dir.mkdir(parents=True, exist_ok=True)
    fail_client, _ = _make_test_app(
        feed_fail_dir,
        now_ts=now_ts,
        ingest_fn=failing_ingest,
    )

    async def _run_feed_fail() -> None:
        transport = httpx.ASGITransport(app=fail_client.app)
        async with FirstlightAPIClient(
            base_url="http://testserver",
            transport=transport,
        ) as api_client:
            bot = FirstlightTelegramBot(api_client=api_client, allowed_user_id=999)
            update = _make_update(999, "/brief")
            await bot.handle_brief(update, SimpleNamespace(args=[]))
            text = update.message.sent[0]["text"]
            assert "OpenAI News: HTTP 503" in text
            assert "Quiet window" not in text

    asyncio.run(_run_feed_fail())
