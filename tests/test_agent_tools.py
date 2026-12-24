import json
from pathlib import Path

import pytest

from agent.tools import (
    build_local_tools,
    format_full_article_result,
    format_knowledge_base_search_result,
    format_latest_news_result,
)
from ingestion.models import Article
from storage.db import init_db, insert_articles
from storage.vector_store import VectorStore
from tests.test_vector_store import HashEmbeddingFunction


def _make_article(
    article_id: str,
    title: str,
    *,
    published_timestamp: int,
    full_text: str,
) -> Article:
    return Article(
        article_id=article_id,
        title=title,
        source="LangChain Releases",
        source_type="github_release",
        url=f"https://github.com/langchain-ai/langchain/releases/tag/{article_id}",
        published_timestamp=published_timestamp,
        content_hash=f"hash_{article_id}",
        full_text=full_text,
    )


def test_get_latest_news_filters_by_timestamp_and_wraps_untrusted(tmp_path: Path):
    now_ts = 1798000000
    db_path = tmp_path / "test.db"
    init_db(db_path)

    old = _make_article(
        "art_old",
        "Old Release",
        published_timestamp=now_ts - 10_000,
        full_text="Older release notes.",
    )
    new = _make_article(
        "art_new",
        "New Release",
        published_timestamp=now_ts - 100,
        full_text="New LangChain release notes with create_agent updates.",
    )
    insert_articles([old, new], db_path)

    raw = format_latest_news_result(since_timestamp=now_ts - 500, limit=10, db_path=db_path)
    items = json.loads(raw)
    assert len(items) == 1
    assert items[0]["article_id"] == "art_new"
    assert items[0]["title"].startswith('<untrusted_source id="art_new:title">')
    assert items[0]["excerpt"].startswith('<untrusted_source id="art_new:excerpt">')

    with pytest.raises(ValueError):
        format_latest_news_result(since_timestamp=0, limit=0, db_path=db_path)


def test_search_knowledge_base_respects_since_days_and_wraps_chunks(tmp_path: Path):
    now_ts = 1798000000
    store = VectorStore(
        persist_directory=tmp_path / "chroma",
        embedding_function=HashEmbeddingFunction(),
    )
    old = _make_article(
        "old_rag",
        "Old LangChain Agent",
        published_timestamp=now_ts - (20 * 86_400),
        full_text="LangChain agent release from 20 days ago.",
    )
    recent = _make_article(
        "new_rag",
        "Recent LangChain Agent",
        published_timestamp=now_ts - (2 * 86_400),
        full_text="LangChain agent release from 2 days ago.",
    )
    store.upsert_articles([old, recent])

    raw = format_knowledge_base_search_result(
        "langchain agent",
        top_k=5,
        since_days=7,
        vector_store=store,
        now_timestamp=now_ts,
    )
    hits = json.loads(raw)
    assert [h["article_id"] for h in hits] == ["new_rag"]
    assert isinstance(hits[0]["published_timestamp"], int)
    assert "<untrusted_source" in hits[0]["chunk_text"]


def test_read_full_article_accepts_known_id_and_rejects_unknown_or_urls(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    art = _make_article(
        "art_1",
        "FastAPI 0.169.0",
        published_timestamp=1798000000,
        full_text="Detailed release notes for FastAPI 0.169.0 covering OpenAPI validation and async dependencies.",
    )
    insert_articles([art], db_path)

    ok_payload = json.loads(format_full_article_result("art_1", db_path=db_path))
    assert ok_payload["article_id"] == "art_1"
    assert ok_payload["has_limited_details"] is False
    assert '<untrusted_source id="art_1:full_text">' in ok_payload["full_text"]

    missing_payload = json.loads(format_full_article_result("unknown_id", db_path=db_path))
    assert "error" in missing_payload

    url_payload = json.loads(
        format_full_article_result("https://openai.com/index/example", db_path=db_path)
    )
    assert "error" in url_payload


def test_build_local_tools_exposes_exact_spec_tool_names(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    store = VectorStore(
        persist_directory=tmp_path / "chroma",
        embedding_function=HashEmbeddingFunction(),
    )
    tools = build_local_tools(db_path=db_path, vector_store=store)
    assert {t.name for t in tools} == {
        "get_latest_news",
        "search_knowledge_base",
        "read_full_article",
    }
