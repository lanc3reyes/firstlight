from datetime import datetime, timezone
from pathlib import Path

import httpx

from ingestion.models import Article, FeedSource
from ingestion.pipeline import (
    export_frozen_snapshot,
    load_frozen_snapshot,
    run_ingestion,
    sync_sqlite_to_vector_store,
)
from storage.db import get_all_articles, get_app_state, init_db, insert_articles
from storage.vector_store import VectorStore
from tests.test_vector_store import HashEmbeddingFunction


def _rfc2822_utc(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%a, %d %b %Y %H:%M:%S +0000")


def _iso_utc(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sample_rss_xml(pub_ts: int) -> str:
    pub_date = _rfc2822_utc(pub_ts)
    return f"""<?xml version="1.0" encoding="UTF-8" ?>
<rss version="2.0">
  <channel>
    <title>OpenAI News</title>
    <item>
      <title>New Agent Evaluation Guide</title>
      <link>https://openai.com/index/agent-eval-guide</link>
      <pubDate>{pub_date}</pubDate>
      <description>&lt;p&gt;Practical steps for &lt;b&gt;grounded&lt;/b&gt; evals.&lt;/p&gt;</description>
    </item>
  </channel>
</rss>
"""


def _sample_atom_xml(updated_ts: int) -> str:
    updated = _iso_utc(updated_ts)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>FastAPI Releases</title>
  <entry>
    <id>tag:github.com,2008:Repository/1/0.169.0</id>
    <updated>{updated}</updated>
    <link rel="alternate" type="text/html" href="https://github.com/fastapi/fastapi/releases/tag/0.169.0"/>
    <title>0.169.0</title>
    <content type="html">&lt;p&gt;Adds structured validation helpers.&lt;/p&gt;</content>
  </entry>
  <entry>
    <id>tag:github.com,2008:Repository/1/0.168.3</id>
    <updated>{updated}</updated>
    <link rel="alternate" type="text/html" href="https://github.com/fastapi/fastapi/releases/tag/0.168.3"/>
    <title>0.168.3</title>
    <content type="html">&lt;p&gt;Minor docs typo fix.&lt;/p&gt;</content>
  </entry>
</feed>
"""


def test_run_ingestion_cleans_saves_and_deduplicates_on_second_run(tmp_path: Path):
    now_ts = 1766500000
    recent_ts = now_ts - 3600
    db_path = tmp_path / "test.db"

    feeds = [
        FeedSource(
            name="OpenAI News",
            slug="openai_news",
            url="https://example.com/openai.xml",
            source_type="ai_blog",
        ),
        FeedSource(
            name="FastAPI Releases",
            slug="fastapi_releases",
            url="https://example.com/fastapi.atom",
            source_type="github_release",
        ),
    ]
    payloads = {
        "https://example.com/openai.xml": _sample_rss_xml(recent_ts),
        "https://example.com/fastapi.atom": _sample_atom_xml(recent_ts),
    }

    first_summary = run_ingestion(
        feeds=feeds,
        db_path=db_path,
        fetcher=lambda url, _timeout: payloads[url],
        now_timestamp=now_ts,
    )
    assert first_summary.added_count == 2
    assert first_summary.skipped_count == 0
    assert first_summary.filtered_count == 1
    assert first_summary.feed_errors == []
    assert get_app_state("last_ingest_at", db_path) == str(now_ts)

    second_summary = run_ingestion(
        feeds=feeds,
        db_path=db_path,
        fetcher=lambda url, _timeout: payloads[url],
        now_timestamp=now_ts + 60,
    )
    assert second_summary.added_count == 0
    assert second_summary.skipped_count == 2
    assert second_summary.filtered_count == 1
    assert second_summary.feed_errors == []


def test_run_ingestion_keeps_going_when_one_feed_fails(tmp_path: Path):
    now_ts = 1766500000
    recent_ts = now_ts - 3600
    db_path = tmp_path / "test.db"

    feeds = [
        FeedSource(
            name="Broken Feed",
            slug="broken_feed",
            url="https://example.com/broken.xml",
            source_type="ai_blog",
        ),
        FeedSource(
            name="OpenAI News",
            slug="openai_news",
            url="https://example.com/openai.xml",
            source_type="ai_blog",
        ),
    ]

    def fake_fetcher(url: str, _timeout: float) -> str:
        if "broken" in url:
            raise httpx.TimeoutException("Timed out")
        return _sample_rss_xml(recent_ts)

    summary = run_ingestion(
        feeds=feeds,
        db_path=db_path,
        fetcher=fake_fetcher,
        now_timestamp=now_ts,
    )
    assert summary.added_count == 1
    assert summary.skipped_count == 0
    assert summary.filtered_count == 0
    assert len(summary.feed_errors) == 1
    assert "Broken Feed" in summary.feed_errors[0]
    assert get_app_state("last_ingest_at", db_path) == str(now_ts)


def test_run_ingestion_handles_malformed_xml_without_crashing(tmp_path: Path):
    now_ts = 1766500000
    db_path = tmp_path / "test.db"

    feeds = [
        FeedSource(
            name="Malformed Feed",
            slug="malformed_feed",
            url="https://example.com/bad.xml",
            source_type="ai_blog",
        )
    ]

    summary = run_ingestion(
        feeds=feeds,
        db_path=db_path,
        fetcher=lambda _url, _timeout: "not valid xml <<<",
        now_timestamp=now_ts,
    )
    assert summary.added_count == 0
    assert len(summary.feed_errors) == 1
    assert "Malformed Feed" in summary.feed_errors[0]
    assert get_app_state("last_ingest_at", db_path) is None


def test_export_and_load_frozen_snapshot_roundtrip(tmp_path: Path):
    now_ts = 1766500000
    recent_ts = now_ts - 3600
    db1 = tmp_path / "db1.db"
    db2 = tmp_path / "db2.db"
    snapshot_path = tmp_path / "snapshot.json"

    feeds = [
        FeedSource(
            name="OpenAI News",
            slug="openai_news",
            url="https://example.com/openai.xml",
            source_type="ai_blog",
        )
    ]
    run_ingestion(
        feeds=feeds,
        db_path=db1,
        fetcher=lambda _url, _timeout: _sample_rss_xml(recent_ts),
        now_timestamp=now_ts,
    )

    exported = export_frozen_snapshot(db_path=db1, output_path=snapshot_path, captured_at=now_ts)
    assert exported.exists()

    added, skipped = load_frozen_snapshot(snapshot_path, db2)
    assert (added, skipped) == (1, 0)
    assert get_all_articles(db2) == get_all_articles(db1)


def test_run_ingestion_and_snapshot_populate_vector_store_without_duplicates(tmp_path: Path):
    now_ts = 1766500000
    recent_ts = now_ts - 3600
    db_path = tmp_path / "test.db"
    store = VectorStore(
        persist_directory=tmp_path / "chroma",
        embedding_function=HashEmbeddingFunction(),
    )

    feeds = [
        FeedSource(
            name="OpenAI News",
            slug="openai_news",
            url="https://example.com/openai.xml",
            source_type="ai_blog",
        )
    ]

    first = run_ingestion(
        feeds=feeds,
        db_path=db_path,
        vector_store=store,
        fetcher=lambda _url, _timeout: _sample_rss_xml(recent_ts),
        now_timestamp=now_ts,
    )
    assert first.added_count == 1
    assert store.count() == 1

    second = run_ingestion(
        feeds=feeds,
        db_path=db_path,
        vector_store=store,
        fetcher=lambda _url, _timeout: _sample_rss_xml(recent_ts),
        now_timestamp=now_ts + 60,
    )
    assert second.added_count == 0
    assert second.skipped_count == 1
    assert store.count() == 1

    # Syncing from SQLite into a fresh VectorStore populates it cleanly
    fresh_store = VectorStore(
        persist_directory=tmp_path / "chroma_fresh",
        embedding_function=HashEmbeddingFunction(),
    )
    upserted = sync_sqlite_to_vector_store(db_path=db_path, vector_store=fresh_store)
    assert upserted == 1
    assert fresh_store.count() == 1

    # Loading a frozen snapshot with a VectorStore also indexes it
    snapshot_path = tmp_path / "snapshot.json"
    export_frozen_snapshot(db_path=db_path, output_path=snapshot_path, captured_at=now_ts)
    snap_db = tmp_path / "snap.db"
    snap_store = VectorStore(
        persist_directory=tmp_path / "chroma_snap",
        embedding_function=HashEmbeddingFunction(),
    )
    added, skipped = load_frozen_snapshot(snapshot_path, snap_db, vector_store=snap_store)
    assert (added, skipped) == (1, 0)
    assert snap_store.count() == 1


def test_run_ingestion_prunes_90_day_expired_articles_and_chunks(tmp_path: Path):
    now_ts = 1798000000
    db_path = tmp_path / "test.db"
    init_db(db_path)
    store = VectorStore(
        persist_directory=tmp_path / "chroma",
        embedding_function=HashEmbeddingFunction(),
    )

    expired = Article(
        article_id="expired_art",
        title="Expired Article",
        source="OpenAI News",
        source_type="ai_blog",
        url="https://openai.com/index/expired",
        published_timestamp=now_ts - (95 * 86_400),
        content_hash="hash_expired",
        full_text="Old security update.",
    )
    insert_articles([expired], db_path)
    store.upsert_articles([expired])
    assert store.count() == 1

    feeds = [
        FeedSource(
            name="OpenAI News",
            slug="openai_news",
            url="https://example.com/openai.xml",
            source_type="ai_blog",
        )
    ]
    summary = run_ingestion(
        feeds=feeds,
        db_path=db_path,
        vector_store=store,
        fetcher=lambda _url, _timeout: _sample_rss_xml(now_ts - 3600),
        now_timestamp=now_ts,
        retention_days=90,
    )
    assert summary.added_count == 1
    remaining_ids = [a.article_id for a in get_all_articles(db_path)]
    assert "expired_art" not in remaining_ids
    assert len(remaining_ids) == 1
    assert store.count() == 1
