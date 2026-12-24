import sqlite3
from pathlib import Path

from ingestion.models import Article
from storage.db import (
    get_all_articles,
    get_app_state,
    get_article_by_id,
    get_articles_since,
    init_db,
    insert_article,
    insert_articles,
    insert_articles_returning_added,
    prune_old_articles,
    set_app_state,
)


def _make_article(
    article_id: str = "openai_news_001",
    title: str = "Example Post",
    url: str = "https://openai.com/index/example",
    published_timestamp: int = 1766000000,
    content_hash: str = "hash_001",
    full_text: str = "Cleaned article body.",
) -> Article:
    return Article(
        article_id=article_id,
        title=title,
        source="OpenAI News",
        source_type="ai_blog",
        url=url,
        published_timestamp=published_timestamp,
        content_hash=content_hash,
        full_text=full_text,
    )


def test_init_db_creates_all_v1_tables(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)

    with sqlite3.connect(db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }

    assert {"articles", "app_state", "briefings", "spend_logs"}.issubset(tables)


def test_insert_article_deduplicates_by_url_and_content_hash(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)

    original = _make_article()
    assert insert_article(original, db_path) is True
    # Exact duplicate
    assert insert_article(original, db_path) is False

    # Same content_hash, different url
    same_hash = _make_article(
        article_id="openai_news_002",
        url="https://openai.com/index/example?utm_source=rss",
        content_hash="hash_001",
    )
    assert insert_article(same_hash, db_path) is False

    # Same url, different content_hash
    same_url = _make_article(
        article_id="openai_news_003",
        url="https://openai.com/index/example",
        content_hash="hash_updated",
    )
    assert insert_article(same_url, db_path) is False


def test_insert_articles_reports_added_and_skipped_counts(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)

    a1 = _make_article(
        article_id="openai_news_001",
        url="https://openai.com/index/1",
        content_hash="hash_1",
    )
    a2 = _make_article(
        article_id="openai_news_002",
        url="https://openai.com/index/2",
        content_hash="hash_2",
    )
    a3 = _make_article(
        article_id="openai_news_003",
        url="https://openai.com/index/3",
        content_hash="hash_3",
    )

    assert insert_articles([a1, a2], db_path) == (2, 0)
    assert insert_articles([a2, a3], db_path) == (1, 1)


def test_insert_articles_returning_added_returns_only_new_articles(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)

    a1 = _make_article(
        article_id="openai_news_001",
        url="https://openai.com/index/1",
        content_hash="hash_1",
    )
    a2 = _make_article(
        article_id="openai_news_002",
        url="https://openai.com/index/2",
        content_hash="hash_2",
    )

    added_first, skipped_first = insert_articles_returning_added([a1], db_path)
    assert [a.article_id for a in added_first] == ["openai_news_001"]
    assert skipped_first == 0

    added_second, skipped_second = insert_articles_returning_added([a1, a2], db_path)
    assert [a.article_id for a in added_second] == ["openai_news_002"]
    assert skipped_second == 1


def test_article_queries_filter_order_and_handle_missing(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)

    older = _make_article(
        article_id="openai_news_old",
        url="https://openai.com/index/old",
        published_timestamp=1766000000,
        content_hash="hash_old",
    )
    middle = _make_article(
        article_id="openai_news_mid",
        url="https://openai.com/index/mid",
        published_timestamp=1766100000,
        content_hash="hash_mid",
    )
    newest = _make_article(
        article_id="openai_news_new",
        url="https://openai.com/index/new",
        published_timestamp=1766200000,
        content_hash="hash_new",
    )
    insert_articles([older, middle, newest], db_path)

    assert get_article_by_id("openai_news_mid", db_path) == middle
    assert get_article_by_id("missing_id", db_path) is None

    recent = get_articles_since(1766100000, limit=1, db_path=db_path)
    assert [a.article_id for a in recent] == ["openai_news_new"]

    all_articles = get_all_articles(db_path)
    assert [a.article_id for a in all_articles] == [
        "openai_news_new",
        "openai_news_mid",
        "openai_news_old",
    ]


def test_app_state_set_get_and_overwrite(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)

    assert get_app_state("last_ingest_at", db_path) is None

    set_app_state("last_ingest_at", "1766000000", db_path, updated_at=1766000000)
    assert get_app_state("last_ingest_at", db_path) == "1766000000"

    set_app_state("last_ingest_at", "1766050000", db_path, updated_at=1766050000)
    assert get_app_state("last_ingest_at", db_path) == "1766050000"


def test_prune_old_articles_removes_only_expired_rows(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)

    now_ts = 1766500000
    expired = _make_article(
        article_id="expired_1",
        url="https://openai.com/index/expired",
        published_timestamp=now_ts - (91 * 86_400),
        content_hash="hash_expired",
    )
    kept = _make_article(
        article_id="kept_1",
        url="https://openai.com/index/kept",
        published_timestamp=now_ts - (10 * 86_400),
        content_hash="hash_kept",
    )
    insert_articles([expired, kept], db_path)

    deleted = prune_old_articles(retention_days=90, db_path=db_path, now_timestamp=now_ts)
    assert deleted == 1
    assert [a.article_id for a in get_all_articles(db_path)] == ["kept_1"]
