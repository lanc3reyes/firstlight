from pathlib import Path
import sqlite3

import pytest

from ingestion.models import Article
from storage.db import (
    confirm_briefing,
    get_all_articles,
    get_app_state,
    get_article_by_id,
    get_articles_in_window,
    get_articles_since,
    get_briefing_by_id,
    get_latest_briefing,
    get_monthly_spend_summary,
    init_db,
    insert_article,
    insert_articles,
    insert_articles_returning_added,
    prune_old_articles,
    record_spend,
    save_briefing,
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


def test_get_articles_in_window_uses_inclusive_bounds(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)

    a1 = _make_article(
        article_id="art_1",
        url="https://openai.com/index/1",
        published_timestamp=1000,
        content_hash="h1",
    )
    a2 = _make_article(
        article_id="art_2",
        url="https://openai.com/index/2",
        published_timestamp=2000,
        content_hash="h2",
    )
    a3 = _make_article(
        article_id="art_3",
        url="https://openai.com/index/3",
        published_timestamp=3000,
        content_hash="h3",
    )
    insert_articles([a1, a2, a3], db_path)

    in_win = get_articles_in_window(1000, 2000, db_path=db_path)
    assert [a.article_id for a in in_win] == ["art_2", "art_1"]


def test_briefing_persistence_and_confirmation_cursor_rules(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)

    save_briefing(
        briefing_id="brief_1",
        window_start=1000,
        window_end=2000,
        is_manual_override=False,
        payload_json='{"briefing_id": "brief_1"}',
        db_path=db_path,
        created_at=2000,
    )
    assert get_app_state("last_confirmed_briefing_at", db_path) is None

    loaded = get_briefing_by_id("brief_1", db_path)
    assert loaded is not None
    assert loaded["confirmed_at"] is None

    confirm_res = confirm_briefing("brief_1", db_path, confirmed_at=2010)
    assert confirm_res["cursor_advanced"] is True
    assert confirm_res["last_confirmed_briefing_at"] == 2000
    assert get_app_state("last_confirmed_briefing_at", db_path) == "2000"

    # Manual override must NOT advance last_confirmed_briefing_at
    save_briefing(
        briefing_id="brief_manual",
        window_start=500,
        window_end=2500,
        is_manual_override=True,
        payload_json='{"briefing_id": "brief_manual"}',
        db_path=db_path,
        created_at=2500,
    )
    manual_res = confirm_briefing("brief_manual", db_path, confirmed_at=2510)
    assert manual_res["cursor_advanced"] is False
    assert manual_res["last_confirmed_briefing_at"] == 2000
    assert get_app_state("last_confirmed_briefing_at", db_path) == "2000"

    latest = get_latest_briefing(db_path)
    assert latest is not None
    assert latest["briefing_id"] == "brief_manual"

    with pytest.raises(KeyError):
        confirm_briefing("missing_briefing", db_path)


def test_record_spend_and_monthly_summary_separate_categories(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)

    # 2026-12-24 00:00:00 UTC -> 1798070400; previous month 2026-11-15 -> 1794700800
    nov_ts = 1794700800
    dec_ts = 1798070400

    record_spend(
        category="normal",
        model="gemini-3.1-flash-lite",
        input_tokens=999,
        output_tokens=999,
        estimated_cost_usd=0.50,
        db_path=db_path,
        created_at=nov_ts,
    )
    record_spend(
        category="normal",
        model="gemini-3.1-flash-lite",
        input_tokens=1000,
        output_tokens=500,
        estimated_cost_usd=0.01,
        db_path=db_path,
        created_at=dec_ts,
    )
    record_spend(
        category="eval",
        model="gemini-3.1-flash-lite",
        input_tokens=2000,
        output_tokens=1000,
        estimated_cost_usd=0.02,
        db_path=db_path,
        created_at=dec_ts + 60,
    )

    summary = get_monthly_spend_summary(db_path, now_timestamp=dec_ts + 120)
    assert summary["month"] == "2026-12"
    assert summary["normal"]["estimated_cost_usd"] == 0.01
    assert summary["eval"]["estimated_cost_usd"] == 0.02
    assert summary["combined_cost_usd"] == 0.03
    assert summary["remaining_budget_usd"] == 1.97

    with pytest.raises(ValueError):
        record_spend(
            category="invalid",
            model="gemini-3.1-flash-lite",
            input_tokens=1,
            output_tokens=1,
            estimated_cost_usd=0.0,
            db_path=db_path,
        )
