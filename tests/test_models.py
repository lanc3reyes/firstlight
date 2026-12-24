import pytest
from pydantic import ValidationError

from ingestion.models import CORE_FEEDS, Article, IngestSummary


def test_core_feeds_match_v1_spec():
    assert len(CORE_FEEDS) == 4
    assert sum(1 for feed in CORE_FEEDS if feed.source_type == "ai_blog") == 2
    assert sum(1 for feed in CORE_FEEDS if feed.source_type == "github_release") == 2
    assert len({feed.slug for feed in CORE_FEEDS}) == 4
    assert len({feed.url for feed in CORE_FEEDS}) == 4


def test_article_defaults_and_validation():
    article = Article(
        article_id="openai_news_1234567890",
        title="Example Post",
        source="OpenAI News",
        source_type="ai_blog",
        url="https://openai.com/index/example",
        published_timestamp=1766000000,
        content_hash="abc123",
    )
    assert article.full_text == ""

    with pytest.raises(ValidationError):
        Article(
            article_id="bad_type",
            title="Bad Source Type",
            source="Unknown",
            source_type="podcast",
            url="https://example.com",
            published_timestamp=1766000000,
            content_hash="abc123",
        )

    with pytest.raises(ValidationError):
        Article(
            article_id="bad_ts",
            title="Bad Timestamp",
            source="OpenAI News",
            source_type="ai_blog",
            url="https://example.com",
            published_timestamp="not-an-integer",
            content_hash="abc123",
        )


def test_ingest_summary_defaults_are_isolated():
    first = IngestSummary()
    second = IngestSummary()

    assert first.added_count == 0
    assert first.skipped_count == 0
    assert first.filtered_count == 0
    assert first.feed_errors == []

    first.feed_errors.append("OpenAI News timed out")
    assert second.feed_errors == []
