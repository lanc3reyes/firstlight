import time

from ingestion.cleaner import (
    clean_and_filter_entries,
    compute_content_hash,
    extract_published_timestamp,
    is_noisy_github_release,
    resolve_entry_url,
    strip_html,
)
from ingestion.models import FeedSource


def test_strip_html_removes_tags_scripts_and_extra_whitespace():
    assert strip_html(None) == ""
    assert strip_html("") == ""

    raw = '<p>Hello <code>world</code>! <a href="https://example.com">Read\n more</a></p><script>alert(1)</script>'
    assert strip_html(raw) == "Hello world ! Read more"


def test_resolve_entry_url_prefers_link_then_guid_then_id():
    assert resolve_entry_url({"link": "https://a.com", "guid": "https://b.com"}) == "https://a.com"
    assert resolve_entry_url({"link": "", "guid": "https://b.com"}) == "https://b.com"
    assert resolve_entry_url({"id": "tag:github.com,2008:Repository/1/0.1.0"}) == "tag:github.com,2008:Repository/1/0.1.0"
    assert resolve_entry_url({}) is None


def test_extract_published_timestamp_uses_published_or_updated_in_utc():
    ts_tuple = time.gmtime(1766000000)
    assert extract_published_timestamp({"published_parsed": ts_tuple}) == 1766000000
    assert extract_published_timestamp({"published_parsed": None, "updated_parsed": ts_tuple}) == 1766000000
    assert extract_published_timestamp({}) is None


def test_compute_content_hash_avoids_empty_body_collisions():
    hash_a = compute_content_hash("Gemini Live 1", "")
    hash_b = compute_content_hash("Gemini Titanium", "")
    assert hash_a != hash_b

    hash_norm = compute_content_hash("  gemini   live 1 ", "\n ")
    assert hash_a == hash_norm


def test_is_noisy_github_release_filters_patches_and_prereleases_unless_high_signal():
    # Routine patches and pre-releases should be filtered
    assert is_noisy_github_release("0.168.3", "Minor docs tweak") is True
    assert is_noisy_github_release("langchain-core==1.9.5", "Bug fixes") is True
    assert is_noisy_github_release("v2.0.0-rc.1", "Release candidate") is True
    assert is_noisy_github_release("1.2.0a1", "Alpha build") is True
    assert is_noisy_github_release("0.115.0-beta.2", "Beta build") is True
    assert is_noisy_github_release("Release 2.0 beta", "Testing release") is True

    # Minor/major releases should be kept
    assert is_noisy_github_release("langchain==1.7.0", "New feature") is False
    assert is_noisy_github_release("0.168.0", "Minor release") is False
    assert is_noisy_github_release("2.0.0", "Major release") is False

    # High-signal keywords override patch/pre-release filtering
    assert is_noisy_github_release("0.168.3", "Includes a breaking change in routing") is False
    assert is_noisy_github_release("langchain-core==1.9.5", "Deprecation notice for old API") is False
    assert is_noisy_github_release("v2.0.0-rc.1", "Important security fix for CVE-2026-1234") is False
    assert is_noisy_github_release("0.168.4", "Major feature added for streaming") is False


def test_clean_and_filter_entries_enforces_7_day_lookback_and_15_item_cap():
    feed = FeedSource(
        name="OpenAI News",
        slug="openai_news",
        url="https://openai.com/news/rss.xml",
        source_type="ai_blog",
    )
    now_ts = 1766000000

    # 18 recent entries (newest at i=0) + 2 entries older than 7 days
    entries = []
    for i in range(18):
        entries.append(
            {
                "title": f"Post {i}",
                "link": f"https://openai.com/index/post-{i}",
                "published_parsed": time.gmtime(now_ts - i * 3600),
                "summary": f"<p>Summary {i}</p>",
            }
        )
    entries.append(
        {
            "title": "Old Post",
            "link": "https://openai.com/index/old",
            "published_parsed": time.gmtime(now_ts - 8 * 86400),
            "summary": "<p>Too old</p>",
        }
    )

    articles, filtered_count = clean_and_filter_entries(entries, feed, now_timestamp=now_ts)
    assert filtered_count == 0
    assert len(articles) == 15
    assert articles[0].title == "Post 0"
    assert articles[-1].title == "Post 14"
    assert articles[0].full_text == "Summary 0"


def test_clean_and_filter_entries_applies_noise_filter_only_to_github_releases():
    now_ts = 1766000000
    recent_time = time.gmtime(now_ts - 600)

    github_feed = FeedSource(
        name="FastAPI Releases",
        slug="fastapi_releases",
        url="https://github.com/fastapi/fastapi/releases.atom",
        source_type="github_release",
    )
    gh_entries = [
        {
            "title": "0.168.3",
            "link": "https://github.com/fastapi/fastapi/releases/tag/0.168.3",
            "updated_parsed": recent_time,
            "content": [{"value": "<p>Small fix</p>"}],
        },
        {
            "title": "0.169.0",
            "link": "https://github.com/fastapi/fastapi/releases/tag/0.169.0",
            "updated_parsed": recent_time,
            "content": [{"value": "<p>New release</p>"}],
        },
    ]
    gh_articles, gh_filtered = clean_and_filter_entries(gh_entries, github_feed, now_timestamp=now_ts)
    assert gh_filtered == 1
    assert len(gh_articles) == 1
    assert gh_articles[0].title == "0.169.0"

    blog_feed = FeedSource(
        name="OpenAI News",
        slug="openai_news",
        url="https://openai.com/news/rss.xml",
        source_type="ai_blog",
    )
    blog_entries = [
        {
            "title": "Introducing Model 1.2.3 beta",
            "link": "https://openai.com/index/model-1-2-3-beta",
            "published_parsed": recent_time,
            "summary": "<p>Research preview</p>",
        }
    ]
    blog_articles, blog_filtered = clean_and_filter_entries(blog_entries, blog_feed, now_timestamp=now_ts)
    assert blog_filtered == 0
    assert len(blog_articles) == 1
