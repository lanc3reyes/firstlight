"""Pure, deterministic cleaning and filtering helpers for RSS/Atom feed entries."""

import calendar
import hashlib
import re
import time
from collections.abc import Iterable, Mapping
from typing import Any

from bs4 import BeautifulSoup

from ingestion.models import Article, FeedSource

LOOKBACK_DAYS = 7
MAX_ITEMS_PER_FEED = 15

HIGH_SIGNAL_PATTERN = re.compile(
    r"\b(breaking(?:\s+change)?|deprecat\w*|security|cve(?:-\d{4}-\d+)?|vulnerabilit\w*|major\s+feature)\b",
    re.IGNORECASE,
)
SEMVER_PATTERN = re.compile(
    r"(?:^|[^0-9A-Za-z])v?(\d+)\.(\d+)\.(\d+)([-.]?(?:alpha|beta|rc|a|b|dev|pre)\d*(?:\.\d+)*)?(?=$|\s|[^0-9A-Za-z])",
    re.IGNORECASE,
)
PRERELEASE_TEXT_PATTERN = re.compile(
    r"(?:^|[^a-zA-Z0-9])(alpha|beta|rc\d*)(?:$|[^a-zA-Z0-9])",
    re.IGNORECASE,
)


def strip_html(raw_html: str | None) -> str:
    """Strip HTML tags and collapse whitespace into clean plain text."""
    if not raw_html:
        return ""
    soup = BeautifulSoup(raw_html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text(separator=" ")
    return re.sub(r"\s+", " ", text).strip()


def extract_raw_body(entry: Mapping[str, Any]) -> str:
    """Extract the raw HTML/text body from a parsed RSS or Atom entry."""
    content = entry.get("content")
    if isinstance(content, list) and content:
        first_item = content[0]
        if isinstance(first_item, Mapping):
            value = first_item.get("value")
            if isinstance(value, str) and value.strip():
                return value
    summary = entry.get("summary") or entry.get("description") or ""
    return summary if isinstance(summary, str) else ""


def resolve_entry_url(entry: Mapping[str, Any]) -> str | None:
    """Return the entry's link, falling back to guid or id if missing."""
    for field in ("link", "guid", "id"):
        value = entry.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def extract_published_timestamp(entry: Mapping[str, Any]) -> int | None:
    """Convert published_parsed or updated_parsed into a UTC Unix integer timestamp."""
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if parsed is None:
        return None
    try:
        return int(calendar.timegm(parsed))
    except (TypeError, ValueError, OverflowError):
        return None


def build_article_id(source_slug: str, url: str) -> str:
    """Build a deterministic article_id from source slug and URL."""
    url_digest = hashlib.sha256(url.strip().encode("utf-8")).hexdigest()[:12]
    return f"{source_slug}_{url_digest}"


def compute_content_hash(title: str, full_text: str) -> str:
    """Compute a SHA-256 hash over normalized title and body text.

    Including the title prevents collisions when feeds (e.g., DeepMind) omit descriptions.
    """
    normalized = re.sub(r"\s+", " ", f"{title}\n{full_text}").strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def is_noisy_github_release(title: str, full_text: str = "") -> bool:
    """Return True for pre-releases or routine patches without high-signal keywords."""
    if HIGH_SIGNAL_PATTERN.search(f"{title}\n{full_text}"):
        return False

    if PRERELEASE_TEXT_PATTERN.search(title):
        return True

    match = SEMVER_PATTERN.search(title)
    if match:
        prerelease_suffix = match.group(4)
        patch_num = int(match.group(3))
        if prerelease_suffix or patch_num > 0:
            return True
        return False

    return False


def clean_and_filter_entries(
    entries: Iterable[Mapping[str, Any]],
    feed: FeedSource,
    *,
    now_timestamp: int | None = None,
    lookback_days: int = LOOKBACK_DAYS,
    max_items: int = MAX_ITEMS_PER_FEED,
) -> tuple[list[Article], int]:
    """Normalize, window-filter, cap, and noise-filter raw entries for one feed."""
    now_ts = int(time.time()) if now_timestamp is None else now_timestamp
    cutoff = now_ts - (lookback_days * 86_400)

    recent_entries: list[tuple[int, Mapping[str, Any]]] = []
    for entry in entries:
        ts = extract_published_timestamp(entry)
        if ts is not None and ts >= cutoff:
            recent_entries.append((ts, entry))

    recent_entries.sort(key=lambda item: item[0], reverse=True)
    capped_entries = recent_entries[:max_items]

    articles: list[Article] = []
    filtered_count = 0

    for ts, entry in capped_entries:
        url = resolve_entry_url(entry)
        if url is None:
            continue

        title = strip_html(entry.get("title"))
        if not title:
            continue

        full_text = strip_html(extract_raw_body(entry))

        if feed.source_type == "github_release" and is_noisy_github_release(title, full_text):
            filtered_count += 1
            continue

        articles.append(
            Article(
                article_id=build_article_id(feed.slug, url),
                title=title,
                source=feed.name,
                source_type=feed.source_type,
                url=url,
                published_timestamp=ts,
                content_hash=compute_content_hash(title, full_text),
                full_text=full_text,
            )
        )

    return articles, filtered_count
