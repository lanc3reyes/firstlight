"""Feed fetching, resilient ingestion orchestration, and frozen snapshot helpers."""

import argparse
from collections.abc import Callable, Sequence
import json
from pathlib import Path
import time

import feedparser
import httpx

from ingestion.cleaner import (
    LOOKBACK_DAYS,
    MAX_ITEMS_PER_FEED,
    clean_and_filter_entries,
)
from ingestion.models import CORE_FEEDS, Article, FeedSource, IngestSummary
from storage.db import (
    DEFAULT_DB_PATH,
    get_all_articles,
    init_db,
    insert_articles,
    set_app_state,
)

DEFAULT_TIMEOUT_SECONDS = 15.0
DEFAULT_USER_AGENT = "Firstlight/0.1"
DEFAULT_SNAPSHOT_PATH = Path("eval/frozen_data/articles_snapshot.json")

FeedFetcher = Callable[[str, float], str]


def fetch_feed_xml(url: str, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> str:
    """Download raw RSS or Atom XML text with an explicit HTTP timeout."""
    response = httpx.get(
        url,
        timeout=timeout,
        follow_redirects=True,
        headers={"User-Agent": DEFAULT_USER_AGENT},
    )
    response.raise_for_status()
    return response.text


def run_ingestion(
    feeds: Sequence[FeedSource] = CORE_FEEDS,
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    fetcher: FeedFetcher = fetch_feed_xml,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    now_timestamp: int | None = None,
    lookback_days: int = LOOKBACK_DAYS,
    max_items: int = MAX_ITEMS_PER_FEED,
) -> IngestSummary:
    """Fetch, clean, filter, and store articles from all configured feeds."""
    init_db(db_path)
    now_ts = int(time.time()) if now_timestamp is None else now_timestamp
    summary = IngestSummary()
    succeeded_feeds = 0

    for feed in feeds:
        try:
            raw_xml = fetcher(feed.url, timeout)
            parsed = feedparser.parse(raw_xml)
            if parsed.bozo and not parsed.entries:
                raise ValueError(f"Failed to parse feed XML: {parsed.bozo_exception}")

            articles, filtered_count = clean_and_filter_entries(
                parsed.entries,
                feed,
                now_timestamp=now_ts,
                lookback_days=lookback_days,
                max_items=max_items,
            )
            added_count, skipped_count = insert_articles(
                articles,
                db_path=db_path,
                created_at=now_ts,
            )

            summary.added_count += added_count
            summary.skipped_count += skipped_count
            summary.filtered_count += filtered_count
            succeeded_feeds += 1
        except Exception as exc:
            summary.feed_errors.append(f"{feed.name}: {exc}")

    if succeeded_feeds > 0:
        set_app_state(
            "last_ingest_at",
            str(now_ts),
            db_path=db_path,
            updated_at=now_ts,
        )

    return summary


def export_frozen_snapshot(
    db_path: Path | str = DEFAULT_DB_PATH,
    output_path: Path | str = DEFAULT_SNAPSHOT_PATH,
    *,
    captured_at: int | None = None,
) -> Path:
    """Export all stored articles from SQLite to a deterministic JSON snapshot."""
    articles = get_all_articles(db_path)
    ts = int(time.time()) if captured_at is None else captured_at

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "captured_at": ts,
        "article_count": len(articles),
        "articles": [article.model_dump() for article in articles],
    }
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return target


def load_frozen_snapshot(
    snapshot_path: Path | str,
    db_path: Path | str,
) -> tuple[int, int]:
    """Load a frozen JSON snapshot into a target SQLite database."""
    init_db(db_path)
    payload = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
    articles = [Article(**item) for item in payload.get("articles", [])]
    return insert_articles(articles, db_path=db_path)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for running ingestion and optionally freezing a snapshot."""
    parser = argparse.ArgumentParser(description="Run Firstlight Day 2 feed ingestion.")
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="Export ingested SQLite articles to a frozen JSON snapshot.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Path to SQLite database file.",
    )
    parser.add_argument(
        "--snapshot-path",
        type=Path,
        default=DEFAULT_SNAPSHOT_PATH,
        help="Output path for the frozen JSON snapshot.",
    )
    args = parser.parse_args(argv)

    summary = run_ingestion(db_path=args.db_path)
    print(summary.model_dump_json(indent=2))

    if args.freeze:
        saved_path = export_frozen_snapshot(
            db_path=args.db_path,
            output_path=args.snapshot_path,
        )
        article_count = len(get_all_articles(args.db_path))
        print(f"Saved frozen snapshot ({article_count} articles) to {saved_path}")


if __name__ == "__main__":
    main()
