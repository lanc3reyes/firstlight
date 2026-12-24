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
    insert_articles_returning_added,
    prune_old_articles,
    set_app_state,
)
from storage.vector_store import DEFAULT_CHROMA_PATH, VectorStore

DEFAULT_TIMEOUT_SECONDS = 15.0
DEFAULT_USER_AGENT = "Firstlight/0.1"
DEFAULT_RETENTION_DAYS = 90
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


def prune_expired_data(
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    vector_store: VectorStore | None = None,
    retention_days: int = DEFAULT_RETENTION_DAYS,
    now_timestamp: int | None = None,
) -> tuple[int, int]:
    """Prune expired articles (>retention_days) from SQLite and ChromaDB."""
    deleted_articles = prune_old_articles(
        retention_days=retention_days,
        db_path=db_path,
        now_timestamp=now_timestamp,
    )
    deleted_chunks = (
        vector_store.prune_old_chunks(
            retention_days=retention_days,
            now_timestamp=now_timestamp,
        )
        if vector_store is not None
        else 0
    )
    return deleted_articles, deleted_chunks


def run_ingestion(
    feeds: Sequence[FeedSource] = CORE_FEEDS,
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    vector_store: VectorStore | None = None,
    fetcher: FeedFetcher = fetch_feed_xml,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    now_timestamp: int | None = None,
    lookback_days: int = LOOKBACK_DAYS,
    max_items: int = MAX_ITEMS_PER_FEED,
    retention_days: int | None = DEFAULT_RETENTION_DAYS,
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
            added_articles, skipped_count = insert_articles_returning_added(
                articles,
                db_path=db_path,
                created_at=now_ts,
            )
            if vector_store is not None and added_articles:
                vector_store.upsert_articles(added_articles)

            summary.added_count += len(added_articles)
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

    if retention_days is not None:
        prune_expired_data(
            db_path=db_path,
            vector_store=vector_store,
            retention_days=retention_days,
            now_timestamp=now_ts,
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
    *,
    vector_store: VectorStore | None = None,
) -> tuple[int, int]:
    """Load a frozen JSON snapshot into SQLite and optionally index into ChromaDB."""
    init_db(db_path)
    payload = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
    articles = [Article(**item) for item in payload.get("articles", [])]
    added_articles, skipped_count = insert_articles_returning_added(
        articles,
        db_path=db_path,
    )
    if vector_store is not None and articles:
        vector_store.upsert_articles(articles)
    return len(added_articles), skipped_count


def sync_sqlite_to_vector_store(
    db_path: Path | str = DEFAULT_DB_PATH,
    vector_store: VectorStore | None = None,
) -> int:
    """Chunk and upsert all SQLite articles into ChromaDB; return chunk count."""
    store = vector_store if vector_store is not None else VectorStore()
    articles = get_all_articles(db_path)
    return store.upsert_articles(articles)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for running ingestion and optionally freezing a snapshot."""
    parser = argparse.ArgumentParser(description="Run Firstlight feed ingestion.")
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
        "--chroma-path",
        type=Path,
        default=DEFAULT_CHROMA_PATH,
        help="Path to ChromaDB persistence directory.",
    )
    parser.add_argument(
        "--skip-embed",
        action="store_true",
        help="Skip ChromaDB chunking and embedding during ingestion.",
    )
    parser.add_argument(
        "--snapshot-path",
        type=Path,
        default=DEFAULT_SNAPSHOT_PATH,
        help="Output path for the frozen JSON snapshot.",
    )
    args = parser.parse_args(argv)

    store = None if args.skip_embed else VectorStore(persist_directory=args.chroma_path)
    summary = run_ingestion(db_path=args.db_path, vector_store=store)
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
