"""SQLite storage layer for articles, app state, briefings, and API spend logs."""

from collections.abc import Iterable, Iterator
import contextlib
from pathlib import Path
import sqlite3
import time

from ingestion.models import Article

DEFAULT_DB_PATH = Path("data/firstlight.db")


def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection, creating parent directories if needed."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


@contextlib.contextmanager
def _db_session(db_path: Path | str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a transactional SQLite connection and always close it cleanly."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create all V1 SQLite tables and indexes if they do not exist."""
    with _db_session(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS articles (
                article_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                source TEXT NOT NULL,
                source_type TEXT NOT NULL,
                url TEXT NOT NULL UNIQUE,
                published_timestamp INTEGER NOT NULL,
                content_hash TEXT NOT NULL UNIQUE,
                full_text TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_articles_published_timestamp
                ON articles(published_timestamp);

            CREATE TABLE IF NOT EXISTS app_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS briefings (
                briefing_id TEXT PRIMARY KEY,
                window_start INTEGER NOT NULL,
                window_end INTEGER NOT NULL,
                is_manual_override INTEGER NOT NULL DEFAULT 0,
                confirmed_at INTEGER,
                payload_json TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS spend_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL,
                model TEXT NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                estimated_cost_usd REAL NOT NULL,
                created_at INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_spend_logs_created_at
                ON spend_logs(created_at);
            """
        )


def _row_to_article(row: sqlite3.Row) -> Article:
    """Convert a SQLite row into an Article model."""
    return Article(
        article_id=row["article_id"],
        title=row["title"],
        source=row["source"],
        source_type=row["source_type"],
        url=row["url"],
        published_timestamp=row["published_timestamp"],
        content_hash=row["content_hash"],
        full_text=row["full_text"],
    )


def article_exists(conn: sqlite3.Connection, url: str, content_hash: str) -> bool:
    """Return True if an article with the same url or content_hash is already stored."""
    row = conn.execute(
        "SELECT 1 FROM articles WHERE url = ? OR content_hash = ? LIMIT 1",
        (url, content_hash),
    ).fetchone()
    return row is not None


def _insert_article_row(
    conn: sqlite3.Connection,
    article: Article,
    created_ts: int,
) -> bool:
    """Insert a single article inside an open connection; return False if duplicate."""
    if article_exists(conn, article.url, article.content_hash):
        return False

    try:
        conn.execute(
            """
            INSERT INTO articles (
                article_id,
                title,
                source,
                source_type,
                url,
                published_timestamp,
                content_hash,
                full_text,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                article.article_id,
                article.title,
                article.source,
                article.source_type,
                article.url,
                article.published_timestamp,
                article.content_hash,
                article.full_text,
                created_ts,
            ),
        )
    except sqlite3.IntegrityError:
        return False

    return True


def insert_article(
    article: Article,
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    created_at: int | None = None,
) -> bool:
    """Insert one article if neither its url nor content_hash exists."""
    created_ts = int(time.time()) if created_at is None else created_at
    with _db_session(db_path) as conn:
        return _insert_article_row(conn, article, created_ts)


def insert_articles_returning_added(
    articles: Iterable[Article],
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    created_at: int | None = None,
) -> tuple[list[Article], int]:
    """Insert multiple articles in one transaction; return (added_articles, skipped_count)."""
    created_ts = int(time.time()) if created_at is None else created_at
    added_articles: list[Article] = []
    skipped_count = 0

    with _db_session(db_path) as conn:
        for article in articles:
            if _insert_article_row(conn, article, created_ts):
                added_articles.append(article)
            else:
                skipped_count += 1

    return added_articles, skipped_count


def insert_articles(
    articles: Iterable[Article],
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    created_at: int | None = None,
) -> tuple[int, int]:
    """Insert multiple articles in one transaction; return (added_count, skipped_count)."""
    added_articles, skipped_count = insert_articles_returning_added(
        articles,
        db_path=db_path,
        created_at=created_at,
    )
    return len(added_articles), skipped_count


def get_article_by_id(
    article_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Article | None:
    """Fetch one stored article by article_id, or None if not found."""
    with _db_session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM articles WHERE article_id = ?",
            (article_id,),
        ).fetchone()
    return _row_to_article(row) if row is not None else None


def get_articles_since(
    since_timestamp: int,
    limit: int = 50,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[Article]:
    """Fetch articles published at or after since_timestamp, ordered newest-first."""
    with _db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM articles
            WHERE published_timestamp >= ?
            ORDER BY published_timestamp DESC
            LIMIT ?
            """,
            (since_timestamp, limit),
        ).fetchall()
    return [_row_to_article(row) for row in rows]


def get_all_articles(db_path: Path | str = DEFAULT_DB_PATH) -> list[Article]:
    """Fetch all stored articles, ordered newest-first."""
    with _db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM articles ORDER BY published_timestamp DESC"
        ).fetchall()
    return [_row_to_article(row) for row in rows]


def set_app_state(
    key: str,
    value: str,
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    updated_at: int | None = None,
) -> None:
    """Upsert a key-value entry in app_state."""
    updated_ts = int(time.time()) if updated_at is None else updated_at
    with _db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO app_state (key, value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                updated_at = excluded.updated_at
            """,
            (key, value, updated_ts),
        )


def get_app_state(
    key: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> str | None:
    """Return the stored value for key from app_state, or None if missing."""
    with _db_session(db_path) as conn:
        row = conn.execute(
            "SELECT value FROM app_state WHERE key = ?",
            (key,),
        ).fetchone()
    return row["value"] if row is not None else None


def prune_old_articles(
    retention_days: int = 90,
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    now_timestamp: int | None = None,
) -> int:
    """Delete articles older than retention_days and return the deleted row count."""
    now_ts = int(time.time()) if now_timestamp is None else now_timestamp
    cutoff = now_ts - (retention_days * 86_400)
    with _db_session(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM articles WHERE published_timestamp < ?",
            (cutoff,),
        )
        return cursor.rowcount
