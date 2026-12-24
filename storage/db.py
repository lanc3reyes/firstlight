"""SQLite storage layer for articles, app state, briefings, and API spend logs."""

from collections.abc import Iterable, Iterator
import contextlib
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import time
from typing import Any

from config.pricing import DEFAULT_MONTHLY_BUDGET_USD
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


def get_articles_in_window(
    window_start: int,
    window_end: int,
    *,
    limit: int = 200,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[Article]:
    """Fetch articles published within [window_start, window_end], newest-first."""
    with _db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM articles
            WHERE published_timestamp >= ? AND published_timestamp <= ?
            ORDER BY published_timestamp DESC
            LIMIT ?
            """,
            (int(window_start), int(window_end), int(limit)),
        ).fetchall()
    return [_row_to_article(row) for row in rows]


def _row_to_briefing_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a briefings SQLite row into a plain dictionary."""
    return {
        "briefing_id": row["briefing_id"],
        "window_start": int(row["window_start"]),
        "window_end": int(row["window_end"]),
        "is_manual_override": bool(row["is_manual_override"]),
        "confirmed_at": int(row["confirmed_at"]) if row["confirmed_at"] is not None else None,
        "payload_json": row["payload_json"],
        "created_at": int(row["created_at"]),
    }


def save_briefing(
    *,
    briefing_id: str,
    window_start: int,
    window_end: int,
    is_manual_override: bool,
    payload_json: str,
    db_path: Path | str = DEFAULT_DB_PATH,
    created_at: int | None = None,
) -> None:
    """Persist a generated briefing with confirmed_at=NULL (does not advance cursor)."""
    created_ts = int(time.time()) if created_at is None else created_at
    with _db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO briefings (
                briefing_id,
                window_start,
                window_end,
                is_manual_override,
                confirmed_at,
                payload_json,
                created_at
            ) VALUES (?, ?, ?, ?, NULL, ?, ?)
            """,
            (
                briefing_id,
                int(window_start),
                int(window_end),
                1 if is_manual_override else 0,
                payload_json,
                created_ts,
            ),
        )


def get_briefing_by_id(
    briefing_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Fetch a stored briefing record by briefing_id, or None if missing."""
    with _db_session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM briefings WHERE briefing_id = ?",
            (briefing_id,),
        ).fetchone()
    return _row_to_briefing_dict(row) if row is not None else None


def get_latest_briefing(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    """Fetch the most recently created briefing record, or None if empty."""
    with _db_session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM briefings ORDER BY created_at DESC, rowid DESC LIMIT 1"
        ).fetchone()
    return _row_to_briefing_dict(row) if row is not None else None


def confirm_briefing(
    briefing_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    confirmed_at: int | None = None,
) -> dict[str, Any]:
    """Mark a briefing confirmed and advance last_confirmed_briefing_at unless manual."""
    confirmed_ts = int(time.time()) if confirmed_at is None else confirmed_at
    with _db_session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM briefings WHERE briefing_id = ?",
            (briefing_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Briefing not found: {briefing_id}")

        effective_confirmed_at = (
            int(row["confirmed_at"]) if row["confirmed_at"] is not None else confirmed_ts
        )
        if row["confirmed_at"] is None:
            conn.execute(
                "UPDATE briefings SET confirmed_at = ? WHERE briefing_id = ?",
                (effective_confirmed_at, briefing_id),
            )

        is_manual = bool(row["is_manual_override"])
        window_end = int(row["window_end"])
        cursor_row = conn.execute(
            "SELECT value FROM app_state WHERE key = ?",
            ("last_confirmed_briefing_at",),
        ).fetchone()
        existing_cursor = int(cursor_row["value"]) if cursor_row is not None else None

        if not is_manual:
            new_cursor = (
                window_end
                if existing_cursor is None
                else max(existing_cursor, window_end)
            )
            conn.execute(
                """
                INSERT INTO app_state (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                ("last_confirmed_briefing_at", str(new_cursor), effective_confirmed_at),
            )
            cursor_advanced = True
            current_cursor: int | None = new_cursor
        else:
            cursor_advanced = False
            current_cursor = existing_cursor

    return {
        "briefing_id": briefing_id,
        "confirmed_at": effective_confirmed_at,
        "is_manual_override": is_manual,
        "cursor_advanced": cursor_advanced,
        "last_confirmed_briefing_at": current_cursor,
    }


def record_spend(
    *,
    category: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    estimated_cost_usd: float,
    db_path: Path | str = DEFAULT_DB_PATH,
    created_at: int | None = None,
) -> int:
    """Record an LLM call's token usage and estimated USD cost in spend_logs."""
    if category not in {"normal", "eval"}:
        raise ValueError(f"Unsupported spend category: {category}")

    created_ts = int(time.time()) if created_at is None else created_at
    with _db_session(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO spend_logs (
                category,
                model,
                input_tokens,
                output_tokens,
                estimated_cost_usd,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                category,
                model,
                int(input_tokens),
                int(output_tokens),
                float(estimated_cost_usd),
                created_ts,
            ),
        )
        return int(cursor.lastrowid)


def get_monthly_spend_summary(
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    now_timestamp: int | None = None,
    monthly_budget_usd: float = DEFAULT_MONTHLY_BUDGET_USD,
) -> dict[str, Any]:
    """Summarize UTC current-month spend split by normal vs eval against monthly budget."""
    now_ts = int(time.time()) if now_timestamp is None else now_timestamp
    now_dt = datetime.fromtimestamp(now_ts, tz=timezone.utc)
    month_start_ts = int(
        datetime(now_dt.year, now_dt.month, 1, tzinfo=timezone.utc).timestamp()
    )

    totals: dict[str, dict[str, Any]] = {
        "normal": {"input_tokens": 0, "output_tokens": 0, "estimated_cost_usd": 0.0},
        "eval": {"input_tokens": 0, "output_tokens": 0, "estimated_cost_usd": 0.0},
    }

    with _db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                category,
                COALESCE(SUM(input_tokens), 0) AS total_input_tokens,
                COALESCE(SUM(output_tokens), 0) AS total_output_tokens,
                COALESCE(SUM(estimated_cost_usd), 0.0) AS total_cost_usd
            FROM spend_logs
            WHERE created_at >= ?
            GROUP BY category
            """,
            (month_start_ts,),
        ).fetchall()

    for row in rows:
        cat = str(row["category"])
        if cat in totals:
            totals[cat] = {
                "input_tokens": int(row["total_input_tokens"]),
                "output_tokens": int(row["total_output_tokens"]),
                "estimated_cost_usd": round(float(row["total_cost_usd"]), 6),
            }

    combined_cost = round(
        totals["normal"]["estimated_cost_usd"] + totals["eval"]["estimated_cost_usd"],
        6,
    )
    remaining = max(0.0, round(monthly_budget_usd - combined_cost, 6))

    return {
        "month": now_dt.strftime("%Y-%m"),
        "month_start_timestamp": month_start_ts,
        "normal": totals["normal"],
        "eval": totals["eval"],
        "combined_cost_usd": combined_cost,
        "monthly_budget_usd": round(float(monthly_budget_usd), 6),
        "remaining_budget_usd": remaining,
    }
