"""Local-only SQLite and ChromaDB tools for the /ask follow-up agent."""

import json
from pathlib import Path

from langchain_core.tools import BaseTool, tool

from config.settings import wrap_untrusted_source
from storage.db import DEFAULT_DB_PATH, get_article_by_id, get_articles_since
from storage.vector_store import VectorStore

MAX_LATEST_NEWS_LIMIT = 25
MAX_SEARCH_TOP_K = 15
EXCERPT_CHARS = 240


def format_latest_news_result(
    since_timestamp: int,
    limit: int = 10,
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> str:
    """Query local SQLite for recent articles since a Unix timestamp."""
    if limit <= 0:
        raise ValueError("limit must be positive")

    clamped_limit = min(int(limit), MAX_LATEST_NEWS_LIMIT)
    articles = get_articles_since(
        since_timestamp=int(since_timestamp),
        limit=clamped_limit,
        db_path=db_path,
    )

    items = []
    for article in articles:
        body = article.full_text.strip()
        excerpt = (
            body[:EXCERPT_CHARS] + "..." if len(body) > EXCERPT_CHARS else body
        )
        items.append(
            {
                "article_id": article.article_id,
                "source": article.source,
                "source_type": article.source_type,
                "url": article.url,
                "published_timestamp": int(article.published_timestamp),
                "title": wrap_untrusted_source(
                    article.title, source_id=f"{article.article_id}:title"
                ),
                "excerpt": wrap_untrusted_source(
                    excerpt or "(No summary text stored.)",
                    source_id=f"{article.article_id}:excerpt",
                ),
            }
        )
    return json.dumps(items, ensure_ascii=False)


def format_knowledge_base_search_result(
    query: str,
    top_k: int = 5,
    since_days: int | None = None,
    *,
    vector_store: VectorStore | None = None,
    now_timestamp: int | None = None,
) -> str:
    """Search local ChromaDB semantically with optional since_days Unix-timestamp filter."""
    if not query.strip() or top_k <= 0 or vector_store is None:
        return json.dumps([])

    clamped_top_k = min(int(top_k), MAX_SEARCH_TOP_K)
    hits = vector_store.search(
        query,
        top_k=clamped_top_k,
        since_days=since_days,
        now_timestamp=now_timestamp,
    )

    results = [
        {
            "article_id": hit.article_id,
            "source": hit.source,
            "url": hit.url,
            "published_timestamp": int(hit.published_timestamp),
            "distance": round(hit.distance, 6),
            "title": wrap_untrusted_source(
                hit.title, source_id=f"{hit.article_id}:title"
            ),
            "chunk_text": wrap_untrusted_source(
                hit.chunk_text, source_id=hit.chunk_id
            ),
        }
        for hit in hits
    ]
    return json.dumps(results, ensure_ascii=False)


def format_full_article_result(
    article_id: str,
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> str:
    """Fetch a stored article's cleaned full text strictly by internal SQLite article_id."""
    cleaned_id = article_id.strip()
    if (
        not cleaned_id
        or cleaned_id.startswith("http://")
        or cleaned_id.startswith("https://")
        or "://" in cleaned_id
    ):
        return json.dumps(
            {
                "error": "Article not found in local storage",
                "article_id": article_id,
            }
        )

    article = get_article_by_id(cleaned_id, db_path=db_path)
    if article is None:
        return json.dumps(
            {
                "error": "Article not found in local storage",
                "article_id": cleaned_id,
            }
        )

    body = article.full_text.strip()
    return json.dumps(
        {
            "article_id": article.article_id,
            "source": article.source,
            "source_type": article.source_type,
            "url": article.url,
            "published_timestamp": int(article.published_timestamp),
            "has_limited_details": len(body) < 80,
            "title": wrap_untrusted_source(
                article.title, source_id=f"{article.article_id}:title"
            ),
            "full_text": wrap_untrusted_source(
                body or "(No body text stored; details are limited.)",
                source_id=f"{article.article_id}:full_text",
            ),
        },
        ensure_ascii=False,
    )


def build_local_tools(
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    vector_store: VectorStore | None = None,
    now_timestamp: int | None = None,
) -> list[BaseTool]:
    """Build the 3 local-only LangChain tools bound to SQLite and ChromaDB."""

    @tool
    def get_latest_news(since_timestamp: int, limit: int = 10) -> str:
        """Query local SQLite for recent articles published at or after since_timestamp (Unix seconds)."""
        return format_latest_news_result(
            since_timestamp=since_timestamp,
            limit=limit,
            db_path=db_path,
        )

    @tool
    def search_knowledge_base(
        query: str,
        top_k: int = 5,
        since_days: int | None = None,
    ) -> str:
        """Search local ChromaDB chunks by semantic meaning with an optional since_days recency filter."""
        return format_knowledge_base_search_result(
            query=query,
            top_k=top_k,
            since_days=since_days,
            vector_store=vector_store,
            now_timestamp=now_timestamp,
        )

    @tool
    def read_full_article(article_id: str) -> str:
        """Read the saved full text of one local article strictly by its SQLite article_id."""
        return format_full_article_result(article_id=article_id, db_path=db_path)

    return [get_latest_news, search_knowledge_base, read_full_article]
