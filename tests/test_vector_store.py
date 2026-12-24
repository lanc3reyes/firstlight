import math
from pathlib import Path
import re
from typing import Any

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
import pytest

from ingestion.models import Article
from storage.vector_store import (
    VectorStore,
    build_since_days_filter,
    build_timestamp_filter,
)


class HashEmbeddingFunction(EmbeddingFunction[Documents]):
    """Deterministic lightweight bag-of-words embedding function for fast unit tests."""

    _VOCAB = (
        "langchain",
        "fastapi",
        "chromadb",
        "agent",
        "security",
        "deprecation",
        "rag",
        "sqlite",
        "release",
        "evaluation",
    )

    def __init__(self) -> None:
        pass

    @staticmethod
    def name() -> str:
        return "hash_test_embedding"

    def get_config(self) -> dict[str, Any]:
        return {}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "HashEmbeddingFunction":
        return HashEmbeddingFunction()

    def _embed_text(self, text: str) -> list[float]:
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        vec = [float(sum(1 for tok in tokens if tok == term)) for term in self._VOCAB]
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            # Avoid zero-norm vector for cosine distance
            return [1.0] + [0.0] * (len(self._VOCAB) - 1)
        return [v / norm for v in vec]

    def __call__(self, input: Documents) -> Embeddings:
        return [self._embed_text(doc) for doc in input]

    def embed_query(self, input: Documents) -> Embeddings:
        return self.__call__(input)


def _make_article(
    *,
    article_id: str,
    title: str,
    full_text: str,
    published_timestamp: int,
    source: str = "OpenAI News",
    source_type: str = "ai_blog",
) -> Article:
    return Article(
        article_id=article_id,
        title=title,
        source=source,
        source_type=source_type,  # type: ignore[arg-type]
        url=f"https://example.com/{article_id}",
        published_timestamp=published_timestamp,
        content_hash=f"hash_{article_id}",
        full_text=full_text,
    )


def test_build_since_days_filter_variants():
    assert build_since_days_filter(None) is None

    now_ts = 1798000000
    assert build_since_days_filter(0, now_timestamp=now_ts) == {
        "published_timestamp": {"$gte": now_ts}
    }
    assert build_since_days_filter(7, now_timestamp=now_ts) == {
        "published_timestamp": {"$gte": now_ts - 7 * 86_400}
    }

    with pytest.raises(ValueError):
        build_since_days_filter(-1, now_timestamp=now_ts)


def test_build_timestamp_filter_variants():
    assert build_timestamp_filter() is None
    assert build_timestamp_filter(since_timestamp=100) == {
        "published_timestamp": {"$gte": 100}
    }
    assert build_timestamp_filter(until_timestamp=200) == {
        "published_timestamp": {"$lte": 200}
    }
    assert build_timestamp_filter(since_timestamp=100, until_timestamp=200) == {
        "$and": [
            {"published_timestamp": {"$gte": 100}},
            {"published_timestamp": {"$lte": 200}},
        ]
    }


def test_upsert_articles_is_idempotent_and_preserves_int_timestamp(tmp_path: Path):
    store = VectorStore(
        persist_directory=tmp_path / "chroma",
        embedding_function=HashEmbeddingFunction(),
    )
    assert store.health_check() is True
    assert store.count() == 0

    articles = [
        _make_article(
            article_id="art_1",
            title="LangChain agent update",
            full_text="LangChain agent tool calling improvements.",
            published_timestamp=1797984000,
        ),
        _make_article(
            article_id="art_2",
            title="FastAPI deprecation note",
            full_text="FastAPI deprecation warning for old config.",
            published_timestamp=1797900000,
            source="FastAPI Releases",
            source_type="github_release",
        ),
    ]

    first_count = store.upsert_articles(articles)
    assert first_count == 2
    assert store.count() == 2

    # Re-upserting identical articles must not duplicate chunks
    second_count = store.upsert_articles(articles)
    assert second_count == 2
    assert store.count() == 2

    hits = store.search("LangChain agent", top_k=5)
    assert len(hits) == 2
    assert isinstance(hits[0].published_timestamp, int)
    assert hits[0].article_id == "art_1"


def test_search_respects_since_days_and_empty_edge_cases(tmp_path: Path):
    now_ts = 1798000000
    store = VectorStore(
        persist_directory=tmp_path / "chroma",
        embedding_function=HashEmbeddingFunction(),
    )

    assert store.search("langchain", top_k=3) == []

    old_article = _make_article(
        article_id="old_art",
        title="Old LangChain agent post",
        full_text="LangChain agent release from 20 days ago.",
        published_timestamp=now_ts - (20 * 86_400),
    )
    recent_article = _make_article(
        article_id="new_art",
        title="Recent LangChain agent post",
        full_text="LangChain agent release from 2 days ago.",
        published_timestamp=now_ts - (2 * 86_400),
    )
    store.upsert_articles([old_article, recent_article])

    assert store.search("   ", top_k=3) == []
    assert store.search("langchain", top_k=0) == []

    # Requesting more hits than exist clamps cleanly
    all_hits = store.search("langchain agent", top_k=10, now_timestamp=now_ts)
    assert len(all_hits) == 2

    # since_days=7 excludes the 20-day-old article
    recent_hits = store.search(
        "langchain agent",
        top_k=5,
        since_days=7,
        now_timestamp=now_ts,
    )
    assert [h.article_id for h in recent_hits] == ["new_art"]

    # Filter matching zero documents returns [] instead of raising
    future_hits = store.search(
        "langchain agent",
        top_k=5,
        since_timestamp=now_ts + 86_400,
    )
    assert future_hits == []

    with pytest.raises(ValueError):
        store.search("langchain", since_days=7, since_timestamp=now_ts)


def test_prune_old_chunks_removes_only_expired_chunks(tmp_path: Path):
    now_ts = 1798000000
    store = VectorStore(
        persist_directory=tmp_path / "chroma",
        embedding_function=HashEmbeddingFunction(),
    )

    expired = _make_article(
        article_id="expired_art",
        title="Expired article",
        full_text="Security update from 95 days ago.",
        published_timestamp=now_ts - (95 * 86_400),
    )
    kept = _make_article(
        article_id="kept_art",
        title="Kept article",
        full_text="Security update from 10 days ago.",
        published_timestamp=now_ts - (10 * 86_400),
    )
    store.upsert_articles([expired, kept])
    assert store.count() == 2

    deleted = store.prune_old_chunks(retention_days=90, now_timestamp=now_ts)
    assert deleted == 1
    assert store.count() == 1
    remaining = store.search("security", top_k=5)
    assert [h.article_id for h in remaining] == ["kept_art"]
