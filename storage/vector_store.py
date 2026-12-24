"""ChromaDB vector store with local MiniLM embeddings and Unix timestamp filtering."""

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
import functools
import json
from pathlib import Path
import time
from typing import Any

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from pydantic import BaseModel

from ingestion.chunker import CHUNK_OVERLAP, CHUNK_SIZE, chunk_articles
from ingestion.models import Article, ArticleChunk

DEFAULT_CHROMA_PATH = Path("data/chroma_db")
DEFAULT_COLLECTION_NAME = "firstlight_articles"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class SearchHit(BaseModel):
    """A single semantic search result returned from ChromaDB."""

    chunk_id: str
    article_id: str
    title: str
    source: str
    source_type: str
    url: str
    published_timestamp: int
    chunk_text: str
    distance: float


@functools.lru_cache(maxsize=2)
def get_embedding_function(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> EmbeddingFunction[Documents]:
    """Return a cached local SentenceTransformer embedding function."""
    return SentenceTransformerEmbeddingFunction(model_name=model_name)


def build_since_days_filter(
    since_days: int | None,
    *,
    now_timestamp: int | None = None,
) -> dict[str, Any] | None:
    """Build a ChromaDB metadata filter for articles published within since_days."""
    if since_days is None:
        return None
    if since_days < 0:
        raise ValueError("since_days must be non-negative")

    now_ts = int(time.time()) if now_timestamp is None else now_timestamp
    cutoff = now_ts - (since_days * 86_400)
    return {"published_timestamp": {"$gte": cutoff}}


def build_timestamp_filter(
    since_timestamp: int | None = None,
    until_timestamp: int | None = None,
) -> dict[str, Any] | None:
    """Build a ChromaDB metadata filter for an explicit Unix timestamp window."""
    if since_timestamp is not None and until_timestamp is not None:
        return {
            "$and": [
                {"published_timestamp": {"$gte": int(since_timestamp)}},
                {"published_timestamp": {"$lte": int(until_timestamp)}},
            ]
        }
    if since_timestamp is not None:
        return {"published_timestamp": {"$gte": int(since_timestamp)}}
    if until_timestamp is not None:
        return {"published_timestamp": {"$lte": int(until_timestamp)}}
    return None


class VectorStore:
    """Persistent ChromaDB wrapper for article chunks and time-filtered search."""

    def __init__(
        self,
        persist_directory: Path | str = DEFAULT_CHROMA_PATH,
        *,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        embedding_function: EmbeddingFunction[Documents] | None = None,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=str(self.persist_directory))
        ef = (
            embedding_function
            if embedding_function is not None
            else get_embedding_function(embedding_model)
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        """Return the number of indexed chunks in the collection."""
        return self.collection.count()

    def health_check(self) -> bool:
        """Return True when the ChromaDB collection responds to count()."""
        try:
            return self.count() >= 0
        except Exception:
            return False

    def upsert_chunks(self, chunks: Sequence[ArticleChunk]) -> int:
        """Idempotently upsert ArticleChunk records into ChromaDB."""
        if not chunks:
            return 0

        self.collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            metadatas=[
                {
                    "article_id": chunk.article_id,
                    "chunk_index": int(chunk.chunk_index),
                    "title": chunk.title,
                    "source": chunk.source,
                    "source_type": chunk.source_type,
                    "url": chunk.url,
                    "published_timestamp": int(chunk.published_timestamp),
                }
                for chunk in chunks
            ],
        )
        return len(chunks)

    def upsert_articles(
        self,
        articles: Sequence[Article],
        *,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
    ) -> int:
        """Chunk and upsert articles into ChromaDB; return chunk count upserted."""
        chunks = chunk_articles(
            articles,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return self.upsert_chunks(chunks)

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        since_days: int | None = None,
        since_timestamp: int | None = None,
        until_timestamp: int | None = None,
        now_timestamp: int | None = None,
    ) -> list[SearchHit]:
        """Search indexed chunks semantically with optional Unix timestamp filtering."""
        if not query.strip() or top_k <= 0:
            return []

        if since_days is not None and (
            since_timestamp is not None or until_timestamp is not None
        ):
            raise ValueError(
                "Pass either since_days or since_timestamp/until_timestamp, not both"
            )

        total_count = self.count()
        if total_count == 0:
            return []

        where = (
            build_since_days_filter(since_days, now_timestamp=now_timestamp)
            if since_days is not None
            else build_timestamp_filter(
                since_timestamp=since_timestamp,
                until_timestamp=until_timestamp,
            )
        )

        if where is not None:
            matching = self.collection.get(where=where, include=[])
            matching_ids = matching.get("ids") or []
            if not matching_ids:
                return []
            n_results = min(top_k, len(matching_ids))
        else:
            n_results = min(top_k, total_count)

        raw = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        hits: list[SearchHit] = []
        for chunk_id, doc, meta, dist in zip(ids, docs, metas, distances):
            if meta is None:
                continue
            hits.append(
                SearchHit(
                    chunk_id=chunk_id,
                    article_id=str(meta["article_id"]),
                    title=str(meta["title"]),
                    source=str(meta["source"]),
                    source_type=str(meta["source_type"]),
                    url=str(meta["url"]),
                    published_timestamp=int(meta["published_timestamp"]),
                    chunk_text=doc or "",
                    distance=float(dist),
                )
            )

        hits.sort(key=lambda hit: hit.distance)
        return hits

    def prune_old_chunks(
        self,
        retention_days: int = 90,
        *,
        now_timestamp: int | None = None,
    ) -> int:
        """Delete chunks older than retention_days and return deleted count."""
        now_ts = int(time.time()) if now_timestamp is None else now_timestamp
        cutoff = now_ts - (retention_days * 86_400)
        expired = self.collection.get(
            where={"published_timestamp": {"$lt": cutoff}},
            include=[],
        )
        expired_ids = expired.get("ids") or []
        if not expired_ids:
            return 0
        self.collection.delete(ids=expired_ids)
        return len(expired_ids)


def main(argv: Sequence[str] | None = None) -> None:
    """Terminal semantic search CLI for testing ChromaDB retrieval."""
    from storage.db import get_all_articles

    parser = argparse.ArgumentParser(description="Search Firstlight ChromaDB vector store.")
    parser.add_argument("positional_query", nargs="?", help="Semantic search query.")
    parser.add_argument("--query", dest="flag_query", help="Semantic search query.")
    parser.add_argument("--top-k", type=int, default=5, help="Maximum hits to return.")
    parser.add_argument(
        "--since-days",
        type=int,
        default=None,
        help="Optional recency filter in days.",
    )
    parser.add_argument(
        "--chroma-path",
        type=Path,
        default=DEFAULT_CHROMA_PATH,
        help="Path to ChromaDB persistence directory.",
    )
    parser.add_argument(
        "--sync-snapshot",
        type=Path,
        default=None,
        help="Optional frozen snapshot JSON to index before querying.",
    )
    parser.add_argument(
        "--sync-db",
        type=Path,
        default=None,
        help="Optional SQLite DB path to index before querying.",
    )
    args = parser.parse_args(argv)

    query = args.flag_query or args.positional_query
    if not query:
        parser.error("Provide a search query via positional argument or --query.")

    store = VectorStore(persist_directory=args.chroma_path)

    if args.sync_snapshot is not None:
        payload = json.loads(args.sync_snapshot.read_text(encoding="utf-8"))
        articles = [Article(**item) for item in payload.get("articles", [])]
        indexed = store.upsert_articles(articles)
        print(f"Indexed {indexed} chunks from {args.sync_snapshot}")

    if args.sync_db is not None:
        articles = get_all_articles(args.sync_db)
        indexed = store.upsert_articles(articles)
        print(f"Indexed {indexed} chunks from {args.sync_db}")

    hits = store.search(query, top_k=args.top_k, since_days=args.since_days)
    print(f"Query: {query!r} | Store chunks: {store.count()} | Hits: {len(hits)}")
    for idx, hit in enumerate(hits, start=1):
        published_iso = datetime.fromtimestamp(
            hit.published_timestamp, tz=timezone.utc
        ).strftime("%Y-%m-%d %H:%M UTC")
        preview = hit.chunk_text[:180].replace("\n", " ")
        print(
            f"{idx}. [{hit.source}] {hit.title} "
            f"(article_id={hit.article_id}, ts={hit.published_timestamp} / {published_iso}, "
            f"distance={hit.distance:.4f})\n"
            f"   URL: {hit.url}\n"
            f"   Chunk: {preview}"
        )


if __name__ == "__main__":
    main()
