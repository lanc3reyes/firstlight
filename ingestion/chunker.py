"""Deterministic 500/75 text chunking for articles prior to vector indexing."""

from collections.abc import Iterable

from langchain_text_splitters import RecursiveCharacterTextSplitter

from ingestion.models import Article, ArticleChunk

CHUNK_SIZE = 500
CHUNK_OVERLAP = 75


def build_chunk_source_text(article: Article) -> str:
    """Combine article title and body into a clean string for chunking."""
    title = article.title.strip()
    body = article.full_text.strip()
    if title and body:
        return f"{title}\n\n{body}"
    return title or body


def chunk_article(
    article: Article,
    *,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[ArticleChunk]:
    """Split a single Article into overlapping ArticleChunk records."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    source_text = build_chunk_source_text(article)
    if not source_text:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    raw_pieces = [piece.strip() for piece in splitter.split_text(source_text)]
    non_empty_pieces = [piece for piece in raw_pieces if piece]

    return [
        ArticleChunk(
            chunk_id=f"{article.article_id}__chunk_{idx}",
            article_id=article.article_id,
            chunk_index=idx,
            text=piece,
            title=article.title,
            source=article.source,
            source_type=article.source_type,
            url=article.url,
            published_timestamp=article.published_timestamp,
        )
        for idx, piece in enumerate(non_empty_pieces)
    ]


def chunk_articles(
    articles: Iterable[Article],
    *,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[ArticleChunk]:
    """Chunk an iterable of articles while preserving article and chunk order."""
    chunks: list[ArticleChunk] = []
    for article in articles:
        chunks.extend(
            chunk_article(
                article,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return chunks
