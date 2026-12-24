import pytest

from ingestion.chunker import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    build_chunk_source_text,
    chunk_article,
    chunk_articles,
)
from ingestion.models import Article


def _make_article(
    *,
    article_id: str = "openai_news_001",
    title: str = "LangChain Structured Output Guide",
    full_text: str = "Short body text.",
    published_timestamp: int = 1797984000,
) -> Article:
    return Article(
        article_id=article_id,
        title=title,
        source="OpenAI News",
        source_type="ai_blog",
        url=f"https://example.com/{article_id}",
        published_timestamp=published_timestamp,
        content_hash=f"hash_{article_id}",
        full_text=full_text,
    )


def test_short_article_produces_single_chunk_with_metadata():
    article = _make_article()
    chunks = chunk_article(article)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.chunk_id == "openai_news_001__chunk_0"
    assert chunk.article_id == "openai_news_001"
    assert chunk.chunk_index == 0
    assert chunk.published_timestamp == 1797984000
    assert isinstance(chunk.published_timestamp, int)
    assert "LangChain Structured Output Guide" in chunk.text
    assert "Short body text." in chunk.text


def test_long_article_splits_into_overlapping_500_75_chunks():
    sentences = [
        f"Sentence {i:03d}: LangChain v1 create_agent works cleanly with FastAPI and ChromaDB."
        for i in range(30)
    ]
    long_text = " ".join(sentences)
    assert len(long_text) > 1200

    article = _make_article(full_text=long_text)
    chunks = chunk_article(article, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    assert len(chunks) >= 3
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert chunk.chunk_id == f"openai_news_001__chunk_{idx}"
        assert len(chunk.text) <= CHUNK_SIZE

    # Verify consecutive chunks share overlapping text
    for prev, curr in zip(chunks, chunks[1:]):
        tail_words = prev.text.split()[-4:]
        assert any(word in curr.text for word in tail_words)


def test_empty_body_falls_back_to_title_and_both_empty_returns_empty():
    title_only = _make_article(title="Only Title", full_text="   ")
    assert build_chunk_source_text(title_only) == "Only Title"
    chunks = chunk_article(title_only)
    assert len(chunks) == 1
    assert chunks[0].text == "Only Title"

    both_empty = _make_article(title="  ", full_text="")
    assert build_chunk_source_text(both_empty) == ""
    assert chunk_article(both_empty) == []


def test_invalid_chunk_parameters_raise_value_error():
    article = _make_article()
    with pytest.raises(ValueError):
        chunk_article(article, chunk_size=0)
    with pytest.raises(ValueError):
        chunk_article(article, chunk_size=100, chunk_overlap=-1)
    with pytest.raises(ValueError):
        chunk_article(article, chunk_size=100, chunk_overlap=100)


def test_chunk_articles_preserves_order_across_articles():
    a1 = _make_article(article_id="art_1", title="First", full_text="Body one.")
    a2 = _make_article(article_id="art_2", title="Second", full_text="Body two.")

    chunks = chunk_articles([a1, a2])
    assert [c.article_id for c in chunks] == ["art_1", "art_2"]
    assert [c.chunk_id for c in chunks] == ["art_1__chunk_0", "art_2__chunk_0"]
