"""Data contracts and core feed definitions for the Firstlight ingestion pipeline."""

from typing import Literal

from pydantic import BaseModel, Field

SourceType = Literal["ai_blog", "github_release"]


class FeedSource(BaseModel):
    """Configuration for a single RSS or Atom feed source."""

    name: str
    slug: str
    url: str
    source_type: SourceType


class Article(BaseModel):
    """Normalized representation of an ingested blog post or release note."""

    article_id: str
    title: str
    source: str
    source_type: SourceType
    url: str
    published_timestamp: int
    content_hash: str
    full_text: str = ""


class ArticleChunk(BaseModel):
    """A 500-character overlapping chunk of an article ready for vector indexing."""

    chunk_id: str
    article_id: str
    chunk_index: int
    text: str
    title: str
    source: str
    source_type: SourceType
    url: str
    published_timestamp: int


class IngestSummary(BaseModel):
    """Summary counts and errors returned by an ingestion run."""

    added_count: int = 0
    skipped_count: int = 0
    filtered_count: int = 0
    feed_errors: list[str] = Field(default_factory=list)


CORE_FEEDS: list[FeedSource] = [
    FeedSource(
        name="OpenAI News",
        slug="openai_news",
        url="https://openai.com/news/rss.xml",
        source_type="ai_blog",
    ),
    FeedSource(
        name="Google DeepMind Blog",
        slug="deepmind_blog",
        url="https://deepmind.google/blog/rss.xml",
        source_type="ai_blog",
    ),
    FeedSource(
        name="LangChain Releases",
        slug="langchain_releases",
        url="https://github.com/langchain-ai/langchain/releases.atom",
        source_type="github_release",
    ),
    FeedSource(
        name="FastAPI Releases",
        slug="fastapi_releases",
        url="https://github.com/fastapi/fastapi/releases.atom",
        source_type="github_release",
    ),
]
