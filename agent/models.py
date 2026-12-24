"""Data contracts for the /ask follow-up agent."""

from pydantic import BaseModel, Field

from workflows.models import TokenUsage


class Citation(BaseModel):
    """A validated local article citation referenced by /ask."""

    article_id: str
    title: str
    source_url: str


class AskResponse(BaseModel):
    """JSON response contract returned by /ask."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    usage: TokenUsage
