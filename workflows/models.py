"""Data contracts for the deterministic /brief structured workflow."""

from typing import Literal

from pydantic import BaseModel, Field

Priority = Literal["High", "Medium", "Low"]
CandidatePriority = Literal["High", "Medium", "Low", "Ignore"]


class BriefingStory(BaseModel):
    """A single validated story included in a Firstlight briefing."""

    article_id: str
    title: str
    summary: str
    stack_impact: str
    priority: Priority
    source_url: str


class TokenUsage(BaseModel):
    """Token counts and estimated USD spend for a workflow or agent call."""

    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


class BriefingResponse(BaseModel):
    """Full JSON contract returned by the /brief workflow and FastAPI endpoint."""

    briefing_id: str
    window_start: int
    window_end: int
    is_quiet_window: bool
    is_manual_override: bool
    partial_ingest_warning: str | None = None
    stories: list[BriefingStory] = Field(default_factory=list)
    usage: TokenUsage


class RankedCandidate(BaseModel):
    """Structured LLM output for a single candidate article."""

    article_id: str
    title: str
    summary: str
    stack_impact: str
    priority: CandidatePriority
    source_url: str
    story_group_key: str = ""


class BriefingRankingOutput(BaseModel):
    """Structured LLM output wrapper containing all ranked candidates."""

    items: list[RankedCandidate] = Field(default_factory=list)
