"""Pydantic request and response schemas for the Firstlight FastAPI backend."""

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check status for API server, SQLite, ChromaDB, and user_profile.md."""

    status: Literal["ok", "degraded"]
    sqlite_ok: bool
    chroma_ok: bool
    profile_loaded: bool


class BriefRequest(BaseModel):
    """Optional request body for POST /brief."""

    auto_ingest: bool = True
    since_hours: int | None = Field(default=None, gt=0)
    usage_category: Literal["normal", "eval"] = "normal"


class ConfirmBriefingResponse(BaseModel):
    """Response returned by POST /brief/{briefing_id}/confirm."""

    briefing_id: str
    confirmed_at: int
    is_manual_override: bool
    cursor_advanced: bool
    last_confirmed_briefing_at: int | None = None


class AskRequest(BaseModel):
    """Request body for POST /ask."""

    question: str = Field(..., min_length=1)
    usage_category: Literal["normal", "eval"] = "normal"


class CategorySpend(BaseModel):
    """Aggregated token and USD spend for one usage category."""

    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float


class UsageResponse(BaseModel):
    """Monthly usage and budget allowance returned by GET /usage."""

    month: str
    month_start_timestamp: int
    normal: CategorySpend
    eval: CategorySpend
    combined_cost_usd: float
    monthly_budget_usd: float
    remaining_budget_usd: float
