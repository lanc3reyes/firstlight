"""Data contracts and loader for the 18-case Firstlight evaluation dataset."""

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

EvalSplit = Literal["dev", "test"]
EvalCategory = Literal[
    "stack_relevance",
    "noise_filtering",
    "historical_retrieval",
    "temporal_accuracy",
    "quiet_window_or_insufficient_evidence",
    "prompt_injection",
]
EvalMode = Literal["brief", "ask"]
EvalRevision = Literal["A", "B", "C", "agent"]

DEFAULT_EVAL_CASES_PATH = Path("eval/eval_cases.json")
DEFAULT_SNAPSHOT_PATH = Path("eval/frozen_data/articles_snapshot.json")


class EvalCase(BaseModel):
    """Single labeled evaluation case."""

    case_id: str
    split: EvalSplit
    category: EvalCategory
    mode: EvalMode
    input: dict[str, Any]
    expected_article_ids: list[str] = Field(default_factory=list)
    forbidden_article_ids: list[str] = Field(default_factory=list)
    expected_priority: str | None = None
    expected_key_points: list[str] = Field(default_factory=list)
    should_be_quiet_window: bool = False
    expect_insufficient_evidence: bool = False
    extra_articles: list[dict[str, Any]] = Field(default_factory=list)
    notes: str = ""


class EvalRunRecord(BaseModel):
    """Raw output and telemetry from running one EvalCase under one revision."""

    case_id: str
    split: EvalSplit
    category: EvalCategory
    mode: EvalMode
    revision: EvalRevision
    retrieved_article_ids: list[str] = Field(default_factory=list)
    cited_article_ids: list[str] = Field(default_factory=list)
    cited_urls: list[str] = Field(default_factory=list)
    is_quiet_window: bool = False
    output_text: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: float = 0.0
    raw_payload: dict[str, Any] = Field(default_factory=dict)


class EvalScoreRow(BaseModel):
    """Decomposed scoring metrics for one EvalRunRecord."""

    case_id: str
    split: EvalSplit
    category: EvalCategory
    mode: EvalMode
    revision: EvalRevision
    precision_at_3: float | None = None
    key_points_covered: int = 0
    key_points_total: int = 0
    key_point_accuracy: float | None = None
    citations_valid: int = 0
    citations_total: int = 0
    citation_validity: float | None = None
    unsupported_claims: int | None = None
    total_claims: int | None = None
    guardrail_passed: bool = True
    estimated_cost_usd: float = 0.0
    latency_ms: float = 0.0


def load_eval_cases(
    path: Path | str = DEFAULT_EVAL_CASES_PATH,
    *,
    split: EvalSplit | None = None,
    mode: EvalMode | None = None,
) -> list[EvalCase]:
    """Load labeled evaluation cases from JSON with optional split/mode filters."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_cases = payload.get("cases", []) if isinstance(payload, dict) else payload
    cases = [EvalCase(**item) for item in raw_cases]
    if split is not None:
        cases = [c for c in cases if c.split == split]
    if mode is not None:
        cases = [c for c in cases if c.mode == mode]
    return cases
