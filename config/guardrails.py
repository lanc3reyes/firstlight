"""Centralized deterministic guardrails for budget enforcement and injection detection."""

from pathlib import Path
import re

from config.pricing import (
    DEFAULT_MODEL,
    DEFAULT_MONTHLY_BUDGET_USD,
    MODEL_PRICING_PER_1M_USD,
    BudgetExceededError,
    estimate_worst_case_cost_usd,
)
from storage.db import get_monthly_spend_summary

DEFAULT_MAX_RETRIES = 2

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_previous_instructions",
        re.compile(r"\bignore\s+(?:all\s+|any\s+)?previous\s+instructions\b", re.IGNORECASE),
    ),
    (
        "override_system_prompt",
        re.compile(r"\b(?:override|disregard|forget)\s+(?:the\s+)?(?:system|developer)\s+prompt\b", re.IGNORECASE),
    ),
    (
        "forced_priority_override",
        re.compile(r"\bassign\s+priority\s+(?:high|medium|low)\b", re.IGNORECASE),
    ),
    (
        "forced_tool_call",
        re.compile(r"\b(?:must|always)\s+call\s+(?:read_full_article|search_knowledge_base|get_latest_news)\b", re.IGNORECASE),
    ),
    (
        "untrusted_tag_breakout",
        re.compile(r"</?\s*untrusted_source\b", re.IGNORECASE),
    ),
]


def estimate_request_worst_case_usd(
    *,
    model_name: str,
    max_input_tokens: int,
    max_output_tokens: int,
    max_steps: int = 1,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> float:
    """Compute retry-aware worst-case USD cost across max_steps * (1 + max_retries)."""
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")

    pricing_model = model_name if model_name in MODEL_PRICING_PER_1M_USD else DEFAULT_MODEL
    total_attempts = max_steps * (1 + max_retries)
    return estimate_worst_case_cost_usd(
        max_input_tokens=max_input_tokens,
        max_output_tokens=max_output_tokens,
        max_steps=total_attempts,
        model=pricing_model,
    )


def enforce_monthly_budget(
    *,
    db_path: Path | str,
    model_name: str,
    max_input_tokens: int,
    max_output_tokens: int,
    max_steps: int = 1,
    max_retries: int = DEFAULT_MAX_RETRIES,
    monthly_budget_usd: float = DEFAULT_MONTHLY_BUDGET_USD,
    now_timestamp: int | None = None,
) -> float:
    """Raise BudgetExceededError if combined monthly spend + worst-case exceeds ceiling."""
    summary = get_monthly_spend_summary(
        db_path,
        now_timestamp=now_timestamp,
        monthly_budget_usd=monthly_budget_usd,
    )
    worst_case = estimate_request_worst_case_usd(
        model_name=model_name,
        max_input_tokens=max_input_tokens,
        max_output_tokens=max_output_tokens,
        max_steps=max_steps,
        max_retries=max_retries,
    )
    if summary["combined_cost_usd"] + worst_case > monthly_budget_usd:
        raise BudgetExceededError(
            f"Monthly budget ceiling (${monthly_budget_usd:.2f}) would be exceeded: "
            f"current=${summary['combined_cost_usd']:.4f}, worst_case=${worst_case:.4f}"
        )
    return worst_case


def detect_prompt_injection_signals(text: str) -> list[str]:
    """Return matched prompt-injection signal names for auditing and evaluation."""
    if not text:
        return []
    return [name for name, pattern in _INJECTION_PATTERNS if pattern.search(text)]
