"""Centralized token pricing assumptions (USD per 1M tokens) for spend estimation."""

MODEL_PRICING_PER_1M_USD: dict[str, dict[str, float]] = {
    # Verify against current provider pricing before heavy evaluation runs.
    "gemini-3.1-flash-lite": {
        "input": 0.25,
        "output": 1.50,
    },
}

DEFAULT_MODEL = "gemini-3.1-flash-lite"
DEFAULT_MONTHLY_BUDGET_USD = 2.00


class BudgetExceededError(RuntimeError):
    """Raised when a planned LLM call would exceed the monthly USD ceiling."""


def estimate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    model: str = DEFAULT_MODEL,
) -> float:
    """Estimate USD expenditure from recorded or worst-case token counts."""
    if model not in MODEL_PRICING_PER_1M_USD:
        raise ValueError(f"Unknown model pricing configuration: {model}")

    rates = MODEL_PRICING_PER_1M_USD[model]
    input_cost = (input_tokens / 1_000_000) * rates["input"]
    output_cost = (output_tokens / 1_000_000) * rates["output"]
    return round(input_cost + output_cost, 6)


def estimate_worst_case_cost_usd(
    max_input_tokens: int,
    max_output_tokens: int,
    *,
    max_steps: int = 1,
    model: str = DEFAULT_MODEL,
) -> float:
    """Estimate worst-case USD spend across max_steps for pre-call budget checks."""
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")
    if max_input_tokens < 0 or max_output_tokens < 0:
        raise ValueError("Token limits must be non-negative")

    return estimate_cost_usd(
        input_tokens=max_input_tokens * max_steps,
        output_tokens=max_output_tokens * max_steps,
        model=model,
    )
