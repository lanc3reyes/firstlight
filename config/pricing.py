"""Centralized token pricing assumptions (USD per 1M tokens) for spend estimation."""

MODEL_PRICING_PER_1M_USD: dict[str, dict[str, float]] = {
    # Verify against current provider pricing before heavy evaluation runs.
    "gemini-3.1-flash-lite": {
        "input": 0.25,
        "output": 1.50,
    },
}

DEFAULT_MODEL = "gemini-3.1-flash-lite"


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
