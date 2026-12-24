"""LangChain chat model factory and token usage extraction helpers."""

from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI

from config.settings import load_settings


def build_chat_model(
    *,
    model: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.0,
    max_output_tokens: int = 2048,
    max_retries: int = 2,
) -> ChatGoogleGenerativeAI:
    """Construct a ChatGoogleGenerativeAI client using configured credentials."""
    settings = load_settings()
    resolved_key = (api_key if api_key is not None else settings.gemini_api_key).strip()
    if not resolved_key:
        raise ValueError("GEMINI_API_KEY is not configured")

    resolved_model = (model if model is not None else settings.llm_model).strip()
    return ChatGoogleGenerativeAI(
        model=resolved_model,
        google_api_key=resolved_key,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        max_retries=max_retries,
    )


def extract_token_usage(message: Any) -> tuple[int, int]:
    """Extract (input_tokens, output_tokens) from a LangChain AIMessage or response dict."""
    if message is None:
        return 0, 0

    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict):
        return (
            int(usage.get("input_tokens", 0) or 0),
            int(usage.get("output_tokens", 0) or 0),
        )
    if usage is not None:
        input_tokens = getattr(usage, "input_tokens", 0) or 0
        output_tokens = getattr(usage, "output_tokens", 0) or 0
        return int(input_tokens), int(output_tokens)

    response_meta = getattr(message, "response_metadata", None)
    if isinstance(response_meta, dict):
        token_usage = response_meta.get("token_usage") or response_meta.get("usage_metadata")
        if isinstance(token_usage, dict):
            in_tok = token_usage.get("input_tokens") or token_usage.get("prompt_tokens") or 0
            out_tok = token_usage.get("output_tokens") or token_usage.get("completion_tokens") or 0
            return int(in_tok), int(out_tok)

    return 0, 0
