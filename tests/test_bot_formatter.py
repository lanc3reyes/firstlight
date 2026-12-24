import pytest

from bot.formatter import (
    TELEGRAM_MAX_CHARS,
    escape_html,
    format_ask_html,
    format_briefing_html,
    format_pht_timestamp,
    format_usage_html,
    split_telegram_message,
)


def test_escape_html_and_pht_timestamp():
    escaped = escape_html('<script>alert("x")</script> & more')
    assert "<script>" not in escaped
    assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt; &amp; more" == escaped

    # 2026-12-18 00:00:00 UTC == 2026-12-18 08:00 AM PHT
    ts_utc = 1797552000
    assert format_pht_timestamp(ts_utc) == "December 18, 2026 · 8:00 AM PHT"


def test_split_telegram_message_splits_on_blank_lines_and_respects_limit():
    p1 = "Paragraph one. " * 15
    p2 = "Paragraph two. " * 15
    p3 = "Paragraph three. " * 15
    combined = f"{p1.strip()}\n\n{p2.strip()}\n\n{p3.strip()}"

    chunks = split_telegram_message(combined, max_chars=300)
    assert len(chunks) == 3
    for chunk in chunks:
        assert len(chunk) <= 300
        assert len(chunk) <= TELEGRAM_MAX_CHARS

    # Oversized single paragraph without blank lines still splits safely under max_chars
    giant = "word " * 250
    giant_chunks = split_telegram_message(giant, max_chars=200)
    assert len(giant_chunks) >= 5
    assert all(len(c) <= 200 for c in giant_chunks)

    assert split_telegram_message("   ") == []
    with pytest.raises(ValueError):
        split_telegram_message("hi", max_chars=TELEGRAM_MAX_CHARS + 1)


def test_format_briefing_html_escapes_dynamic_text_and_handles_modes():
    briefing = {
        "briefing_id": "brief_1",
        "window_end": 1797552000,
        "is_quiet_window": False,
        "partial_ingest_warning": "OpenAI News <timeout> & retry",
        "stories": [
            {
                "article_id": "art_1",
                "title": "LangChain <v1.7> & Agents",
                "summary": "Adds <b>new</b> validation.",
                "priority": "High",
                "stack_impact": "Check your <agent> setup.",
                "source_url": "https://example.com/a?x=1&y=2",
            }
        ],
    }
    rendered = format_briefing_html(briefing)
    assert "<b>Firstlight | Morning Briefing</b>" in rendered
    assert "December 18, 2026 · 8:00 AM PHT" in rendered
    assert "OpenAI News &lt;timeout&gt; &amp; retry" in rendered
    assert "<b>1. LangChain &lt;v1.7&gt; &amp; Agents</b>" in rendered
    assert "Adds &lt;b&gt;new&lt;/b&gt; validation." in rendered
    assert '<a href="https://example.com/a?x=1&amp;y=2">Official link</a>' in rendered

    quiet_rendered = format_briefing_html(
        {"window_end": 1797552000, "is_quiet_window": True, "stories": []}
    )
    assert "Quiet window" in quiet_rendered


def test_format_ask_and_usage_html():
    ask_html = format_ask_html(
        {
            "answer": "Use FastAPI <0.169> & Pydantic.",
            "citations": [
                {
                    "article_id": "fa_1",
                    "title": "FastAPI 0.169.0",
                    "source_url": "https://example.com/fa",
                }
            ],
        }
    )
    assert "Use FastAPI &lt;0.169&gt; &amp; Pydantic." in ask_html
    assert '<a href="https://example.com/fa">FastAPI 0.169.0</a>' in ask_html

    usage_html = format_usage_html(
        {
            "month": "2026-12",
            "normal": {"input_tokens": 1200, "output_tokens": 300, "estimated_cost_usd": 0.00075},
            "eval": {"input_tokens": 500, "output_tokens": 100, "estimated_cost_usd": 0.000275},
            "combined_cost_usd": 0.001025,
            "monthly_budget_usd": 2.0,
            "remaining_budget_usd": 1.998975,
        }
    )
    assert "2026-12" in usage_html
    assert "1,200 in / 300 out" in usage_html
    assert "$2.00" in usage_html
