"""Telegram HTML formatting, PHT timestamps, and <4,096-character blank-line splitter."""

from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
import html
from typing import Any

TELEGRAM_MAX_CHARS = 4096
DEFAULT_SPLIT_LIMIT = 3900
PHT_TZ = timezone(timedelta(hours=8))


def escape_html(text: str) -> str:
    """Escape dynamic text for safe Telegram HTML rendering."""
    return html.escape(text, quote=True)


def format_pht_timestamp(unix_ts: int) -> str:
    """Format a Unix timestamp in Philippine Time (UTC+8)."""
    dt = datetime.fromtimestamp(int(unix_ts), tz=PHT_TZ)
    hour_12 = dt.strftime("%I").lstrip("0") or "12"
    return f"{dt.strftime('%B')} {dt.day}, {dt.year} · {hour_12}:{dt.strftime('%M %p')} PHT"


def _split_oversized_block(block: str, max_chars: int) -> list[str]:
    """Split a single paragraph exceeding max_chars on newlines, spaces, or hard slices."""
    if len(block) <= max_chars:
        return [block]

    chunks: list[str] = []
    remaining = block
    while len(remaining) > max_chars:
        window = remaining[:max_chars]
        split_at = window.rfind("\n")
        if split_at <= 0:
            split_at = window.rfind(" ")
        if split_at <= 0:
            split_at = max_chars

        piece = remaining[:split_at].rstrip()
        if not piece:
            piece = remaining[:max_chars]
            split_at = max_chars
        chunks.append(piece)
        remaining = remaining[split_at:].lstrip()

    if remaining:
        chunks.append(remaining)
    return chunks


def split_telegram_message(
    text: str,
    *,
    max_chars: int = DEFAULT_SPLIT_LIMIT,
) -> list[str]:
    """Split a message cleanly on blank lines so every chunk fits within max_chars."""
    if max_chars <= 0 or max_chars > TELEGRAM_MAX_CHARS:
        raise ValueError(f"max_chars must be between 1 and {TELEGRAM_MAX_CHARS}")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_oversized_block(paragraph, max_chars))
            continue

        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = paragraph

    if current:
        chunks.append(current)

    return chunks


def format_briefing_html(briefing: Mapping[str, Any]) -> str:
    """Format a /brief JSON payload into Telegram HTML with PHT timestamp."""
    window_end = int(briefing.get("window_end", 0))
    pht_str = format_pht_timestamp(window_end)
    lines = [
        "<b>Firstlight | Morning Briefing</b>",
        escape_html(pht_str),
    ]

    warning = briefing.get("partial_ingest_warning")
    if warning:
        lines.append("")
        lines.append(f"<i>Note: {escape_html(str(warning))}</i>")

    stories = briefing.get("stories") or []
    is_quiet = bool(briefing.get("is_quiet_window"))

    if is_quiet:
        lines.append("")
        lines.append("<i>Quiet window: no relevant updates matched your profile.</i>")
        return "\n".join(lines)

    if not stories:
        lines.append("")
        lines.append(
            "<i>No qualifying stories were returned (see feed note above).</i>"
        )
        return "\n".join(lines)

    lines.append(
        f"<i>{len(stories)} relevant update(s)</i>"
    )

    for idx, story in enumerate(stories, start=1):
        title = escape_html(str(story.get("title", "Untitled")))
        summary = escape_html(str(story.get("summary", "")))
        priority = escape_html(str(story.get("priority", "Medium")))
        stack_impact = escape_html(str(story.get("stack_impact", "")))
        source_url = escape_html(str(story.get("source_url", "")))

        lines.append("")
        lines.append(f"<b>{idx}. {title}</b>")
        if summary:
            lines.append(summary)
        lines.append(f"• <b>Priority:</b> {priority}")
        lines.append(f"• <b>Stack Impact:</b> {stack_impact}")
        lines.append(f'• <b>Source:</b> <a href="{source_url}">Official link</a>')

    return "\n".join(lines)


def format_ask_html(payload: Mapping[str, Any]) -> str:
    """Format a /ask JSON payload into Telegram HTML with clickable citations."""
    answer = escape_html(str(payload.get("answer", "")).strip())
    lines = [answer or "<i>No answer returned.</i>"]

    citations = payload.get("citations") or []
    if citations:
        lines.append("")
        lines.append("<b>Sources</b>")
        for idx, cit in enumerate(citations, start=1):
            title = escape_html(str(cit.get("title", cit.get("article_id", "Source"))))
            url = escape_html(str(cit.get("source_url", "")))
            if url:
                lines.append(f'{idx}. <a href="{url}">{title}</a>')
            else:
                lines.append(f"{idx}. {title}")

    return "\n".join(lines)


def format_usage_html(payload: Mapping[str, Any]) -> str:
    """Format a GET /usage JSON payload into Telegram HTML."""
    month = escape_html(str(payload.get("month", "")))
    normal = payload.get("normal") or {}
    eval_usage = payload.get("eval") or {}
    combined = float(payload.get("combined_cost_usd", 0.0))
    budget = float(payload.get("monthly_budget_usd", 2.0))
    remaining = float(payload.get("remaining_budget_usd", 0.0))

    lines = [
        f"<b>Firstlight | Usage ({month})</b>",
        "",
        (
            f"• <b>Normal:</b> {int(normal.get('input_tokens', 0)):,} in / "
            f"{int(normal.get('output_tokens', 0)):,} out "
            f"(${float(normal.get('estimated_cost_usd', 0.0)):.4f})"
        ),
        (
            f"• <b>Eval:</b> {int(eval_usage.get('input_tokens', 0)):,} in / "
            f"{int(eval_usage.get('output_tokens', 0)):,} out "
            f"(${float(eval_usage.get('estimated_cost_usd', 0.0)):.4f})"
        ),
        "",
        f"<b>Combined Spend:</b> ${combined:.4f} / ${budget:.2f}",
        f"<b>Remaining Allowance:</b> ${remaining:.4f}",
    ]
    return "\n".join(lines)
