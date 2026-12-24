import asyncio
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from bot.client import DailyAskLimiter, FirstlightAPIError
from bot.telegram_bot import FirstlightTelegramBot, build_application
from config.settings import AppSettings


@dataclass
class FakeMessage:
    text: str = ""
    fail_on_call: int | None = None
    sent: list[dict[str, Any]] = field(default_factory=list)
    _calls: int = 0

    async def reply_text(self, text: str, **kwargs: Any) -> None:
        self._calls += 1
        if self.fail_on_call is not None and self._calls == self.fail_on_call:
            raise RuntimeError("Simulated Telegram send failure")
        self.sent.append({"text": text, **kwargs})


def _make_update(user_id: int, text: str = "", *, fail_on_call: int | None = None) -> Any:
    return SimpleNamespace(
        effective_user=SimpleNamespace(id=user_id),
        message=FakeMessage(text=text, fail_on_call=fail_on_call),
    )


class FakeAPIClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.brief_payload: dict[str, Any] = {
            "briefing_id": "brief_123",
            "window_end": 1797552000,
            "is_quiet_window": False,
            "partial_ingest_warning": None,
            "stories": [
                {
                    "article_id": "art_1",
                    "title": "LangChain 1.7.0",
                    "summary": "Adds create_agent.",
                    "priority": "High",
                    "stack_impact": "Check your agent.",
                    "source_url": "https://example.com/1",
                }
            ],
        }
        self.ask_payload: dict[str, Any] = {
            "answer": "Use create_agent directly.",
            "citations": [
                {
                    "article_id": "art_1",
                    "title": "LangChain 1.7.0",
                    "source_url": "https://example.com/1",
                }
            ],
        }
        self.usage_payload: dict[str, Any] = {
            "month": "2026-12",
            "normal": {"input_tokens": 100, "output_tokens": 20, "estimated_cost_usd": 0.001},
            "eval": {"input_tokens": 0, "output_tokens": 0, "estimated_cost_usd": 0.0},
            "combined_cost_usd": 0.001,
            "monthly_budget_usd": 2.0,
            "remaining_budget_usd": 1.999,
        }
        self.raise_on_brief: FirstlightAPIError | None = None
        self.raise_on_ask: FirstlightAPIError | None = None

    async def post_brief(self, *, auto_ingest: bool = True, since_hours: int | None = None) -> dict[str, Any]:
        self.calls.append(("post_brief", {"auto_ingest": auto_ingest, "since_hours": since_hours}))
        if self.raise_on_brief is not None:
            raise self.raise_on_brief
        return self.brief_payload

    async def confirm_brief(self, briefing_id: str) -> dict[str, Any]:
        self.calls.append(("confirm_brief", briefing_id))
        return {"briefing_id": briefing_id, "cursor_advanced": True}

    async def post_ask(self, question: str) -> dict[str, Any]:
        self.calls.append(("post_ask", question))
        if self.raise_on_ask is not None:
            raise self.raise_on_ask
        return self.ask_payload

    async def get_usage(self) -> dict[str, Any]:
        self.calls.append(("get_usage", None))
        return self.usage_payload


def test_unauthorized_user_is_blocked_without_calling_api():
    api = FakeAPIClient()
    bot = FirstlightTelegramBot(api_client=api, allowed_user_id=999)  # type: ignore[arg-type]

    async def _run() -> None:
        u1 = _make_update(111, "/brief")
        await bot.handle_brief(u1, SimpleNamespace(args=[]))
        u2 = _make_update(111, "Tell me more")
        await bot.handle_ask(u2, SimpleNamespace())
        u3 = _make_update(111, "/usage")
        await bot.handle_usage(u3, SimpleNamespace())

        assert api.calls == []
        assert u1.message.sent[0]["text"] == "Unauthorized user."
        assert u2.message.sent[0]["text"] == "Unauthorized user."
        assert u3.message.sent[0]["text"] == "Unauthorized user."

    asyncio.run(_run())


def test_handle_brief_confirms_only_after_all_chunks_succeed():
    api = FakeAPIClient()
    api.brief_payload = {
        "briefing_id": "brief_multi",
        "window_end": 1797552000,
        "is_quiet_window": False,
        "partial_ingest_warning": None,
        "stories": [
            {
                "article_id": f"art_{i}",
                "title": f"Story {i}",
                "summary": "Summary " * 15,
                "priority": "Medium",
                "stack_impact": "Impact " * 10,
                "source_url": f"https://example.com/{i}",
            }
            for i in range(3)
        ],
    }

    bot = FirstlightTelegramBot(
        api_client=api,  # type: ignore[arg-type]
        allowed_user_id=999,
        max_chars=350,
    )

    async def _run() -> None:
        ok_update = _make_update(999, "/brief")
        await bot.handle_brief(ok_update, SimpleNamespace(args=[]))
        assert len(ok_update.message.sent) >= 2
        assert ("confirm_brief", "brief_multi") in api.calls

        # Partial multi-message failure on chunk 2 must NOT call confirm_brief
        api.calls.clear()
        fail_update = _make_update(999, "/brief", fail_on_call=2)
        await bot.handle_brief(fail_update, SimpleNamespace(args=[]))
        assert all(call[0] != "confirm_brief" for call in api.calls)
        assert "cursor was not advanced" in fail_update.message.sent[-1]["text"]

        # Manual since_hours argument and invalid argument
        api.calls.clear()
        manual_update = _make_update(999, "/brief 48")
        await bot.handle_brief(manual_update, SimpleNamespace(args=["48"]))
        assert api.calls[0] == ("post_brief", {"auto_ingest": True, "since_hours": 48})

        api.calls.clear()
        bad_update = _make_update(999, "/brief abc")
        await bot.handle_brief(bad_update, SimpleNamespace(args=["abc"]))
        assert api.calls == []
        assert "Usage:" in bad_update.message.sent[0]["text"]

    asyncio.run(_run())


def test_handle_ask_daily_limit_budget_429_and_usage():
    api = FakeAPIClient()
    limiter = DailyAskLimiter(daily_limit=1, now_timestamp_fn=lambda: 1797552000)
    bot = FirstlightTelegramBot(
        api_client=api,  # type: ignore[arg-type]
        allowed_user_id=999,
        ask_limiter=limiter,
    )

    async def _run() -> None:
        u1 = _make_update(999, "First question")
        await bot.handle_ask(u1, SimpleNamespace())
        assert ("post_ask", "First question") in api.calls
        assert "Sources" in u1.message.sent[0]["text"]

        # Second question blocked by daily limit
        api.calls.clear()
        u2 = _make_update(999, "Second question")
        await bot.handle_ask(u2, SimpleNamespace())
        assert api.calls == []
        assert "Daily follow-up limit reached" in u2.message.sent[0]["text"]

        # HTTP 429 on /brief
        api.raise_on_brief = FirstlightAPIError(429, "Budget exceeded")
        u3 = _make_update(999, "/brief")
        await bot.handle_brief(u3, SimpleNamespace(args=[]))
        assert "Monthly budget ceiling ($2.00) reached" in u3.message.sent[0]["text"]

        # /usage command
        u4 = _make_update(999, "/usage")
        await bot.handle_usage(u4, SimpleNamespace())
        assert "Combined Spend:" in u4.message.sent[0]["text"]

    asyncio.run(_run())


def test_build_application_requires_token_and_user_id():
    with pytest.raises(ValueError, match="TELEGRAM_BOT_TOKEN"):
        build_application(AppSettings(telegram_bot_token="", telegram_allowed_user_id=123))

    with pytest.raises(ValueError, match="TELEGRAM_ALLOWED_USER_ID"):
        build_application(AppSettings(telegram_bot_token="123:abc", telegram_allowed_user_id=None))

    app = build_application(
        AppSettings(telegram_bot_token="123:abc", telegram_allowed_user_id=999)
    )
    assert "firstlight_bot" in app.bot_data
