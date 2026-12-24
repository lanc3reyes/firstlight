"""Whitelisted Telegram long-polling thin client for Firstlight."""

import argparse
from collections.abc import Sequence
from typing import Any

import httpx
from telegram.constants import ParseMode
from telegram.ext import Application, CommandHandler, MessageHandler, filters

from bot.client import DailyAskLimiter, FirstlightAPIClient, FirstlightAPIError
from bot.formatter import (
    DEFAULT_SPLIT_LIMIT,
    format_ask_html,
    format_briefing_html,
    format_usage_html,
    split_telegram_message,
)
from config.settings import AppSettings, load_settings


class FirstlightTelegramBot:
    """Thin Telegram handler layer delegating all logic to the FastAPI backend."""

    def __init__(
        self,
        *,
        api_client: FirstlightAPIClient,
        allowed_user_id: int,
        ask_limiter: DailyAskLimiter | None = None,
        max_chars: int = DEFAULT_SPLIT_LIMIT,
    ) -> None:
        self.api_client = api_client
        self.allowed_user_id = int(allowed_user_id)
        self.ask_limiter = ask_limiter or DailyAskLimiter()
        self.max_chars = int(max_chars)

    def is_authorized(self, user_id: int | None) -> bool:
        """Return True iff user_id matches the whitelisted Telegram user ID."""
        return user_id is not None and int(user_id) == self.allowed_user_id

    async def _reject_if_unauthorized(self, update: Any) -> bool:
        user = getattr(update, "effective_user", None)
        user_id = getattr(user, "id", None)
        if self.is_authorized(user_id):
            return False

        message = getattr(update, "message", None)
        if message is not None:
            await message.reply_text("Unauthorized user.")
        return True

    async def handle_start(self, update: Any, context: Any) -> None:
        """Handle /start and /help commands."""
        del context
        if await self._reject_if_unauthorized(update):
            return
        message = getattr(update, "message", None)
        if message is None:
            return

        await message.reply_text(
            "Firstlight is ready.\n"
            "Commands:\n"
            "• /brief [hours] — Generate your personalized briefing\n"
            "• /usage — Show monthly token and USD spend\n"
            "• Plain text — Ask a follow-up question grounded in your local knowledge base"
        )

    async def handle_brief(self, update: Any, context: Any) -> None:
        """Handle /brief [since_hours], delivering chunks before confirming."""
        if await self._reject_if_unauthorized(update):
            return
        message = getattr(update, "message", None)
        if message is None:
            return

        since_hours: int | None = None
        args = getattr(context, "args", None) or []
        if args:
            try:
                since_hours = int(args[0])
                if since_hours <= 0:
                    raise ValueError("must be positive")
            except (TypeError, ValueError):
                await message.reply_text("Usage: /brief [positive_hours]")
                return

        try:
            briefing = await self.api_client.post_brief(
                auto_ingest=True,
                since_hours=since_hours,
            )
        except FirstlightAPIError as exc:
            if exc.status_code == 429:
                await message.reply_text(
                    "Monthly budget ceiling ($2.00) reached. Run /usage for details."
                )
            else:
                await message.reply_text(f"Briefing error ({exc.status_code}): {exc.detail}")
            return
        except httpx.HTTPError:
            await message.reply_text(
                "Could not reach the local Firstlight API server. Is FastAPI running?"
            )
            return

        rendered = format_briefing_html(briefing)
        chunks = split_telegram_message(rendered, max_chars=self.max_chars)
        if not chunks:
            chunks = ["No briefing content available."]

        try:
            for chunk in chunks:
                await message.reply_text(
                    chunk,
                    parse_mode=ParseMode.HTML,
                    disable_web_page_preview=True,
                )
        except Exception:
            try:
                await message.reply_text(
                    "Delivery was interrupted before all parts were sent. "
                    "Your briefing cursor was not advanced—please run /brief again."
                )
            except Exception:
                pass
            return

        briefing_id = str(briefing.get("briefing_id", "")).strip()
        if briefing_id:
            try:
                await self.api_client.confirm_brief(briefing_id)
            except Exception:
                await message.reply_text(
                    "Briefing delivered, but confirmation failed. "
                    "Your next /brief may repeat this window."
                )

    async def handle_ask(self, update: Any, context: Any) -> None:
        """Handle plain-text follow-up questions via POST /ask."""
        del context
        if await self._reject_if_unauthorized(update):
            return
        message = getattr(update, "message", None)
        if message is None:
            return

        question = (getattr(message, "text", None) or "").strip()
        if not question:
            return

        if not self.ask_limiter.can_ask():
            await message.reply_text(
                f"Daily follow-up limit reached ({self.ask_limiter.daily_limit}/day). "
                "Please try again tomorrow (PHT)."
            )
            return

        try:
            payload = await self.api_client.post_ask(question)
        except FirstlightAPIError as exc:
            if exc.status_code == 429:
                await message.reply_text(
                    "Monthly budget ceiling ($2.00) reached. Run /usage for details."
                )
            else:
                await message.reply_text(f"Follow-up error ({exc.status_code}): {exc.detail}")
            return
        except httpx.HTTPError:
            await message.reply_text(
                "Could not reach the local Firstlight API server. Is FastAPI running?"
            )
            return

        self.ask_limiter.record_ask()
        rendered = format_ask_html(payload)
        chunks = split_telegram_message(rendered, max_chars=self.max_chars)
        for chunk in chunks:
            await message.reply_text(
                chunk,
                parse_mode=ParseMode.HTML,
                disable_web_page_preview=True,
            )

    async def handle_usage(self, update: Any, context: Any) -> None:
        """Handle /usage command via GET /usage."""
        del context
        if await self._reject_if_unauthorized(update):
            return
        message = getattr(update, "message", None)
        if message is None:
            return

        try:
            payload = await self.api_client.get_usage()
        except FirstlightAPIError as exc:
            await message.reply_text(f"Usage error ({exc.status_code}): {exc.detail}")
            return
        except httpx.HTTPError:
            await message.reply_text(
                "Could not reach the local Firstlight API server. Is FastAPI running?"
            )
            return

        rendered = format_usage_html(payload)
        await message.reply_text(
            rendered,
            parse_mode=ParseMode.HTML,
            disable_web_page_preview=True,
        )


def build_application(settings: AppSettings | None = None) -> Application:
    """Build and configure the python-telegram-bot long-polling Application."""
    cfg = settings if settings is not None else load_settings()
    if not cfg.telegram_bot_token:
        raise ValueError("TELEGRAM_BOT_TOKEN is not configured")
    if cfg.telegram_allowed_user_id is None:
        raise ValueError("TELEGRAM_ALLOWED_USER_ID is not configured")

    api_client = FirstlightAPIClient(base_url=cfg.api_base_url)
    limiter = DailyAskLimiter(daily_limit=cfg.daily_ask_limit)
    bot = FirstlightTelegramBot(
        api_client=api_client,
        allowed_user_id=cfg.telegram_allowed_user_id,
        ask_limiter=limiter,
    )

    application = Application.builder().token(cfg.telegram_bot_token).build()
    application.add_handler(CommandHandler(["start", "help"], bot.handle_start))
    application.add_handler(CommandHandler("brief", bot.handle_brief))
    application.add_handler(CommandHandler("usage", bot.handle_usage))
    application.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, bot.handle_ask)
    )
    application.bot_data["firstlight_bot"] = bot
    return application


def main(argv: Sequence[str] | None = None) -> None:
    """Run the Firstlight Telegram bot using long-polling."""
    parser = argparse.ArgumentParser(description="Run Firstlight Telegram long-polling bot.")
    parser.add_argument(
        "--api-url",
        default=None,
        help="Optional FastAPI base URL override (defaults to API_BASE_URL).",
    )
    args = parser.parse_args(argv)

    cfg = load_settings()
    if args.api_url:
        cfg = cfg.model_copy(update={"api_base_url": args.api_url.rstrip("/")})

    application = build_application(cfg)
    application.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
