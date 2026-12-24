"""Async FastAPI HTTP client and daily /ask rate limiter for the Telegram bot."""

from collections.abc import Callable
from datetime import datetime
import time
from typing import Any

import httpx

from bot.formatter import PHT_TZ


class FirstlightAPIError(RuntimeError):
    """Raised when the FastAPI backend returns an HTTP 4xx/5xx error."""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = int(status_code)
        self.detail = detail
        super().__init__(f"API error {self.status_code}: {self.detail}")


class FirstlightAPIClient:
    """Thin async HTTP client communicating with the local Firstlight FastAPI server."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        *,
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout,
            transport=transport,
        )

    async def __aenter__(self) -> "FirstlightAPIClient":
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying httpx.AsyncClient."""
        await self._client.aclose()

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        response = await self._client.request(method, path, json=json_body)
        if response.status_code >= 400:
            detail = response.text
            try:
                payload = response.json()
                if isinstance(payload, dict) and "detail" in payload:
                    detail = str(payload["detail"])
            except Exception:
                pass
            raise FirstlightAPIError(response.status_code, detail)
        return dict(response.json())

    async def get_health(self) -> dict[str, Any]:
        """GET /health."""
        return await self._request("GET", "/health")

    async def post_ingest(self) -> dict[str, Any]:
        """POST /ingest."""
        return await self._request("POST", "/ingest")

    async def post_brief(
        self,
        *,
        auto_ingest: bool = True,
        since_hours: int | None = None,
    ) -> dict[str, Any]:
        """POST /brief."""
        payload: dict[str, Any] = {"auto_ingest": auto_ingest}
        if since_hours is not None:
            payload["since_hours"] = since_hours
        return await self._request("POST", "/brief", json_body=payload)

    async def confirm_brief(self, briefing_id: str) -> dict[str, Any]:
        """POST /brief/{briefing_id}/confirm."""
        return await self._request("POST", f"/brief/{briefing_id}/confirm")

    async def post_ask(self, question: str) -> dict[str, Any]:
        """POST /ask."""
        return await self._request("POST", "/ask", json_body={"question": question})

    async def get_usage(self) -> dict[str, Any]:
        """GET /usage."""
        return await self._request("GET", "/usage")


class DailyAskLimiter:
    """In-memory per-PHT-day rate limiter for plain-text /ask follow-ups."""

    def __init__(
        self,
        daily_limit: int = 5,
        *,
        now_timestamp_fn: Callable[[], int] | None = None,
    ) -> None:
        if daily_limit < 1:
            raise ValueError("daily_limit must be >= 1")
        self.daily_limit = int(daily_limit)
        self._now_fn = now_timestamp_fn or (lambda: int(time.time()))
        self._counts_by_pht_day: dict[str, int] = {}

    def _today_key(self) -> str:
        dt = datetime.fromtimestamp(self._now_fn(), tz=PHT_TZ)
        return dt.strftime("%Y-%m-%d")

    def current_count(self) -> int:
        """Return number of /ask calls recorded today (PHT)."""
        return self._counts_by_pht_day.get(self._today_key(), 0)

    def remaining(self) -> int:
        """Return remaining /ask calls allowed today (PHT)."""
        return max(0, self.daily_limit - self.current_count())

    def can_ask(self) -> bool:
        """Return True if another /ask call is allowed today."""
        return self.current_count() < self.daily_limit

    def record_ask(self) -> int:
        """Increment today's count and return the updated count."""
        key = self._today_key()
        updated = self._counts_by_pht_day.get(key, 0) + 1
        self._counts_by_pht_day[key] = updated
        return updated
