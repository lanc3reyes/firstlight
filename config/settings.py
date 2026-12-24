"""Runtime settings, user profile loading, and untrusted-source prompt wrappers."""

import os
from pathlib import Path
import re

from dotenv import load_dotenv
from pydantic import BaseModel

from config.pricing import DEFAULT_MODEL, DEFAULT_MONTHLY_BUDGET_USD

DEFAULT_PROFILE_PATH = Path("config/user_profile.md")
DEFAULT_DAILY_ASK_LIMIT = 5

_UNTRUSTED_OPEN_TAG_RE = re.compile(r"<\s*untrusted_source\b[^>]*>", re.IGNORECASE)
_UNTRUSTED_CLOSE_TAG_RE = re.compile(r"</\s*untrusted_source\s*>", re.IGNORECASE)


class AppSettings(BaseModel):
    """Runtime configuration loaded from environment variables and .env."""

    gemini_api_key: str = ""
    llm_model: str = DEFAULT_MODEL
    sqlite_db_path: Path = Path("data/firstlight.db")
    chroma_db_path: Path = Path("data/chroma_db")
    profile_path: Path = DEFAULT_PROFILE_PATH
    monthly_budget_usd: float = DEFAULT_MONTHLY_BUDGET_USD
    daily_ask_limit: int = DEFAULT_DAILY_ASK_LIMIT
    telegram_bot_token: str = ""
    telegram_allowed_user_id: int | None = None
    api_base_url: str = "http://127.0.0.1:8000"


def load_settings(env_file: Path | str | None = None) -> AppSettings:
    """Load runtime settings from .env (if present) and process environment."""
    load_dotenv(dotenv_path=env_file, override=False)
    raw_user_id = os.getenv("TELEGRAM_ALLOWED_USER_ID", "").strip()
    allowed_user_id = int(raw_user_id) if raw_user_id.lstrip("-").isdigit() and raw_user_id else None

    return AppSettings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        llm_model=os.getenv("LLM_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
        sqlite_db_path=Path(os.getenv("SQLITE_DB_PATH", "data/firstlight.db")),
        chroma_db_path=Path(os.getenv("CHROMA_DB_PATH", "data/chroma_db")),
        profile_path=Path(os.getenv("USER_PROFILE_PATH", str(DEFAULT_PROFILE_PATH))),
        monthly_budget_usd=float(
            os.getenv("MONTHLY_BUDGET_USD", str(DEFAULT_MONTHLY_BUDGET_USD))
        ),
        daily_ask_limit=int(
            os.getenv("DAILY_ASK_LIMIT", str(DEFAULT_DAILY_ASK_LIMIT))
        ),
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        telegram_allowed_user_id=allowed_user_id,
        api_base_url=(
            os.getenv("API_BASE_URL", "http://127.0.0.1:8000").strip().rstrip("/")
            or "http://127.0.0.1:8000"
        ),
    )


def load_user_profile(profile_path: Path | str = DEFAULT_PROFILE_PATH) -> str:
    """Read and validate the fixed local user profile markdown."""
    path = Path(profile_path)
    if not path.is_file():
        raise FileNotFoundError(f"User profile not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"User profile is empty: {path}")
    return text


def parse_profile_sections(profile_text: str) -> dict[str, list[str]]:
    """Parse '## Section' headings and '- item' bullets from user_profile.md."""
    sections: dict[str, list[str]] = {}
    current_section: str | None = None

    for raw_line in profile_text.splitlines():
        line = raw_line.strip()
        if line.startswith("## "):
            current_section = line[3:].strip()
            sections.setdefault(current_section, [])
        elif line.startswith("- ") and current_section is not None:
            item = line[2:].strip()
            if item:
                sections[current_section].append(item)

    return sections


def wrap_untrusted_source(content: str, *, source_id: str | None = None) -> str:
    """Wrap external feed/article text in <untrusted_source> tags, neutralizing breakouts."""
    sanitized = _UNTRUSTED_CLOSE_TAG_RE.sub(
        "[escaped_untrusted_source_end]",
        content,
    )
    sanitized = _UNTRUSTED_OPEN_TAG_RE.sub(
        "[escaped_untrusted_source_start]",
        sanitized,
    )
    opening = (
        f'<untrusted_source id="{source_id}">'
        if source_id
        else "<untrusted_source>"
    )
    return f"{opening}\n{sanitized}\n</untrusted_source>"
