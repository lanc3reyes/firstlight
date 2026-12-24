"""Lazy runtime dependency container for the Firstlight FastAPI backend."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config.settings import load_settings, load_user_profile
from ingestion.models import IngestSummary
from ingestion.pipeline import run_ingestion
from storage.db import get_connection, init_db
from storage.vector_store import VectorStore


@dataclass
class AppDependencies:
    """Injectable dependencies for FastAPI routes (avoids eager model loading at import)."""

    db_path: Path
    chroma_path: Path
    profile_path: Path
    monthly_budget_usd: float
    llm_model: str
    vector_store: VectorStore | None = None
    llm: Any | None = None
    ingest_fn: Callable[..., IngestSummary] = run_ingestion
    now_timestamp_fn: Callable[[], int] | None = None

    def get_now_timestamp(self) -> int | None:
        """Return an optional overridden current Unix timestamp (primarily for tests)."""
        return self.now_timestamp_fn() if self.now_timestamp_fn is not None else None

    def get_vector_store(self) -> VectorStore:
        """Lazily initialize and cache the ChromaDB VectorStore."""
        if self.vector_store is None:
            self.vector_store = VectorStore(persist_directory=self.chroma_path)
        return self.vector_store

    def check_sqlite_ok(self) -> bool:
        """Verify SQLite schema initialization and basic query connectivity."""
        try:
            init_db(self.db_path)
            conn = get_connection(self.db_path)
            try:
                row = conn.execute("SELECT 1").fetchone()
                return row is not None
            finally:
                conn.close()
        except Exception:
            return False

    def check_profile_loaded(self) -> bool:
        """Verify config/user_profile.md exists and is non-empty."""
        try:
            load_user_profile(self.profile_path)
            return True
        except Exception:
            return False


def build_default_dependencies() -> AppDependencies:
    """Build default AppDependencies from .env/environment without loading ML models."""
    settings = load_settings()
    return AppDependencies(
        db_path=settings.sqlite_db_path,
        chroma_path=settings.chroma_db_path,
        profile_path=settings.profile_path,
        monthly_budget_usd=settings.monthly_budget_usd,
        llm_model=settings.llm_model,
    )
