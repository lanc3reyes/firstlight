"""Async FastAPI JSON backend for Firstlight."""

import asyncio

from fastapi import FastAPI

from api.dependencies import AppDependencies, build_default_dependencies
from api.schemas import HealthResponse, UsageResponse
from ingestion.models import IngestSummary
from storage.db import get_monthly_spend_summary, init_db


def create_app(deps: AppDependencies | None = None) -> FastAPI:
    """Create and configure the Firstlight FastAPI application."""
    app = FastAPI(
        title="Firstlight API",
        version="0.1.0",
        description="Personal AI Engineering Briefing Assistant JSON API",
    )
    active_deps = deps if deps is not None else build_default_dependencies()
    app.state.deps = active_deps

    def _get_deps() -> AppDependencies:
        return app.state.deps

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        """Check API server, SQLite, ChromaDB, and user_profile.md."""
        d = _get_deps()

        def _check() -> HealthResponse:
            sqlite_ok = d.check_sqlite_ok()
            try:
                chroma_ok = d.get_vector_store().health_check()
            except Exception:
                chroma_ok = False
            profile_loaded = d.check_profile_loaded()
            status = "ok" if (sqlite_ok and chroma_ok and profile_loaded) else "degraded"
            return HealthResponse(
                status=status,
                sqlite_ok=sqlite_ok,
                chroma_ok=chroma_ok,
                profile_loaded=profile_loaded,
            )

        return await asyncio.to_thread(_check)

    @app.post("/ingest", response_model=IngestSummary)
    async def ingest() -> IngestSummary:
        """Run feed ingestion across the 4 core feeds and index new chunks."""
        d = _get_deps()

        def _run() -> IngestSummary:
            store = d.get_vector_store()
            return d.ingest_fn(
                db_path=d.db_path,
                vector_store=store,
                now_timestamp=d.get_now_timestamp(),
            )

        return await asyncio.to_thread(_run)

    @app.get("/usage", response_model=UsageResponse)
    async def usage() -> UsageResponse:
        """Return monthly token/USD spend split by normal vs eval against $2.00 ceiling."""
        d = _get_deps()

        def _read() -> UsageResponse:
            init_db(d.db_path)
            summary = get_monthly_spend_summary(
                db_path=d.db_path,
                now_timestamp=d.get_now_timestamp(),
                monthly_budget_usd=d.monthly_budget_usd,
            )
            return UsageResponse(**summary)

        return await asyncio.to_thread(_read)

    return app


app = create_app()
