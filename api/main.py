"""Async FastAPI JSON backend for Firstlight."""

import asyncio

from fastapi import Body, FastAPI, HTTPException

from agent.followup import run_ask_agent
from agent.models import AskResponse
from api.dependencies import AppDependencies, build_default_dependencies
from api.schemas import (
    AskRequest,
    BriefRequest,
    ConfirmBriefingResponse,
    HealthResponse,
    UsageResponse,
)
from config.pricing import BudgetExceededError
from ingestion.models import IngestSummary
from storage.db import confirm_briefing, get_monthly_spend_summary, init_db
from workflows.briefing import run_briefing_workflow
from workflows.models import BriefingResponse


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

    @app.post("/brief", response_model=BriefingResponse)
    async def brief(
        body: BriefRequest | None = Body(default=None),
    ) -> BriefingResponse:
        """Run the deterministic 7-step /brief workflow and return JSON."""
        d = _get_deps()
        req = body if body is not None else BriefRequest()

        def _run() -> BriefingResponse:
            store = d.get_vector_store()
            return run_briefing_workflow(
                auto_ingest=req.auto_ingest,
                since_hours=req.since_hours,
                db_path=d.db_path,
                chroma_path=d.chroma_path,
                vector_store=store,
                profile_path=d.profile_path,
                llm=d.llm,
                model_name=d.llm_model,
                usage_category=req.usage_category,
                monthly_budget_usd=d.monthly_budget_usd,
                now_timestamp=d.get_now_timestamp(),
                ingest_fn=d.ingest_fn,
            )

        try:
            return await asyncio.to_thread(_run)
        except BudgetExceededError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/brief/{briefing_id}/confirm", response_model=ConfirmBriefingResponse)
    async def confirm(briefing_id: str) -> ConfirmBriefingResponse:
        """Confirm briefing delivery and advance cursor unless manual override."""
        d = _get_deps()

        def _confirm() -> ConfirmBriefingResponse:
            init_db(d.db_path)
            result = confirm_briefing(
                briefing_id,
                db_path=d.db_path,
                confirmed_at=d.get_now_timestamp(),
            )
            return ConfirmBriefingResponse(**result)

        try:
            return await asyncio.to_thread(_confirm)
        except KeyError as exc:
            raise HTTPException(
                status_code=404, detail=f"Briefing not found: {briefing_id}"
            ) from exc

    @app.post("/ask", response_model=AskResponse)
    async def ask(body: AskRequest) -> AskResponse:
        """Run the LangChain v1 /ask follow-up agent and return JSON with citations."""
        d = _get_deps()

        def _run() -> AskResponse:
            store = d.get_vector_store()
            return run_ask_agent(
                body.question,
                db_path=d.db_path,
                chroma_path=d.chroma_path,
                vector_store=store,
                profile_path=d.profile_path,
                llm=d.llm,
                model_name=d.llm_model,
                usage_category=body.usage_category,
                monthly_budget_usd=d.monthly_budget_usd,
                now_timestamp=d.get_now_timestamp(),
            )

        try:
            return await asyncio.to_thread(_run)
        except BudgetExceededError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()
