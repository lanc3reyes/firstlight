from pathlib import Path

from pydantic import ValidationError
import pytest

from api.dependencies import AppDependencies, build_default_dependencies
from api.schemas import AskRequest, BriefRequest
from storage.vector_store import VectorStore
from tests.test_vector_store import HashEmbeddingFunction


def test_request_schema_validation():
    default_brief = BriefRequest()
    assert default_brief.auto_ingest is True
    assert default_brief.since_hours is None

    with pytest.raises(ValidationError):
        BriefRequest(since_hours=0)

    with pytest.raises(ValidationError):
        AskRequest(question="")

    ok_ask = AskRequest(question="What changed in LangChain?")
    assert ok_ask.usage_category == "normal"


def test_app_dependencies_checks_and_lazy_store(tmp_path: Path):
    profile = tmp_path / "user_profile.md"
    profile.write_text("## Active Stack\n- FastAPI\n", encoding="utf-8")

    store = VectorStore(
        persist_directory=tmp_path / "chroma",
        embedding_function=HashEmbeddingFunction(),
    )
    deps = AppDependencies(
        db_path=tmp_path / "test.db",
        chroma_path=tmp_path / "chroma",
        profile_path=profile,
        monthly_budget_usd=2.00,
        llm_model="gemini-3.1-flash-lite",
        vector_store=store,
    )

    assert deps.check_sqlite_ok() is True
    assert deps.check_profile_loaded() is True
    assert deps.get_vector_store() is store

    missing_deps = AppDependencies(
        db_path=tmp_path / "test2.db",
        chroma_path=tmp_path / "chroma",
        profile_path=tmp_path / "missing.md",
        monthly_budget_usd=2.00,
        llm_model="gemini-3.1-flash-lite",
    )
    assert missing_deps.check_profile_loaded() is False

    defaults = build_default_dependencies()
    assert defaults.vector_store is None
    assert defaults.monthly_budget_usd == 2.00
