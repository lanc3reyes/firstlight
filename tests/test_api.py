from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from api.dependencies import AppDependencies
from api.main import create_app
from ingestion.models import Article, IngestSummary
from storage.db import init_db, insert_articles, record_spend
from storage.vector_store import VectorStore
from tests.test_vector_store import HashEmbeddingFunction


def _make_test_app(
    tmp_path: Path,
    *,
    profile_exists: bool = True,
    now_ts: int = 1798070400,
    ingest_fn: Any | None = None,
    llm: Any | None = None,
) -> tuple[TestClient, AppDependencies]:
    profile_path = tmp_path / "user_profile.md"
    if profile_exists:
        profile_path.write_text(
            "## Active Stack\n- Python 3.11\n- FastAPI\n- LangChain\n- ChromaDB\n",
            encoding="utf-8",
        )

    db_path = tmp_path / "test.db"
    init_db(db_path)
    store = VectorStore(
        persist_directory=tmp_path / "chroma",
        embedding_function=HashEmbeddingFunction(),
    )

    def _default_ingest(**_kwargs: Any) -> IngestSummary:
        return IngestSummary(added_count=0, skipped_count=0, filtered_count=0, feed_errors=[])

    deps = AppDependencies(
        db_path=db_path,
        chroma_path=tmp_path / "chroma",
        profile_path=profile_path,
        monthly_budget_usd=2.00,
        llm_model="gemini-3.1-flash-lite",
        vector_store=store,
        llm=llm,
        ingest_fn=ingest_fn if ingest_fn is not None else _default_ingest,
        now_timestamp_fn=lambda: now_ts,
    )
    app = create_app(deps)
    return TestClient(app), deps


def test_health_and_swagger_docs(tmp_path: Path):
    client, _ = _make_test_app(tmp_path, profile_exists=True)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {
        "status": "ok",
        "sqlite_ok": True,
        "chroma_ok": True,
        "profile_loaded": True,
    }

    docs_res = client.get("/docs")
    assert docs_res.status_code == 200

    openapi = client.get("/openapi.json").json()
    assert {"/health", "/ingest", "/usage"}.issubset(openapi["paths"].keys())

    degraded_client, _ = _make_test_app(tmp_path / "degraded", profile_exists=False)
    degraded = degraded_client.get("/health").json()
    assert degraded["status"] == "degraded"
    assert degraded["profile_loaded"] is False


def test_post_ingest_returns_summary_json(tmp_path: Path):
    now_ts = 1798070400

    def fake_ingest(db_path: Path, vector_store: VectorStore, now_timestamp: int | None) -> IngestSummary:
        art = Article(
            article_id="fastapi_1",
            title="FastAPI 0.169.0",
            source="FastAPI Releases",
            source_type="github_release",
            url="https://github.com/fastapi/fastapi/releases/tag/0.169.0",
            published_timestamp=(now_timestamp or now_ts) - 120,
            content_hash="hash_fastapi_1",
            full_text="Adds validation helpers.",
        )
        added, skipped = insert_articles([art], db_path=db_path)
        vector_store.upsert_articles([art])
        return IngestSummary(added_count=added, skipped_count=skipped, filtered_count=1)

    client, deps = _make_test_app(tmp_path, now_ts=now_ts, ingest_fn=fake_ingest)
    res = client.post("/ingest")
    assert res.status_code == 200
    assert res.json() == {
        "added_count": 1,
        "skipped_count": 0,
        "filtered_count": 1,
        "feed_errors": [],
    }
    assert deps.get_vector_store().count() == 1


def test_get_usage_returns_split_monthly_spend_without_llm_calls(tmp_path: Path):
    now_ts = 1798070400
    client, deps = _make_test_app(tmp_path, now_ts=now_ts)

    record_spend(
        category="normal",
        model="gemini-3.1-flash-lite",
        input_tokens=1000,
        output_tokens=200,
        estimated_cost_usd=0.05,
        db_path=deps.db_path,
        created_at=now_ts,
    )
    record_spend(
        category="eval",
        model="gemini-3.1-flash-lite",
        input_tokens=2000,
        output_tokens=400,
        estimated_cost_usd=0.10,
        db_path=deps.db_path,
        created_at=now_ts,
    )

    res = client.get("/usage")
    assert res.status_code == 200
    data = res.json()
    assert data["normal"]["estimated_cost_usd"] == 0.05
    assert data["eval"]["estimated_cost_usd"] == 0.10
    assert data["combined_cost_usd"] == 0.15
    assert data["monthly_budget_usd"] == 2.00
    assert data["remaining_budget_usd"] == 1.85
