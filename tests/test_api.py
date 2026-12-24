from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from api.dependencies import AppDependencies
from api.main import create_app
from ingestion.models import Article, IngestSummary
from storage.db import get_app_state, init_db, insert_articles, record_spend
from storage.vector_store import VectorStore
from tests.test_briefing import FakeStructuredLLM
from tests.test_followup_agent import FakeToolChatModel
from tests.test_vector_store import HashEmbeddingFunction
from workflows.models import RankedCandidate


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


def test_openapi_exposes_all_six_endpoints(tmp_path: Path):
    client, _ = _make_test_app(tmp_path)
    paths = set(client.get("/openapi.json").json()["paths"].keys())
    assert {
        "/health",
        "/ingest",
        "/brief",
        "/brief/{briefing_id}/confirm",
        "/ask",
        "/usage",
    }.issubset(paths)


def test_post_brief_and_confirm_cursor_rules(tmp_path: Path):
    now_ts = 1798070400
    art = Article(
        article_id="langchain_rel_1",
        title="LangChain Deprecates Old Param",
        source="LangChain Releases",
        source_type="github_release",
        url="https://github.com/langchain-ai/langchain/releases/tag/1.7.0",
        published_timestamp=now_ts - 3600,
        content_hash="hash_lc_1",
        full_text="Deprecates old parameter in create_agent.",
    )
    fake_llm = FakeStructuredLLM(
        [
            RankedCandidate(
                article_id="langchain_rel_1",
                title="LangChain Deprecates Old Param",
                summary="Old parameter deprecated.",
                stack_impact="Check your agent setup.",
                priority="High",
                source_url=art.url,
            )
        ]
    )
    client, deps = _make_test_app(tmp_path, now_ts=now_ts, llm=fake_llm)
    insert_articles([art], deps.db_path)

    # Empty body works with defaults
    brief_res = client.post("/brief")
    assert brief_res.status_code == 200
    data = brief_res.json()
    assert data["is_quiet_window"] is False
    assert data["is_manual_override"] is False
    assert len(data["stories"]) == 1
    assert "<b>" not in data["stories"][0]["summary"]
    assert get_app_state("last_confirmed_briefing_at", deps.db_path) is None

    confirm_res = client.post(f"/brief/{data['briefing_id']}/confirm")
    assert confirm_res.status_code == 200
    assert confirm_res.json()["cursor_advanced"] is True
    assert get_app_state("last_confirmed_briefing_at", deps.db_path) == str(now_ts)

    # Manual since_hours override must NOT advance cursor
    manual_res = client.post(
        "/brief",
        json={"auto_ingest": False, "since_hours": 48},
    )
    assert manual_res.status_code == 200
    manual_data = manual_res.json()
    assert manual_data["is_manual_override"] is True

    manual_confirm = client.post(f"/brief/{manual_data['briefing_id']}/confirm")
    assert manual_confirm.status_code == 200
    assert manual_confirm.json()["cursor_advanced"] is False

    missing_confirm = client.post("/brief/does_not_exist/confirm")
    assert missing_confirm.status_code == 404


def test_post_brief_partial_ingest_warning(tmp_path: Path):
    def failing_ingest(**_kwargs: Any) -> IngestSummary:
        return IngestSummary(feed_errors=["DeepMind Blog: timeout"])

    client, _ = _make_test_app(tmp_path, ingest_fn=failing_ingest)
    res = client.post("/brief", json={"auto_ingest": True})
    assert res.status_code == 200
    data = res.json()
    assert "DeepMind Blog" in (data["partial_ingest_warning"] or "")
    assert data["is_quiet_window"] is False


def test_post_ask_runs_agent_and_enforces_budget_and_validation(tmp_path: Path):
    now_ts = 1798070400
    art = Article(
        article_id="fastapi_rel_1",
        title="FastAPI 0.169.0",
        source="FastAPI Releases",
        source_type="github_release",
        url="https://github.com/fastapi/fastapi/releases/tag/0.169.0",
        published_timestamp=now_ts - 600,
        content_hash="hash_fa_1",
        full_text="Adds structured validation helpers for FastAPI routes.",
    )
    fake_model = FakeToolChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "read_full_article",
                            "args": {"article_id": "fastapi_rel_1"},
                            "id": "call_1",
                        }
                    ],
                    usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
                ),
                AIMessage(
                    content="FastAPI 0.169.0 adds structured validation helpers [fastapi_rel_1].",
                    usage_metadata={"input_tokens": 150, "output_tokens": 25, "total_tokens": 175},
                ),
            ]
        )
    )
    fake_model.captured_system_prompts = []
    fake_model.call_count = 0

    client, deps = _make_test_app(tmp_path, now_ts=now_ts, llm=fake_model)
    insert_articles([art], deps.db_path)

    bad_ask = client.post("/ask", json={"question": "   "})
    assert bad_ask.status_code == 400

    ask_res = client.post("/ask", json={"question": "What changed in FastAPI 0.169.0?"})
    assert ask_res.status_code == 200
    ask_data = ask_res.json()
    assert "validation helpers" in ask_data["answer"]
    assert [c["article_id"] for c in ask_data["citations"]] == ["fastapi_rel_1"]

    # Exhaust monthly budget and verify HTTP 429 for both /ask and /brief
    record_spend(
        category="normal",
        model="gemini-3.1-flash-lite",
        input_tokens=1000,
        output_tokens=1000,
        estimated_cost_usd=1.999,
        db_path=deps.db_path,
        created_at=now_ts,
    )
    assert client.post("/ask", json={"question": "Over budget?"}).status_code == 429
    assert client.post("/brief", json={"auto_ingest": False}).status_code == 429
