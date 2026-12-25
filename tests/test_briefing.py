from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage
import pytest

from config.pricing import BudgetExceededError
from ingestion.models import Article, IngestSummary
from storage.db import (
    confirm_briefing,
    get_app_state,
    get_briefing_by_id,
    init_db,
    insert_articles,
    record_spend,
    set_app_state,
)
from storage.vector_store import SearchHit, VectorStore
from tests.test_vector_store import HashEmbeddingFunction
from workflows.briefing import (
    run_briefing_workflow,
    step3_retrieve_candidates,
    step5_group_overlapping_stories,
    step7_validate_citations,
)
from workflows.models import BriefingRankingOutput, RankedCandidate


class FakeStructuredLLM:
    """Deterministic fake LLM supporting .with_structured_output(..., include_raw=True)."""

    def __init__(
        self,
        items: list[RankedCandidate],
        *,
        input_tokens: int = 1200,
        output_tokens: int = 350,
    ) -> None:
        self._items = items
        self._input_tokens = input_tokens
        self._output_tokens = output_tokens
        self.calls: list[list[Any]] = []

    def with_structured_output(self, schema: Any, *, include_raw: bool = False) -> "FakeStructuredLLM":
        del schema, include_raw
        return self

    def invoke(self, messages: list[Any]) -> dict[str, Any]:
        self.calls.append(messages)
        return {
            "parsed": BriefingRankingOutput(items=self._items),
            "raw": AIMessage(
                content="",
                usage_metadata={
                    "input_tokens": self._input_tokens,
                    "output_tokens": self._output_tokens,
                    "total_tokens": self._input_tokens + self._output_tokens,
                },
            ),
        }


def _make_article(
    article_id: str,
    title: str,
    *,
    published_timestamp: int,
    source: str = "OpenAI News",
    source_type: str = "ai_blog",
    full_text: str = "Detailed technical release note for LangChain and FastAPI.",
) -> Article:
    return Article(
        article_id=article_id,
        title=title,
        source=source,
        source_type=source_type,  # type: ignore[arg-type]
        url=f"https://example.com/{article_id}",
        published_timestamp=published_timestamp,
        content_hash=f"hash_{article_id}",
        full_text=full_text,
    )


def test_run_briefing_workflow_happy_path_orders_caps_persists_and_wraps_untrusted(tmp_path: Path):
    now_ts = 1798000000
    db_path = tmp_path / "test.db"
    init_db(db_path)

    articles = [
        _make_article("art_low", "Background RAG Benchmark", published_timestamp=now_ts - 1000),
        _make_article(
            "art_high",
            "LangChain Deprecates Old Agent Parameter",
            published_timestamp=now_ts - 2000,
            source="LangChain Releases",
            source_type="github_release",
        ),
        _make_article("art_med1", "FastAPI Adds Validation Helper", published_timestamp=now_ts - 1500),
        _make_article("art_med2", "ChromaDB Cuts Query Latency", published_timestamp=now_ts - 1800),
        _make_article("art_med3", "Extra Medium Story Beyond Cap", published_timestamp=now_ts - 3000),
        _make_article("art_ignore", "Consumer Gadget Launch", published_timestamp=now_ts - 500),
    ]
    insert_articles(articles, db_path)

    fake_llm = FakeStructuredLLM(
        [
            RankedCandidate(
                article_id="art_low",
                title="Background RAG Benchmark",
                summary="New RAG benchmark results.",
                stack_impact="Useful background for your evaluation suite.",
                priority="Low",
                source_url="https://example.com/art_low",
            ),
            RankedCandidate(
                article_id="art_ignore",
                title="Consumer Gadget Launch",
                summary="Unrelated launch.",
                stack_impact="None.",
                priority="Ignore",
                source_url="https://example.com/art_ignore",
            ),
            RankedCandidate(
                article_id="art_med1",
                title="FastAPI Adds Validation Helper",
                summary="Simplifies JSON validation.",
                stack_impact="Could simplify FastAPI response schemas.",
                priority="Medium",
                source_url="https://example.com/art_med1",
            ),
            RankedCandidate(
                article_id="art_high",
                title="LangChain Deprecates Old Agent Parameter",
                summary="Parameter deprecated in next minor release.",
                stack_impact="Check your agent setup; profile does not pin your LangChain version.",
                priority="High",
                source_url="https://example.com/art_high",
            ),
            RankedCandidate(
                article_id="art_med2",
                title="ChromaDB Cuts Query Latency",
                summary="Faster local vector queries.",
                stack_impact="Improves local RAG retrieval speed.",
                priority="Medium",
                source_url="https://example.com/art_med2",
            ),
            RankedCandidate(
                article_id="art_med3",
                title="Extra Medium Story Beyond Cap",
                summary="Fifth qualifying story.",
                stack_impact="Minor improvement.",
                priority="Medium",
                source_url="https://example.com/art_med3",
            ),
        ]
    )

    briefing = run_briefing_workflow(
        auto_ingest=False,
        db_path=db_path,
        chroma_path=tmp_path / "chroma",
        llm=fake_llm,
        now_timestamp=now_ts,
    )

    assert briefing.is_quiet_window is False
    assert briefing.is_manual_override is False
    assert len(briefing.stories) == 4
    assert [s.article_id for s in briefing.stories] == [
        "art_high",
        "art_med1",
        "art_med2",
        "art_med3",
    ]
    assert briefing.usage.input_tokens == 1200
    assert briefing.usage.output_tokens == 350

    # Prompt injection defense: all candidate texts wrapped in <untrusted_source>
    assert len(fake_llm.calls) == 1
    system_msg, human_msg = fake_llm.calls[0]
    assert "<untrusted_source>" in system_msg.content
    assert '<untrusted_source id="art_high:title">' in human_msg.content
    assert '<untrusted_source id="art_high:body">' in human_msg.content

    # Saved in SQLite as unconfirmed; cursor does NOT move until confirm_briefing
    saved = get_briefing_by_id(briefing.briefing_id, db_path)
    assert saved is not None
    assert saved["confirmed_at"] is None
    assert get_app_state("last_confirmed_briefing_at", db_path) is None

    confirm_briefing(briefing.briefing_id, db_path, confirmed_at=now_ts + 5)
    assert get_app_state("last_confirmed_briefing_at", db_path) == str(now_ts)


def test_quiet_window_when_empty_or_all_ignored(tmp_path: Path):
    now_ts = 1798000000
    db_path = tmp_path / "test.db"
    init_db(db_path)

    fake_llm = FakeStructuredLLM([])
    empty_brief = run_briefing_workflow(
        auto_ingest=False,
        db_path=db_path,
        chroma_path=tmp_path / "chroma",
        llm=fake_llm,
        now_timestamp=now_ts,
    )
    assert empty_brief.is_quiet_window is True
    assert empty_brief.stories == []
    assert len(fake_llm.calls) == 0


def test_partial_ingest_warning_prevents_quiet_window_flag(tmp_path: Path):
    now_ts = 1798000000
    db_path = tmp_path / "test.db"
    init_db(db_path)

    def failing_ingest(**_kwargs: Any) -> IngestSummary:
        return IngestSummary(feed_errors=["OpenAI News: HTTP 503"])

    briefing = run_briefing_workflow(
        auto_ingest=True,
        db_path=db_path,
        chroma_path=tmp_path / "chroma",
        llm=FakeStructuredLLM([]),
        now_timestamp=now_ts,
        ingest_fn=failing_ingest,
    )
    assert briefing.partial_ingest_warning is not None
    assert "OpenAI News" in briefing.partial_ingest_warning
    assert briefing.is_quiet_window is False


def test_auto_ingest_skips_when_recent_and_runs_when_stale(tmp_path: Path):
    now_ts = 1798000000
    db_path = tmp_path / "test.db"
    init_db(db_path)
    set_app_state("last_ingest_at", str(now_ts - 300), db_path)

    ingest_calls = 0

    def counting_ingest(**_kwargs: Any) -> IngestSummary:
        nonlocal ingest_calls
        ingest_calls += 1
        return IngestSummary()

    run_briefing_workflow(
        auto_ingest=True,
        db_path=db_path,
        chroma_path=tmp_path / "chroma",
        llm=FakeStructuredLLM([]),
        now_timestamp=now_ts,
        ingest_fn=counting_ingest,
    )
    assert ingest_calls == 0

    set_app_state("last_ingest_at", str(now_ts - 7200), db_path)
    run_briefing_workflow(
        auto_ingest=True,
        db_path=db_path,
        chroma_path=tmp_path / "chroma",
        llm=FakeStructuredLLM([]),
        now_timestamp=now_ts,
        ingest_fn=counting_ingest,
    )
    assert ingest_calls == 1


def test_step5_groups_overlapping_stories_preferring_github_release():
    now_ts = 1798000000
    blog = _make_article("blog_1", "LangChain 1.7 Released", published_timestamp=now_ts - 100)
    release = _make_article(
        "rel_1",
        "LangChain 1.7.0 Release Notes",
        published_timestamp=now_ts - 200,
        source="LangChain Releases",
        source_type="github_release",
    )
    by_id = {"blog_1": blog, "rel_1": release}

    ranked = [
        RankedCandidate(
            article_id="blog_1",
            title="LangChain 1.7 Released",
            summary="Blog summary.",
            stack_impact="Check release.",
            priority="Medium",
            source_url=blog.url,
            story_group_key="langchain-1-7",
        ),
        RankedCandidate(
            article_id="rel_1",
            title="LangChain 1.7.0 Release Notes",
            summary="Official release notes.",
            stack_impact="Check breaking changes.",
            priority="Medium",
            source_url=release.url,
            story_group_key="langchain-1-7",
        ),
    ]
    grouped = step5_group_overlapping_stories(ranked, by_id)
    assert len(grouped) == 1
    assert grouped[0].article_id == "rel_1"


def test_step7_validate_citations_drops_hallucinated_ids_and_urls(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    real = _make_article("real_1", "Real Article", published_timestamp=1798000000)
    insert_articles([real], db_path)

    selected = [
        RankedCandidate(
            article_id="fake_id",
            title="Fake",
            summary="Hallucinated.",
            stack_impact="None.",
            priority="High",
            source_url="https://example.com/fake",
        ),
        RankedCandidate(
            article_id="real_1",
            title="Real Article",
            summary="Bad URL.",
            stack_impact="None.",
            priority="High",
            source_url="https://evil.example.com/wrong",
        ),
        RankedCandidate(
            article_id="real_1",
            title="Real Article",
            summary="Valid citation.",
            stack_impact="Relevant to FastAPI.",
            priority="Medium",
            source_url="https://example.com/real_1/",
        ),
    ]
    validated = step7_validate_citations(selected, db_path=db_path)
    assert len(validated) == 1
    assert validated[0].article_id == "real_1"
    assert validated[0].source_url == "https://example.com/real_1"


def test_pre_call_budget_check_blocks_before_invoking_llm(tmp_path: Path):
    now_ts = 1798000000
    db_path = tmp_path / "test.db"
    init_db(db_path)
    insert_articles(
        [_make_article("art_1", "LangChain Update", published_timestamp=now_ts - 100)],
        db_path,
    )
    record_spend(
        category="normal",
        model="gemini-3.1-flash-lite",
        input_tokens=1000,
        output_tokens=1000,
        estimated_cost_usd=1.50,
        db_path=db_path,
        created_at=now_ts - 60,
    )
    record_spend(
        category="eval",
        model="gemini-3.1-flash-lite",
        input_tokens=1000,
        output_tokens=1000,
        estimated_cost_usd=0.49,
        db_path=db_path,
        created_at=now_ts - 30,
    )

    fake_llm = FakeStructuredLLM([])
    with pytest.raises(BudgetExceededError):
        run_briefing_workflow(
            auto_ingest=False,
            db_path=db_path,
            chroma_path=tmp_path / "chroma",
            llm=fake_llm,
            monthly_budget_usd=2.00,
            now_timestamp=now_ts,
        )
    assert len(fake_llm.calls) == 0


def test_manual_since_hours_does_not_advance_cursor(tmp_path: Path):
    now_ts = 1798000000
    db_path = tmp_path / "test.db"
    init_db(db_path)
    set_app_state("last_confirmed_briefing_at", str(now_ts - 86_400), db_path)

    art = _make_article("art_old", "Old Stack Update", published_timestamp=now_ts - (48 * 3600))
    insert_articles([art], db_path)

    fake_llm = FakeStructuredLLM(
        [
            RankedCandidate(
                article_id="art_old",
                title="Old Stack Update",
                summary="Summary.",
                stack_impact="Impact.",
                priority="Medium",
                source_url=art.url,
            )
        ]
    )

    briefing = run_briefing_workflow(
        auto_ingest=False,
        since_hours=72,
        db_path=db_path,
        chroma_path=tmp_path / "chroma",
        llm=fake_llm,
        now_timestamp=now_ts,
    )
    assert briefing.is_manual_override is True
    assert len(briefing.stories) == 1

    res = confirm_briefing(briefing.briefing_id, db_path, confirmed_at=now_ts + 5)
    assert res["cursor_advanced"] is False
    assert get_app_state("last_confirmed_briefing_at", db_path) == str(now_ts - 86_400)


def test_step3_retrieve_candidates_prioritizes_chromadb_hits_when_over_15(tmp_path: Path):
    now_ts = 1798000000
    store = VectorStore(
        persist_directory=tmp_path / "chroma",
        embedding_function=HashEmbeddingFunction(),
    )

    # Create 18 articles: 17 generic newest articles + 1 older highly relevant stack article
    articles: list[Article] = []
    for idx in range(17):
        articles.append(
            _make_article(
                f"generic_{idx}",
                f"Generic Update {idx}",
                published_timestamp=now_ts - (idx * 60),
                full_text="General announcement without matching stack keywords.",
            )
        )
    stack_article = _make_article(
        "stack_hit",
        "LangChain FastAPI ChromaDB RAG Security Deprecation",
        published_timestamp=now_ts - 5000,
        full_text="LangChain FastAPI ChromaDB RAG agent security deprecation evaluation.",
    )
    articles.append(stack_article)
    store.upsert_articles(articles)

    candidates = step3_retrieve_candidates(
        articles,
        {"Active Stack": ["Python 3.11", "FastAPI", "LangChain", "ChromaDB"]},
        vector_store=store,
        window_start=now_ts - 10_000,
        window_end=now_ts,
        max_candidates=15,
    )
    assert len(candidates) == 15
    assert any(c.article_id == "stack_hit" for c in candidates)


def test_step3_retrieve_candidates_uses_per_topic_min_distance_without_dilution():
    now_ts = 1798000000
    articles = [
        _make_article(
            f"article_{idx}",
            f"Article {idx}",
            published_timestamp=now_ts - (idx * 60),
            full_text=f"Body {idx}",
        )
        for idx in range(17)
    ]

    class FakePerTopicVectorStore:
        def __init__(self) -> None:
            self.queries_seen: list[str] = []

        def count(self) -> int:
            return len(articles)

        def search(
            self,
            query: str,
            *,
            top_k: int = 30,
            since_timestamp: int | None = None,
            until_timestamp: int | None = None,
        ) -> list[SearchHit]:
            del top_k, since_timestamp, until_timestamp
            self.queries_seen.append(query)
            hits: list[SearchHit] = []
            for idx, art in enumerate(articles):
                # article_16 strongly matches only the dedicated priority query
                if idx == 16 and "RAG retrieval" in query and "FastAPI" not in query:
                    dist = 0.10
                else:
                    dist = 0.55 + (idx * 0.001)
                hits.append(
                    SearchHit(
                        chunk_id=f"{art.article_id}_0",
                        article_id=art.article_id,
                        title=art.title,
                        source=art.source,
                        source_type=art.source_type,
                        url=art.url,
                        published_timestamp=art.published_timestamp,
                        chunk_text=art.full_text,
                        distance=dist,
                    )
                )
            hits.sort(key=lambda h: h.distance)
            return hits

    fake_store = FakePerTopicVectorStore()
    profile_sections = {
        "Active Stack": ["Python 3.11", "FastAPI", "LangChain", "ChromaDB"],
        "Current Activities": ["Implementing tool-calling agents"],
        "Priorities": ["Practical improvements to RAG retrieval"],
    }

    candidates = step3_retrieve_candidates(
        articles,
        profile_sections,
        vector_store=fake_store,  # type: ignore[arg-type]
        window_start=now_ts - 10_000,
        window_end=now_ts,
        max_candidates=15,
    )
    assert len(fake_store.queries_seen) > 1
    assert len(candidates) == 15
    assert candidates[0].article_id == "article_16"
