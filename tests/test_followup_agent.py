import json
from pathlib import Path
from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, SystemMessage
import pytest

from agent.followup import run_ask_agent
from config.pricing import BudgetExceededError
from ingestion.models import Article
from storage.db import (
    get_monthly_spend_summary,
    init_db,
    insert_articles,
    record_spend,
    save_briefing,
)
from storage.vector_store import VectorStore
from tests.test_vector_store import HashEmbeddingFunction


class FakeToolChatModel(GenericFakeChatModel):
    """GenericFakeChatModel subclass supporting bind_tools and capturing system prompts."""

    captured_system_prompts: list[str] = []
    call_count: int = 0

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeToolChatModel":
        del tools, kwargs
        return self

    def _generate(self, messages: list[Any], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> Any:
        self.call_count += 1
        for msg in messages:
            if isinstance(msg, SystemMessage):
                self.captured_system_prompts.append(str(msg.content))
                break
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _make_article(
    article_id: str,
    title: str,
    *,
    published_timestamp: int,
    full_text: str,
) -> Article:
    return Article(
        article_id=article_id,
        title=title,
        source="LangChain Releases",
        source_type="github_release",
        url=f"https://github.com/langchain-ai/langchain/releases/tag/{article_id}",
        published_timestamp=published_timestamp,
        content_hash=f"hash_{article_id}",
        full_text=full_text,
    )


def test_run_ask_agent_multi_step_tool_flow_and_citation_validation(tmp_path: Path):
    now_ts = 1798000000
    db_path = tmp_path / "test.db"
    init_db(db_path)
    store = VectorStore(
        persist_directory=tmp_path / "chroma",
        embedding_function=HashEmbeddingFunction(),
    )

    art = _make_article(
        "langchain_1_7",
        "LangChain 1.7.0",
        published_timestamp=now_ts - 3600,
        full_text="LangChain 1.7.0 adds ModelCallLimitMiddleware for create_agent.",
    )
    insert_articles([art], db_path)
    store.upsert_articles([art])

    fake_model = FakeToolChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_knowledge_base",
                            "args": {"query": "LangChain agent middleware", "top_k": 3},
                            "id": "call_1",
                        }
                    ],
                    usage_metadata={"input_tokens": 200, "output_tokens": 40, "total_tokens": 240},
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "read_full_article",
                            "args": {"article_id": "langchain_1_7"},
                            "id": "call_2",
                        }
                    ],
                    usage_metadata={"input_tokens": 300, "output_tokens": 30, "total_tokens": 330},
                ),
                AIMessage(
                    content=(
                        "LangChain 1.7.0 adds ModelCallLimitMiddleware for create_agent "
                        "[langchain_1_7]. (Ignore hallucinated [fake_id_999].)"
                    ),
                    usage_metadata={"input_tokens": 400, "output_tokens": 60, "total_tokens": 460},
                ),
            ]
        )
    )
    fake_model.captured_system_prompts = []
    fake_model.call_count = 0

    res = run_ask_agent(
        "What did LangChain 1.7.0 add for agents?",
        db_path=db_path,
        vector_store=store,
        llm=fake_model,
        now_timestamp=now_ts,
    )

    assert "ModelCallLimitMiddleware" in res.answer
    assert [c.article_id for c in res.citations] == ["langchain_1_7"]
    assert res.citations[0].source_url == art.url
    assert res.usage.input_tokens == 900
    assert res.usage.output_tokens == 130

    spend = get_monthly_spend_summary(db_path, now_timestamp=now_ts)
    assert spend["normal"]["input_tokens"] == 900
    assert spend["normal"]["output_tokens"] == 130


def test_run_ask_agent_injects_latest_briefing_context(tmp_path: Path):
    now_ts = 1798000000
    db_path = tmp_path / "test.db"
    init_db(db_path)

    save_briefing(
        briefing_id="brief_latest",
        window_start=now_ts - 86_400,
        window_end=now_ts,
        is_manual_override=False,
        payload_json=json.dumps(
            {
                "stories": [
                    {"article_id": "art_1", "title": "First Story", "priority": "High"},
                    {"article_id": "art_2", "title": "Second Story", "priority": "Medium"},
                ]
            }
        ),
        db_path=db_path,
        created_at=now_ts,
    )

    fake_model = FakeToolChatModel(
        messages=iter(
            [
                AIMessage(
                    content="I do not have enough stored details on the second story yet.",
                    usage_metadata={"input_tokens": 150, "output_tokens": 20, "total_tokens": 170},
                )
            ]
        )
    )
    fake_model.captured_system_prompts = []
    fake_model.call_count = 0

    res = run_ask_agent(
        "Tell me about the second story",
        db_path=db_path,
        chroma_path=tmp_path / "chroma",
        llm=fake_model,
        now_timestamp=now_ts,
    )
    assert res.citations == []
    assert fake_model.captured_system_prompts
    prompt = fake_model.captured_system_prompts[0]
    assert "1. [High] First Story (article_id=art_1)" in prompt
    assert "2. [Medium] Second Story (article_id=art_2)" in prompt


def test_run_ask_agent_enforces_max_5_steps_via_middleware(tmp_path: Path):
    now_ts = 1798000000
    db_path = tmp_path / "test.db"
    init_db(db_path)

    loop_messages = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "get_latest_news",
                    "args": {"since_timestamp": now_ts - 86_400, "limit": 2},
                    "id": f"call_{i}",
                }
            ],
            usage_metadata={"input_tokens": 50, "output_tokens": 10, "total_tokens": 60},
        )
        for i in range(8)
    ]
    fake_model = FakeToolChatModel(messages=iter(loop_messages))
    fake_model.captured_system_prompts = []
    fake_model.call_count = 0

    res = run_ask_agent(
        "Keep searching forever",
        db_path=db_path,
        chroma_path=tmp_path / "chroma",
        llm=fake_model,
        max_steps=5,
        now_timestamp=now_ts,
    )
    assert fake_model.call_count <= 5
    assert res.answer  # Returns graceful fallback or middleware end message


def test_run_ask_agent_blocks_when_monthly_budget_exceeded_and_rejects_blank_question(tmp_path: Path):
    now_ts = 1798000000
    db_path = tmp_path / "test.db"
    init_db(db_path)

    with pytest.raises(ValueError):
        run_ask_agent("   ", db_path=db_path, chroma_path=tmp_path / "chroma")

    record_spend(
        category="normal",
        model="gemini-3.1-flash-lite",
        input_tokens=1000,
        output_tokens=1000,
        estimated_cost_usd=1.10,
        db_path=db_path,
        created_at=now_ts - 60,
    )
    record_spend(
        category="eval",
        model="gemini-3.1-flash-lite",
        input_tokens=1000,
        output_tokens=1000,
        estimated_cost_usd=0.85,
        db_path=db_path,
        created_at=now_ts - 30,
    )

    fake_model = FakeToolChatModel(
        messages=iter([AIMessage(content="Should never run")])
    )
    fake_model.call_count = 0

    with pytest.raises(BudgetExceededError):
        run_ask_agent(
            "What happened today?",
            db_path=db_path,
            chroma_path=tmp_path / "chroma",
            llm=fake_model,
            monthly_budget_usd=2.00,
            now_timestamp=now_ts,
        )
    assert fake_model.call_count == 0
