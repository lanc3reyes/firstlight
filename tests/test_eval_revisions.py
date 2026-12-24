from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage

from eval.models import EvalCase
from eval.revisions import run_eval_case
from storage.db import get_monthly_spend_summary
from tests.test_briefing import FakeStructuredLLM
from tests.test_followup_agent import FakeToolChatModel
from tests.test_vector_store import HashEmbeddingFunction
from workflows.models import RankedCandidate


def _sample_brief_case() -> EvalCase:
    return EvalCase(
        case_id="dev_01_stack_relevance",
        split="dev",
        category="stack_relevance",
        mode="brief",
        input={"since_hours": 168, "auto_ingest": False, "now_timestamp": 1798101006},
        expected_article_ids=["deepmind_blog_3df0162a4f68"],
        expected_key_points=["security oversight"],
    )


def test_revisions_a_b_c_isolate_profile_and_chromadb(tmp_path: Path):
    case = _sample_brief_case()
    ranked = [
        RankedCandidate(
            article_id="deepmind_blog_3df0162a4f68",
            title="Bringing real-time security oversight to AI agents",
            summary="Security oversight agent assessment.",
            stack_impact="Relevant to tool-calling agents.",
            priority="Medium",
            source_url="https://deepmind.google/blog/bringing-real-time-security-oversight-to-ai-agents/",
        )
    ]

    llm_a = FakeStructuredLLM(ranked)
    rec_a, db_a = run_eval_case(
        case,
        "A",
        llm=llm_a,
        work_dir=tmp_path,
        embedding_function=HashEmbeddingFunction(),
    )
    assert rec_a.revision == "A"
    assert rec_a.cited_article_ids == ["deepmind_blog_3df0162a4f68"]
    # Revision A must NOT include user_profile.md Active Stack
    assert "Active Stack" not in llm_a.calls[0][1].content
    spend_a = get_monthly_spend_summary(db_a, now_timestamp=1798101006)
    assert spend_a["eval"]["input_tokens"] == 1200

    llm_b = FakeStructuredLLM(ranked)
    rec_b, _ = run_eval_case(
        case,
        "B",
        llm=llm_b,
        work_dir=tmp_path,
        embedding_function=HashEmbeddingFunction(),
    )
    assert rec_b.revision == "B"
    assert "Active Stack" in llm_b.calls[0][1].content

    llm_c = FakeStructuredLLM(ranked)
    rec_c, _ = run_eval_case(
        case,
        "C",
        llm=llm_c,
        work_dir=tmp_path,
        embedding_function=HashEmbeddingFunction(),
    )
    assert rec_c.revision == "C"
    assert "Active Stack" in llm_c.calls[0][1].content
    assert len(rec_c.retrieved_article_ids) > 0


def test_eval_case_runs_ask_agent_on_frozen_snapshot(tmp_path: Path):
    ask_case = EvalCase(
        case_id="dev_03_historical_retrieval",
        split="dev",
        category="historical_retrieval",
        mode="ask",
        input={
            "question": "What did DeepMind publish on agent security?",
            "now_timestamp": 1798101006,
        },
        expected_article_ids=["deepmind_blog_3df0162a4f68"],
        expected_key_points=["security oversight"],
    )
    fake_model = FakeToolChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "read_full_article",
                            "args": {"article_id": "deepmind_blog_3df0162a4f68"},
                            "id": "call_1",
                        }
                    ],
                    usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
                ),
                AIMessage(
                    content="DeepMind published an early assessment of its security oversight agent [deepmind_blog_3df0162a4f68].",
                    usage_metadata={"input_tokens": 150, "output_tokens": 25, "total_tokens": 175},
                ),
            ]
        )
    )
    fake_model.captured_system_prompts = []
    fake_model.call_count = 0

    record, _ = run_eval_case(
        ask_case,
        "agent",
        llm=fake_model,
        work_dir=tmp_path,
        embedding_function=HashEmbeddingFunction(),
    )
    assert record.revision == "agent"
    assert record.cited_article_ids == ["deepmind_blog_3df0162a4f68"]
    assert "security oversight" in record.output_text.lower()
