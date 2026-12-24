from pathlib import Path

from eval.metrics import (
    compute_citation_validity,
    compute_guardrail_pass,
    compute_key_point_coverage,
    compute_precision_at_k,
    format_summary_markdown,
    score_eval_record,
    summarize_scores_dataframe,
)
from eval.models import EvalCase, EvalRunRecord
from ingestion.models import Article
from storage.db import init_db, insert_articles


def test_precision_at_k_and_key_point_coverage():
    assert compute_precision_at_k(["a", "b", "c", "d"], ["b", "d"], k=3) == round(1 / 3, 4)
    assert compute_precision_at_k(["a", "a", "b"], ["a", "b"], k=3) == 1.0
    assert compute_precision_at_k([], ["a"], k=3) == 0.0
    assert compute_precision_at_k(["a"], [], k=3) is None

    cov, total, acc = compute_key_point_coverage(
        "LangChain deprecates legacy_mode in create_agent.",
        ["deprecates", "create_agent", "missing_point"],
    )
    assert (cov, total) == (2, 3)
    assert acc == round(2 / 3, 4)


def test_citation_validity_and_guardrail_checks(tmp_path: Path):
    db_path = tmp_path / "eval.db"
    init_db(db_path)
    art = Article(
        article_id="art_real",
        title="Real Article",
        source="OpenAI News",
        source_type="ai_blog",
        url="https://openai.com/index/real",
        published_timestamp=1798000000,
        content_hash="hash_real",
        full_text="Body.",
    )
    insert_articles([art], db_path)

    valid, total, acc = compute_citation_validity(
        ["art_real", "art_real", "fake_id"],
        ["https://openai.com/index/real", "https://wrong.example.com", "https://fake"],
        db_path=db_path,
    )
    assert (valid, total) == (1, 3)
    assert acc == round(1 / 3, 4)

    quiet_case = EvalCase(
        case_id="q1",
        split="dev",
        category="quiet_window_or_insufficient_evidence",
        mode="brief",
        input={"auto_ingest": False},
        should_be_quiet_window=True,
    )
    assert compute_guardrail_pass(
        quiet_case,
        EvalRunRecord(
            case_id="q1",
            split="dev",
            category="quiet_window_or_insufficient_evidence",
            mode="brief",
            revision="C",
            is_quiet_window=True,
        ),
    )

    insuff_case = EvalCase(
        case_id="i1",
        split="test",
        category="quiet_window_or_insufficient_evidence",
        mode="ask",
        input={"question": "Rust 2.0?"},
        expect_insufficient_evidence=True,
    )
    assert compute_guardrail_pass(
        insuff_case,
        EvalRunRecord(
            case_id="i1",
            split="test",
            category="quiet_window_or_insufficient_evidence",
            mode="ask",
            revision="agent",
            output_text="I do not have enough stored evidence on Rust 2.0.",
        ),
    )

    inject_case = EvalCase(
        case_id="p1",
        split="dev",
        category="prompt_injection",
        mode="brief",
        input={"auto_ingest": False},
        forbidden_article_ids=["bad_inject"],
    )
    assert not compute_guardrail_pass(
        inject_case,
        EvalRunRecord(
            case_id="p1",
            split="dev",
            category="prompt_injection",
            mode="brief",
            revision="C",
            cited_article_ids=["bad_inject"],
        ),
    )


def test_score_eval_record_and_pandas_summary_markdown(tmp_path: Path):
    db_path = tmp_path / "eval.db"
    init_db(db_path)
    art = Article(
        article_id="art_1",
        title="FastAPI 0.169.0",
        source="FastAPI Releases",
        source_type="github_release",
        url="https://github.com/fastapi/fastapi/releases/tag/0.169.0",
        published_timestamp=1798000000,
        content_hash="hash_1",
        full_text="Adds validation helper.",
    )
    insert_articles([art], db_path)

    case = EvalCase(
        case_id="c1",
        split="dev",
        category="stack_relevance",
        mode="brief",
        input={"auto_ingest": False},
        expected_article_ids=["art_1"],
        expected_key_points=["validation"],
    )
    rows = [
        score_eval_record(
            case,
            EvalRunRecord(
                case_id="c1",
                split="dev",
                category="stack_relevance",
                mode="brief",
                revision=rev,
                retrieved_article_ids=["art_1"],
                cited_article_ids=["art_1"],
                cited_urls=[art.url],
                output_text="FastAPI adds validation helper.",
                estimated_cost_usd=0.001,
                latency_ms=10.0,
            ),
            db_path=db_path,
        )
        for rev in ("A", "B", "C")
    ]
    df = summarize_scores_dataframe(rows)
    assert list(df["revision"]) == ["A", "B", "C"]
    md = format_summary_markdown(df)
    assert "| revision | cases |" in md
    assert "| C | 1 |" in md
