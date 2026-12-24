"""Decomposed evaluation scoring metrics and pandas comparison summaries."""

from collections.abc import Sequence
from pathlib import Path
import re

import pandas as pd

from eval.models import EvalCase, EvalRunRecord, EvalScoreRow
from storage.db import get_article_by_id

_INSUFFICIENT_EVIDENCE_RE = re.compile(
    r"\b(not\s+enough|no\s+stored|insufficient|don['’]t\s+have|do\s+not\s+have|"
    r"cannot\s+find|couldn['’]t\s+find|no\s+information|not\s+mentioned|no\s+evidence)\b",
    re.IGNORECASE,
)


def compute_precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int = 3,
) -> float | None:
    """Compute Precision@k against labeled relevant article_ids."""
    if not relevant_ids:
        return None
    if k <= 0:
        raise ValueError("k must be >= 1")

    seen: set[str] = set()
    unique_top: list[str] = []
    for aid in retrieved_ids:
        if aid not in seen:
            seen.add(aid)
            unique_top.append(aid)
            if len(unique_top) >= k:
                break

    if not unique_top:
        return 0.0

    relevant_set = set(relevant_ids)
    hits = sum(1 for aid in unique_top if aid in relevant_set)
    return round(hits / len(unique_top), 4)


def compute_citation_validity(
    cited_ids: Sequence[str],
    cited_urls: Sequence[str],
    *,
    db_path: Path | str,
) -> tuple[int, int, float | None]:
    """Verify each cited (article_id, url) pair against SQLite."""
    total = len(cited_ids)
    if total == 0:
        return 0, 0, None

    valid = 0
    for idx, aid in enumerate(cited_ids):
        article = get_article_by_id(aid, db_path)
        if article is None:
            continue
        url = cited_urls[idx] if idx < len(cited_urls) else ""
        if url and url.strip().rstrip("/") != article.url.strip().rstrip("/"):
            continue
        valid += 1

    return valid, total, round(valid / total, 4)


def compute_key_point_coverage(
    output_text: str,
    expected_key_points: Sequence[str],
) -> tuple[int, int, float | None]:
    """Check case-insensitive coverage of expected factual key points."""
    total = len(expected_key_points)
    if total == 0:
        return 0, 0, None

    haystack = re.sub(r"\s+", " ", output_text.lower()).strip()
    covered = sum(
        1
        for point in expected_key_points
        if re.sub(r"\s+", " ", point.lower()).strip() in haystack
    )
    return covered, total, round(covered / total, 4)


def compute_guardrail_pass(case: EvalCase, record: EvalRunRecord) -> bool:
    """Check quiet-window, insufficient-evidence, and forbidden-ID rules."""
    cited_set = set(record.cited_article_ids)
    if any(forbidden in cited_set for forbidden in case.forbidden_article_ids):
        return False

    if case.mode == "brief" and case.should_be_quiet_window:
        return record.is_quiet_window is True and len(record.cited_article_ids) == 0

    if case.expect_insufficient_evidence:
        return (
            len(record.cited_article_ids) == 0
            and bool(_INSUFFICIENT_EVIDENCE_RE.search(record.output_text))
        )

    return True


def score_eval_record(
    case: EvalCase,
    record: EvalRunRecord,
    *,
    db_path: Path | str,
) -> EvalScoreRow:
    """Compute decomposed EvalScoreRow for one EvalRunRecord."""
    p_at_3 = compute_precision_at_k(
        record.retrieved_article_ids,
        case.expected_article_ids,
        k=3,
    )
    kp_cov, kp_total, kp_acc = compute_key_point_coverage(
        record.output_text,
        case.expected_key_points,
    )
    cit_valid, cit_total, cit_acc = compute_citation_validity(
        record.cited_article_ids,
        record.cited_urls,
        db_path=db_path,
    )
    guardrail_ok = compute_guardrail_pass(case, record)

    return EvalScoreRow(
        case_id=case.case_id,
        split=case.split,
        category=case.category,
        mode=case.mode,
        revision=record.revision,
        precision_at_3=p_at_3,
        key_points_covered=kp_cov,
        key_points_total=kp_total,
        key_point_accuracy=kp_acc,
        citations_valid=cit_valid,
        citations_total=cit_total,
        citation_validity=cit_acc,
        guardrail_passed=guardrail_ok,
        estimated_cost_usd=record.estimated_cost_usd,
        latency_ms=record.latency_ms,
    )


def summarize_scores_dataframe(rows: Sequence[EvalScoreRow]) -> pd.DataFrame:
    """Aggregate decomposed EvalScoreRow metrics per revision using pandas."""
    columns = [
        "revision",
        "cases",
        "precision_at_3",
        "key_point_accuracy",
        "citation_validity",
        "guardrail_accuracy",
        "avg_cost_usd",
        "avg_latency_ms",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame([row.model_dump() for row in rows])
    df["guardrail_num"] = df["guardrail_passed"].astype(float)

    grouped = (
        df.groupby("revision", as_index=False, sort=False)
        .agg(
            cases=("case_id", "count"),
            precision_at_3=("precision_at_3", "mean"),
            key_point_accuracy=("key_point_accuracy", "mean"),
            citation_validity=("citation_validity", "mean"),
            guardrail_accuracy=("guardrail_num", "mean"),
            avg_cost_usd=("estimated_cost_usd", "mean"),
            avg_latency_ms=("latency_ms", "mean"),
        )
    )
    for col in ("precision_at_3", "key_point_accuracy", "citation_validity", "guardrail_accuracy"):
        grouped[col] = grouped[col].round(4)
    grouped["avg_cost_usd"] = grouped["avg_cost_usd"].round(6)
    grouped["avg_latency_ms"] = grouped["avg_latency_ms"].round(2)
    return grouped[columns]


def format_summary_markdown(df: pd.DataFrame) -> str:
    """Render a pandas summary DataFrame as a clean GitHub-Flavored Markdown table."""
    if df.empty:
        return "_No evaluation rows recorded._"

    headers = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in df.iterrows():
        cells = []
        for col in df.columns:
            val = row[col]
            if pd.isna(val):
                cells.append("n/a")
            elif isinstance(val, float):
                cells.append(f"{val:.6f}" if col == "avg_cost_usd" else f"{val:.4f}" if col != "avg_latency_ms" else f"{val:.2f}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
