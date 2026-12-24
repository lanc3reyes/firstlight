"""Frozen-dataset evaluation runner CLI and CSV/JSON report exporter."""

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import re
import tempfile
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage
import pandas as pd

from config.pricing import DEFAULT_MODEL
from config.settings import DEFAULT_PROFILE_PATH
from eval.metrics import (
    format_summary_markdown,
    score_eval_record,
    summarize_scores_dataframe,
)
from eval.models import (
    DEFAULT_EVAL_CASES_PATH,
    DEFAULT_SNAPSHOT_PATH,
    EvalRevision,
    EvalRunRecord,
    EvalScoreRow,
    EvalSplit,
    load_eval_cases,
)
from eval.revisions import run_eval_case
from storage.vector_store import get_embedding_function
from workflows.models import BriefingRankingOutput, RankedCandidate

_CANDIDATE_ID_RE = re.compile(r"article_id:\s*([^\s]+)")
_CANDIDATE_URL_RE = re.compile(r"source_url:\s*([^\s]+)")
_CANDIDATE_TITLE_RE = re.compile(r'<untrusted_source id="[^"]+:title">\n([^\n]+)')


class DemoEvalLLM:
    """Offline dry-run model implementing both with_structured_output and bind_tools."""

    def with_structured_output(self, schema: Any, *, include_raw: bool = False) -> "DemoEvalLLM":
        del schema, include_raw
        return self

    def bind_tools(self, tools: Sequence[Any], **_kwargs: Any) -> "DemoEvalLLM":
        del tools
        return self

    def invoke(self, messages: Sequence[BaseMessage]) -> Any:
        last_content = str(getattr(messages[-1], "content", ""))
        # Structured /brief path
        if "## Candidate Articles" in last_content:
            ids = _CANDIDATE_ID_RE.findall(last_content)
            urls = _CANDIDATE_URL_RE.findall(last_content)
            titles = _CANDIDATE_TITLE_RE.findall(last_content)
            items: list[RankedCandidate] = []
            for idx, aid in enumerate(ids[:2]):
                title = titles[idx] if idx < len(titles) else aid
                url = urls[idx] if idx < len(urls) else f"https://example.com/{aid}"
                lower = title.lower()
                priority = "Ignore" if ("watch" in lower or "rumor" in lower or "press" in lower) else "Medium"
                items.append(
                    RankedCandidate(
                        article_id=aid,
                        title=title,
                        summary=f"[DRY-RUN DEMO] Summary for {title}.",
                        stack_impact="[DRY-RUN DEMO] Grounded stack impact placeholder.",
                        priority=priority,  # type: ignore[arg-type]
                        source_url=url,
                    )
                )
            return {
                "parsed": BriefingRankingOutput(items=items),
                "raw": AIMessage(
                    content="",
                    usage_metadata={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                ),
            }

        # /ask agent path
        return AIMessage(
            content="[DRY-RUN DEMO] Insufficient live LLM output (offline demo mode).",
            usage_metadata={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        )


def run_evaluation_suite(
    *,
    cases_path: Path | str = DEFAULT_EVAL_CASES_PATH,
    snapshot_path: Path | str = DEFAULT_SNAPSHOT_PATH,
    split: EvalSplit | Literal["all"] = "dev",
    revisions: Sequence[EvalRevision] = ("A", "B", "C"),
    include_agent: bool = True,
    profile_path: Path | str = DEFAULT_PROFILE_PATH,
    llm: Any | None = None,
    model_name: str = DEFAULT_MODEL,
    output_dir: Path | None = None,
    embedding_function: Any | None = None,
) -> tuple[list[EvalRunRecord], list[EvalScoreRow], pd.DataFrame]:
    """Run all selected eval cases against the frozen snapshot and score with pandas."""
    resolved_split: EvalSplit | None = None if split == "all" else split
    cases = load_eval_cases(cases_path, split=resolved_split)
    ef = (
        embedding_function
        if embedding_function is not None
        else get_embedding_function()
    )

    records: list[EvalRunRecord] = []
    score_rows: list[EvalScoreRow] = []

    with tempfile.TemporaryDirectory(prefix="firstlight_eval_") as tmp_root:
        work_root = Path(tmp_root)
        for case in cases:
            case_revisions: Sequence[EvalRevision]
            if case.mode == "brief":
                case_revisions = [r for r in revisions if r in ("A", "B", "C")]
            elif include_agent:
                case_revisions = ["agent"]
            else:
                case_revisions = []

            for rev in case_revisions:
                record, db_path = run_eval_case(
                    case,
                    rev,
                    snapshot_path=snapshot_path,
                    profile_path=profile_path,
                    llm=llm,
                    model_name=model_name,
                    work_dir=work_root,
                    embedding_function=ef,
                )
                records.append(record)
                score_rows.append(score_eval_record(case, record, db_path=db_path))

    summary_df = summarize_scores_dataframe(score_rows)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "results.json").write_text(
            json.dumps([r.model_dump() for r in records], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        summary_df.to_csv(output_dir / "summary.csv", index=False)

        checklist_df = pd.DataFrame(
            [
                {
                    "case_id": row.case_id,
                    "split": row.split,
                    "category": row.category,
                    "mode": row.mode,
                    "revision": row.revision,
                    "precision_at_3": row.precision_at_3,
                    "key_point_accuracy": row.key_point_accuracy,
                    "citation_validity": row.citation_validity,
                    "guardrail_passed": row.guardrail_passed,
                    "unsupported_claims": "",
                    "total_claims": "",
                    "human_notes": "",
                }
                for row in score_rows
            ]
        )
        checklist_df.to_csv(output_dir / "manual_checklist.csv", index=False)

    return records, score_rows, summary_df


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for running Firstlight frozen-dataset evaluations."""
    parser = argparse.ArgumentParser(
        description="Run Firstlight frozen-dataset A/B/C evaluation."
    )
    parser.add_argument(
        "--split",
        choices=["dev", "test", "all"],
        default="dev",
        help="Dataset split to evaluate (default: dev).",
    )
    parser.add_argument(
        "--revisions",
        nargs="+",
        choices=["A", "B", "C"],
        default=["A", "B", "C"],
        help="Briefing revisions to run (default: A B C).",
    )
    parser.add_argument(
        "--no-agent",
        action="store_true",
        help="Skip /ask agent evaluation cases.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to write results.json, summary.csv, and manual_checklist.csv.",
    )
    parser.add_argument(
        "--cases-path",
        type=Path,
        default=DEFAULT_EVAL_CASES_PATH,
        help="Path to eval_cases.json.",
    )
    parser.add_argument(
        "--snapshot-path",
        type=Path,
        default=DEFAULT_SNAPSHOT_PATH,
        help="Path to frozen articles_snapshot.json.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run offline dry-run demo with $0.00 API spend (no Gemini API key needed).",
    )
    args = parser.parse_args(argv)

    llm = DemoEvalLLM() if args.demo else None
    if args.demo:
        print("[DRY-RUN DEMO] Running offline evaluation pipeline with DemoEvalLLM ($0.00 API spend).")

    _, _, summary_df = run_evaluation_suite(
        cases_path=args.cases_path,
        snapshot_path=args.snapshot_path,
        split=args.split,
        revisions=args.revisions,
        include_agent=not args.no_agent,
        llm=llm,
        output_dir=args.output_dir,
    )
    print(format_summary_markdown(summary_df))
    if args.output_dir is not None:
        print(f"\nExported evaluation artifacts to {args.output_dir}")


if __name__ == "__main__":
    main()
