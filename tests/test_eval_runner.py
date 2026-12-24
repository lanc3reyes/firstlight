import json
from pathlib import Path

from eval.runner import DemoEvalLLM, run_evaluation_suite
from tests.test_vector_store import HashEmbeddingFunction


def test_run_evaluation_suite_dev_split_exports_reports_offline(tmp_path: Path):
    out_dir = tmp_path / "eval_out"
    records, score_rows, summary_df = run_evaluation_suite(
        split="dev",
        revisions=("A", "B", "C"),
        include_agent=True,
        llm=DemoEvalLLM(),
        output_dir=out_dir,
        embedding_function=HashEmbeddingFunction(),
    )

    # Dev split has 4 brief cases (x3 revisions = 12) + 2 ask cases (x1 agent = 2) = 14 runs
    assert len(records) == 14
    assert len(score_rows) == 14
    assert set(summary_df["revision"]) == {"A", "B", "C", "agent"}

    assert (out_dir / "results.json").is_file()
    assert (out_dir / "summary.csv").is_file()
    assert (out_dir / "manual_checklist.csv").is_file()

    exported = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert len(exported) == 14
