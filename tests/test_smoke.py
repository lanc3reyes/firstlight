import importlib
from pathlib import Path

import pytest

from api.main import app


def test_core_v1_repository_assets_exist():
    required_files = [
        Path("README.md"),
        Path("config/user_profile.md"),
        Path("docs/spec.md"),
        Path("docs/demo.md"),
        Path("eval/eval_cases.json"),
        Path("eval/frozen_data/articles_snapshot.json"),
        Path("eval/error_analysis.md"),
    ]
    for path in required_files:
        assert path.is_file(), f"Missing required V1 asset: {path}"
        assert path.read_text(encoding="utf-8").strip(), f"Empty V1 asset: {path}"


def test_fastapi_app_lazy_startup_and_routes():
    assert app.state.deps.vector_store is None
    paths = set(app.openapi()["paths"].keys())
    assert paths == {
        "/health",
        "/ingest",
        "/brief",
        "/brief/{briefing_id}/confirm",
        "/ask",
        "/usage",
    }


@pytest.mark.parametrize(
    "module_name",
    [
        "ingestion.pipeline",
        "storage.vector_store",
        "workflows.briefing",
        "agent.followup",
        "bot.telegram_bot",
        "eval.runner",
        "experiments.manual_loop",
    ],
)
def test_cli_entrypoints_support_help(module_name: str):
    mod = importlib.import_module(module_name)
    with pytest.raises(SystemExit) as exc:
        mod.main(["--help"])
    assert exc.value.code == 0
