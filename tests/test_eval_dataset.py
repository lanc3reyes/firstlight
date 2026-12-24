from collections import Counter
import json
from pathlib import Path

from eval.models import DEFAULT_EVAL_CASES_PATH, DEFAULT_SNAPSHOT_PATH, load_eval_cases


def test_eval_dataset_has_18_cases_with_strict_6_dev_12_test_split():
    all_cases = load_eval_cases(DEFAULT_EVAL_CASES_PATH)
    assert len(all_cases) == 18

    dev_cases = load_eval_cases(DEFAULT_EVAL_CASES_PATH, split="dev")
    test_cases = load_eval_cases(DEFAULT_EVAL_CASES_PATH, split="test")
    assert len(dev_cases) == 6
    assert len(test_cases) == 12

    dev_cats = Counter(c.category for c in dev_cases)
    test_cats = Counter(c.category for c in test_cases)
    assert len(dev_cats) == 6
    assert all(count == 1 for count in dev_cats.values())
    assert len(test_cats) == 6
    assert all(count == 2 for count in test_cats.values())


def test_eval_dataset_references_valid_snapshot_or_extra_ids_and_disables_auto_ingest():
    snapshot = json.loads(Path(DEFAULT_SNAPSHOT_PATH).read_text(encoding="utf-8"))
    snapshot_ids = {item["article_id"] for item in snapshot["articles"]}

    for case in load_eval_cases(DEFAULT_EVAL_CASES_PATH):
        if case.mode == "brief":
            assert case.input.get("auto_ingest") is False
        extra_ids = {item["article_id"] for item in case.extra_articles}
        valid_ids = snapshot_ids | extra_ids
        for aid in case.expected_article_ids:
            assert aid in valid_ids, f"{case.case_id} references unknown expected id {aid}"
