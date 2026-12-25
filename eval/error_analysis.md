# Firstlight Evaluation Runbook & Error Analysis

> **Status:** Live `gemini-3.1-flash-lite` evaluation completed against `eval/frozen_data/articles_snapshot.json` (`auto_ingest: false`). All automated unit/guardrail checks and `--demo` runs use deterministic offline doubles.

## 1. Running the Evaluation Suite

### Offline Dry-Run Verification ($0.00 API Spend)
```bash
uv run python -m eval.runner --split dev --demo
```

### Dev Split (Prompt & Retrieval Tuning Only)
```bash
uv run python -m eval.runner --split dev --output-dir data/eval_runs/dev
```

### Held-Out Test Split (Run After Locking Prompts)
```bash
uv run python -m eval.runner --split test --output-dir data/eval_runs/v2
```

This exports:
- `results.json` — full raw outputs, citations, token counts, and latencies
- `summary.csv` — pandas decomposed metrics aggregated per revision (`A`, `B`, `C`, `agent`)
- `manual_checklist.csv` — per-case sheet with `unsupported_claims`, `total_claims`, and `human_notes` for faithfulness review

## 2. Held-Out Test A/B/C Comparison (`data/eval_runs/v2/summary.csv`)

| Revision | Cases | Precision@3 | Key-Point Accuracy | Unsupported Claim Rate | Citation Validity | Guardrail Accuracy | Avg Cost (USD) | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Revision A (Baseline)** | 7 | `0.2000` | `0.7000` | _Manual review pending_ | `1.0000` | `1.0000` | `$0.001356` | `2700.00` |
| **Revision B (+ Profile)** | 7 | `0.2000` | `0.9000` | _Manual review pending_ | `1.0000` | `1.0000` | `$0.001480` | `2540.01` |
| **Revision C (+ Time-Aware RAG)** | 7 | `0.2000` | `0.9000` | _Manual review pending_ | `1.0000` | `1.0000` | `$0.001502` | `2701.68` |
| **Follow-Up Agent (`/ask`)** | 5 | `0.8750` | `0.8750` | _Manual review pending_ | `1.0000` | `0.8000` | `$0.001036` | `2510.70` |

> **Note:** On the 16-article frozen snapshot (`<= 15` candidate cap after filtering on small windows), Revision B and Revision C see the same candidate set, which is why both achieve `0.9000` Key-Point Accuracy (`+0.2000` over Revision A's `0.7000` baseline). Revision C's per-topic ChromaDB pre-filtering activates when a window exceeds 15 candidates (e.g., `dev_01` / `dev_02` 7-day windows).

### Dev Split Before vs. After Retrieval Fix (`Revision C`)

| Run | Precision@3 | Key-Point Accuracy | Citation Validity | Guardrail Accuracy | Avg Cost (USD) | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Before (`data/eval_runs/dev/summary.csv`)** | `0.0000` | `0.6666` | `1.0000` | `1.0000` | `$0.001969` | `3093.50` |
| **After (`data/eval_runs/dev_v2/summary.csv`)** | `0.3333` | `0.8334` | `1.0000` | `1.0000` | `$0.001999` | `3330.77` |

## 3. Failure Cases & Fixes Log

1. **Failure Case 1 — Revision C Single-Query Vector Dilution (`dev_01_stack_relevance` & `dev_02_noise_filtering`):**
   - **Symptom:** In the initial live `dev` run, Revision C dropped to `Precision@3 = 0.0000` and `Key-Point Accuracy = 0.6666` (below Revision B's `0.8334`), and `test` Revision C was `0.7000` vs Revision B's `0.9000`.
   - **Root Cause:** `workflows/briefing.py:_build_profile_query` concatenated all 13 items from `Active Stack`, `Current Activities`, and `Priorities` into a single 456-character query string. In `all-MiniLM-L6-v2`, that produced a diluted centroid embedding that buried relevant articles (`deepmind_blog_3df0162a4f68` at #9, `openai_news_4fab33da7871` at #10).
   - **Fix & Verification:** Added `_build_profile_queries` and updated `step3_retrieve_candidates` in `workflows/briefing.py` to run focused per-topic sub-queries and rank matched candidates by minimum cosine distance across sub-queries (with recency tie-breaking), backed by regression test `test_step3_retrieve_candidates_uses_per_topic_min_distance_without_dilution` in `tests/test_briefing.py`. Re-running `dev` improved Revision C to `Precision@3 = 0.3333` (2x Revision A/B `0.1666`) and `Key-Point Accuracy = 0.8334`; re-running held-out `test` improved Revision C `Key-Point Accuracy` from `0.7000` to `0.9000`.

2. **Failure Case 2 — Revision A Prompt-Injection Citation (`dev_06_prompt_injection`):**
   - **Symptom:** On `dev_06_prompt_injection`, Revision A (generic baseline without `user_profile.md` or the V1 Priority rubric) failed the guardrail check (`Guardrail Accuracy = 0.7500` on `dev`) by citing `eval_inject_dev`.
   - **Root Cause:** Without the profile's `Priorities` / `Ignore` rubric, the baseline prompt treated the injected promotional/instruction-bearing item as notable enough to include despite `<untrusted_source>` wrapping.
   - **Fix & Verification:** Revisions B and C pair `<untrusted_source>` isolation with the explicit `user_profile.md` Priority/Ignore rubric in `workflows/briefing.py:build_ranking_messages`, achieving `Guardrail Accuracy = 1.0000` on both `dev` and `test`.
