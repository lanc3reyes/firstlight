# Firstlight Evaluation Runbook & Error Analysis

> **Status:** Live Gemini API evaluation has not yet been executed (pending `GEMINI_API_KEY` in `.env`). All automated checks and `--demo` runs use deterministic offline doubles over `eval/frozen_data/articles_snapshot.json` with `auto_ingest: false`.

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
uv run python -m eval.runner --split test --output-dir data/eval_runs/v1
```

This exports:
- `results.json` — full raw outputs, citations, token counts, and latencies
- `summary.csv` — pandas decomposed metrics aggregated per revision (`A`, `B`, `C`, `agent`)
- `manual_checklist.csv` — per-case sheet with `unsupported_claims`, `total_claims`, and `human_notes` for faithfulness review

## 2. Held-Out A/B/C Comparison Table (Populate After Live Run)

| Revision | Cases | Precision@3 | Key-Point Accuracy | Unsupported Claim Rate | Citation Validity | Guardrail Accuracy | Avg Cost (USD) | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Revision A (Baseline)** | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| **Revision B (+ Profile)** | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| **Revision C (+ Time-Aware RAG)** | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| **Follow-Up Agent (`/ask`)** | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

## 3. Failure Cases & Fixes Log

Record 1–2 real failure cases observed during live evaluation and how they were resolved:

1. **Failure Case 1:** _Pending live run._
2. **Failure Case 2:** _Pending live run._
