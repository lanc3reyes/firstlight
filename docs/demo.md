# Firstlight V1 — 10–12 Minute Informal Team Demo Runbook

## Pre-Demo Readiness Checklist
1. Ensure `.env` has `GEMINI_API_KEY`, `TELEGRAM_BOT_TOKEN`, and `TELEGRAM_ALLOWED_USER_ID`.
2. Start the FastAPI backend:
   ```bash
   uv run uvicorn api.main:app --reload
   ```
3. Verify `GET http://127.0.0.1:8000/health` returns `{"status": "ok", "sqlite_ok": true, "chroma_ok": true, "profile_loaded": true}`.
4. Open Swagger UI (`http://127.0.0.1:8000/docs`) in a browser tab.
5. Start the Telegram long-polling bot in a second terminal:
   ```bash
   uv run python -m bot.telegram_bot
   ```

---

## Demo Flow (10–12 Minutes)

### 1. Live Demo (3 minutes)
- Send `/brief` in Telegram:
  - Show prioritized stories (`High`, `Medium`, `Low`), specific `Stack Impact` notes grounded in `config/user_profile.md`, and clickable source links with PHT timestamps.
- Ask a plain-text follow-up question referencing the briefing (e.g., *"Which of these should I check first?"* or *"What changed in agent security oversight?"*):
  - Point out that the agent chooses local tools (`search_knowledge_base`, `read_full_article`) and returns grounded citations.
- Send `/usage` in Telegram:
  - Show monthly token totals, `normal` vs `eval` split, and remaining `$2.00` allowance.

### 2. Architecture & Trade-Offs (4 minutes)
- Walk through the 4-layer architecture (`ingestion/` → `storage/` → `workflows/` + `agent/` + `api/` → `bot/`).
- Show Swagger `/docs` to demonstrate that FastAPI returns pure JSON (decoupled from Telegram HTML).
- Explain the hybrid split:
  - `/brief` is a deterministic 7-step workflow (faster, cheaper, easier to debug).
  - `/ask` is a LangChain v1 `create_agent` loop (bounded to 5 steps via `ModelCallLimitMiddleware`).
- Highlight deterministic Python guardrails: `$2.00` pre-call budget checks, `<untrusted_source>` tag isolation, single-user whitelist, and partial-delivery cursor protection.

### 3. Evaluation & Error Analysis (4 minutes)
- Show `eval/frozen_data/articles_snapshot.json` and `eval/eval_cases.json` (`6 dev` / `12 test` across 6 categories, `auto_ingest: false`).
- Walk through Revisions A (Baseline), B (+ `user_profile.md`), and C (+ time-aware ChromaDB RAG) and the `pandas` decomposed metrics (`Precision@3`, `Key-Point Accuracy`, `Unsupported Claim Rate`, `Citation Validity`, `Guardrail Accuracy`, `Avg Cost & Latency`).
- Share 1–2 real failure cases from `eval/error_analysis.md` discovered and fixed during development.

---

## Self-Check Q&A Reference

- **Why 500-character chunks with 75-character overlap, and when is SQLite better than ChromaDB?**
  500/75 preserves paragraph context across chunk boundaries without cutting key sentences in half; SQLite is better for exact date windows, deduplication (`url`/`content_hash`), cursor state, and spend logs.
- **What happens inside LangChain when a model requests a tool?**
  Demonstrated in `experiments/manual_loop.py`: the model emits `AIMessage.tool_calls`, the runtime invokes the matching Python tool, appends a `ToolMessage(tool_call_id=...)`, and re-invokes the model until a final answer or `ModelCallLimitMiddleware(run_limit=5)` ends the loop.
- **How do you separate retrieval failures from generation failures?**
  Decomposed metrics: `Precision@3` isolates retrieval quality, while `Key-Point Accuracy`, `Unsupported Claim Rate`, and `Citation Validity` isolate generation faithfulness.
- **How does Firstlight handle feed failures, partial Telegram delivery, and budget limits?**
  Feed failures attach `partial_ingest_warning` (never mislabeled as a quiet window); partial Telegram delivery skips `/confirm` so the cursor does not advance; `enforce_monthly_budget` blocks calls before invoking the LLM if `normal + eval + worst_case > $2.00`.
