# Firstlight

**Firstlight** is a personal AI engineering briefing assistant built around a fixed local profile (`config/user_profile.md`). It ingests curated AI lab and library release feeds, indexes chunks locally with `all-MiniLM-L6-v2` + ChromaDB, delivers a grounded 0–4 story `/brief` via a deterministic 7-step workflow, and answers follow-up `/ask` questions via a LangChain v1 (`create_agent`) tool-calling agent over local storage.

---

## Hybrid Architecture

```
[1. Ingestion (Python)]     [2. Local Storage]           [3. Backend (FastAPI)]             [4. Client]
2 AI RSS Feeds        --->  SQLite (articles, state,     /brief -> 7-Step Workflow    ---> Telegram Bot
2 GitHub Release Feeds      usage ledger)                /ask   -> LangChain v1 Agent      (renders HTML,
                            ChromaDB (500/75 chunks +    /ingest, /usage, /health           confirms delivery)
                            local MiniLM embeddings)
```

- **Why hybrid?** `/brief` is a predictable 7-step pipeline (window → filter/dedup → retrieve candidates → rank/impact → group overlaps → select 0–4 → validate citations), while `/ask` uses `langchain.agents.create_agent` with 3 local-only tools (`get_latest_news`, `search_knowledge_base`, `read_full_article`) so the model can decide how to inspect stored evidence.

---

## Quickstart Setup

### 1. Install Dependencies (`uv`)
Requires Python 3.11+ managed strictly with `uv`:

```bash
uv sync
```

### 2. Configure `.env`
Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

- **`GEMINI_API_KEY`**: Your Google Gemini API key (configured for `gemini-3.1-flash-lite` by default).
- **Telegram Bot (2-minute setup, optional until running live):**
  1. Message `@BotFather` on Telegram, run `/newbot`, and copy the bot token into `TELEGRAM_BOT_TOKEN`.
  2. Message `@userinfobot` on Telegram and copy your numeric user ID into `TELEGRAM_ALLOWED_USER_ID`.
  3. No webhooks, domain, or cloud server are needed—Firstlight V1 uses Telegram long-polling locally.

---

## Running Firstlight

### 1. Start the FastAPI JSON Backend
```bash
uv run uvicorn api.main:app --reload
```
Interactive Swagger docs are available at `http://127.0.0.1:8000/docs`.

### 2. Start the Telegram Long-Polling Bot (in a second terminal)
```bash
uv run python -m bot.telegram_bot
```
Supported Telegram commands:
- `/brief` or `/brief 48` — Run `/brief`, render HTML with PHT timestamps, split under 4,096 chars, and confirm delivery only after all chunks succeed.
- Plain text — Ask a follow-up question via `/ask` (protected by daily limit and monthly budget checks).
- `/usage` — View monthly token usage, split by `normal` vs `eval`, against the `$2.00` ceiling.

### 3. Terminal CLIs (No Telegram Required)
```bash
# Ingest the 4 core feeds into SQLite + ChromaDB
uv run python -m ingestion.pipeline

# Semantic search in ChromaDB (with optional frozen snapshot load)
uv run python -m storage.vector_store --query "AI agent security oversight" --top-k 3 --sync-snapshot eval/frozen_data/articles_snapshot.json

# Run /brief in terminal against the frozen snapshot
uv run python -m workflows.briefing --no-auto-ingest --snapshot eval/frozen_data/articles_snapshot.json --since-hours 168

# Run /ask in terminal
uv run python -m agent.followup "Which recent updates affect my RAG or agent work?" --snapshot eval/frozen_data/articles_snapshot.json

# Standalone raw tool-calling loop experiment (offline demo)
uv run python -m experiments.manual_loop --demo
```

---

## Evaluation & Tests

### Unit & End-to-End Guardrail Tests
```bash
uv run pytest -v
```

### Frozen-Dataset A/B/C Evaluation (`eval/`)
All evaluations run against `eval/frozen_data/articles_snapshot.json` with `auto_ingest: false` across 18 labeled cases (`6 dev` / `12 test`):

```bash
# Offline dry-run demo ($0.00 API spend)
uv run python -m eval.runner --split dev --demo

# Live dev evaluation (for prompt/retrieval tuning)
uv run python -m eval.runner --split dev --output-dir data/eval_runs/dev

# Held-out test evaluation (after locking prompts)
uv run python -m eval.runner --split test --output-dir data/eval_runs/v1
```

---

## Deterministic Python Guardrails
- **Pre-Call `$2.00` Monthly Budget Ceiling:** `config/guardrails.py` estimates worst-case token spend (including retries and max agent steps) across `normal + eval` categories before every LLM call.
- **Prompt Injection Defense:** External feed titles, excerpts, chunks, and full texts are wrapped in `<untrusted_source>...</untrusted_source>` with embedded opening/closing tag breakouts neutralized.
- **Bounded Agent Loop:** `/ask` is capped at 5 steps via `ModelCallLimitMiddleware(run_limit=5, exit_behavior="end")`, and `read_full_article` accepts only stored SQLite `article_id`s (never arbitrary URLs).
- **Cursor & Delivery Safety:** `/brief/{briefing_id}/confirm` is called only after all Telegram chunks deliver, and manual `since_hours` overrides never advance `last_confirmed_briefing_at`.
- **90-Day Retention:** Ingestion prunes expired articles (>90 days) from both SQLite and ChromaDB.

---

## Project Structure

- `config/` — `user_profile.md`, `pricing.py`, `settings.py`, `llm.py`, `guardrails.py`
- `ingestion/` — 4-feed RSS/Atom fetcher, HTML cleaner, noise filter, 500/75 chunker
- `storage/` — SQLite (`db.py`) and ChromaDB `all-MiniLM-L6-v2` (`vector_store.py`)
- `workflows/` — Deterministic 7-step `/brief` workflow
- `agent/` — Local-only tools and LangChain v1 `create_agent` `/ask` runner
- `api/` — Async FastAPI JSON backend (`/health`, `/ingest`, `/brief`, `/brief/{briefing_id}/confirm`, `/ask`, `/usage`)
- `bot/` — Thin Telegram long-polling client, HTML formatter, and PHT/4096-char splitter
- `eval/` — 18-case frozen dataset, Revisions A/B/C, decomposed `pandas` metrics, and [error_analysis.md](eval/error_analysis.md)
- `docs/` — [spec.md](docs/spec.md) and [demo.md](docs/demo.md)
- `experiments/` — [manual_loop.py](experiments/manual_loop.py)
- `tests/` — `pytest` unit and end-to-end guardrail suites
