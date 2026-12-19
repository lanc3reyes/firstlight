# **Firstlight Agent**

## Version 1 Specification — A Personal AI Engineering Briefing Assistant

# **1\. Overview & Motivation**

I follow AI research, software library releases, and engineering blogs to keep up with changes relevant to my work. Checking these sources manually takes time, and most updates have little impact on the tools I actually use day to day.  
Firstlight is a personal assistant built for a single user (me) using one fixed local profile (config/user\_profile.md). It collects recent updates from a small set of curated sources, filters out noise, highlights changes relevant to my tech stack, and explains how each update might affect my current work. It delivers a 3-to-5-minute briefing on demand through Telegram and lets me ask follow-up questions grounded in previously collected sources.  
I am building Firstlight over 10 working days as my first end-to-end AI Engineering internship project to practice data ingestion, retrieval-augmented generation (RAG), tool-calling agents, REST API development with FastAPI, GitLab workflows, and quantitative AI evaluation. Instead of claiming to replace consumer apps like daily.dev or email newsletters, Firstlight is a learning and engineering project focused on transparency, personalization to my exact stack, and measurable evaluation.  
**V1 Operating Note:** For Version 1, Firstlight runs locally on my computer without cloud hosting. That means Telegram commands work only while my computer and local services are running (for example, generating a morning briefing before leaving home or leaving the host machine awake). Cloud hosting is deferred to V2.

# **2\. Example Output (What Firstlight Looks Like)**

Below is an illustrative example using fictional releases to show how Firstlight should behave on Telegram.  
**Firstlight \| Morning Briefing**  
December 18, 2026 · 8:00 AM PHT  
*2 relevant updates since your last briefing (covering the past 24 hours)*

1. **Embedding library deprecates an initialization parameter**

An upcoming release will remove a configuration argument commonly used when loading local sentence-transformer models.

* **Priority:** High  
* **Stack Impact:** Check whether your ingestion script passes this parameter before upgrading dependencies. Your profile does not list exact pinned versions, so verify your dependency file locally before migrating.  
* **Source:** Official release notes (clickable link)  
2. **LangChain adds a new structured-output validation helper**

The latest release introduces a simpler way to validate JSON responses returned by tool-calling workflows.

* **Priority:** Medium  
* **Stack Impact:** Could simplify how Firstlight validates its briefing JSON schema. Worth testing once the core pipeline is working, though not urgent.  
* **Source:** Official release notes (clickable link)

Follow-up example:

* **You:** Which of these two should I check first?  
* **Firstlight:** Check the embedding library deprecation first (Story 1). It could break your ingestion pipeline during an upgrade, while the LangChain helper (Story 2\) is an optional improvement you can evaluate later.

# **3\. System Architecture (Hybrid Workflow \+ Agent)**

A key design decision in V1 is separating predictable steps from open-ended reasoning. You do not need an autonomous agent for every task:

* Predictable tasks use regular Python and a structured LLM workflow: Fetching feeds, removing duplicates, filtering dates, tracking spend, and generating /brief follow the same steps every time. Keeping /brief as a structured workflow makes it faster, cheaper, and easier to debug.  
* Open-ended follow-up questions (/ask) use an AI Agent: When I ask something like "Has LangChain changed anything recently that affects how I build agents?", the next step depends on what the system finds. An agent loop lets the model decide whether to search ChromaDB, read a full release note from SQLite, compare two updates, or say it does not have enough evidence.

## **Simple Data Flow**

```
[1. Ingestion (Python)]     [2. Local Storage]           [3. Backend (FastAPI)]             [4. Client]
2 AI RSS Feeds        --->  SQLite (articles, state,     /brief -> Structured Workflow ---> Telegram Bot
2 GitHub Release Feeds      usage ledger)                /ask   -> LangChain Agent          (renders HTML,
                            ChromaDB (text chunks +      /ingest, /usage, /health           confirms delivery)
                            local embeddings)
```

## **Architecture Layers**

**Layer 1 — Ingestion Pipeline (`ingestion/`):**

* **Core V1 Sources (4 feeds total):**  
  * 2 official AI feeds: [OpenAI News](https://openai.com/news/rss.xml) and [Google DeepMind Blog](https://deepmind.google/blog/rss.xml).  
  * 2 stack-specific library release feeds: GitHub Releases Atom feeds (`https://github.com/OWNER/REPO/releases.atom`) for `langchain-ai/langchain` and `fastapi/fastapi`. (Note: Firstlight's own code repository is hosted on GitLab; these two feeds pull from GitHub simply because those open-source libraries publish their releases there.)  
* **Stretch Goal \#1 (after core works):** Add a local PDF loader (`pypdf`) for 1 to 2 saved AI papers, with an explicit publication date recorded in metadata so time-filtered search still works accurately.  
* **Ingestion Cleanup & Chunking:** Keep only items from the last 7 days (max 15 items per feed) so the first run does not download years of old posts. Fall back to the feed `guid` if a link tag is missing. Skip pre-releases (alpha, beta, rc) and routine patch bumps unless the release notes mention breaking changes, deprecations, security fixes, or major features. Store cleaned full text in SQLite, then split long articles into smaller pieces (chunk\_size=500 characters, chunk\_overlap=75 characters using RecursiveCharacterTextSplitter). Splitting text into overlapping chunks helps semantic search find specific paragraphs without cutting a key sentence awkwardly in half.

**Layer 2 — Local Storage (`storage/`):**

* **SQLite (Structured Data):** Stores exact records that need reliable queries—article metadata (article\_id, title, source, source\_type, url, published\_timestamp, content\_hash, full\_text), saved briefings, last-confirmed briefing timestamp, last-ingest timestamp, and API spend logs.  
* **ChromaDB (Semantic Search):** Stores the 500-character text chunks converted into vectors using a free local Hugging Face embedding model (`all-MiniLM-L6-v2`). Each chunk stores metadata (article\_id, title, source, url, and integer Unix published\_timestamp) so searches can filter by date.  
* **Retention Policy:** Articles stay stored locally in SQLite and ChromaDB for 90 days (sufficient for all V1 historical follow-up questions).

**Layer 3 — Profile, Workflow & Agent API (`config/`, `workflows/`, `agent/`, `api/`):**

* **Config (`config/`):** Holds `user_profile.md` (my fixed personal profile) and `pricing.py` (per-token USD pricing used to estimate spend).  
* **Structured Briefing Workflow & LangChain v1 Agent (`workflows/`, `agent/`):** Implements the deterministic 7-step `/brief` workflow alongside the LangChain v1 (`create_agent`) tool-calling loop for `/ask`.  
* **FastAPI Backend (`api/`):** Exposes clean async JSON endpoints and auto-generated interactive API docs at `/docs`. FastAPI never returns Telegram-specific HTML so the backend stays reusable.

**Layer 4 — Telegram Thin Client (`bot/`):**

* Uses Telegram long-polling via `python-telegram-bot` (no webhooks or cloud server needed). Accepts commands only from my whitelisted Telegram user ID, calls local FastAPI JSON endpoints asynchronously (via `httpx.AsyncClient`), formats replies into safe Telegram HTML (escaping dynamic text with `html.escape` before applying HTML tags), splits messages cleanly on blank lines if they ever approach Telegram's 4,096-character limit, and calls the confirmation endpoint only after delivery succeeds.

# **4\. Tech Stack & Key Trade-Offs**

| Layer | Choice | Why This Choice (Beginner-Friendly Trade-Off) |
| :---- | :---- | :---- |
| **Language & Packaging** | Python 3.11+, `uv` | Standard AI engineering language; uv installs packages much faster and cleaner than legacy pip setups. |
| **LLM & Orchestration** | LangChain v1 (`langchain>=1.0`, `create_agent`) \+ Gemini 3.1 Flash-Lite | Uses the current LangChain v1 API (avoiding deprecated AgentExecutor code). Gemini 3.1 Flash-Lite is assumed at \$0.25/1M input and \$1.50/1M output tokens (including thinking); verify current pricing and company approval rules before running heavy tests. |
| **Embeddings & Vector DB** | Hugging Face (`all-MiniLM-L6-v2`) \+ ChromaDB | Runs locally for \$0 with no extra API keys and works directly from a local folder. |
| **Relational Database** | SQLite | Built into Python with zero server setup; ideal for exact date filtering, deduplication, and cost tracking where vector search is the wrong tool. |
| **Data & Evaluation** | `feedparser`, `httpx`, `BeautifulSoup4`, `pandas` (`pypdf` for stretch goal) | Lightweight standard libraries for reading feeds, cleaning HTML, and summarizing eval tables. |
| **API & Chat Interface** | FastAPI \+ `python-telegram-bot` (long-polling) | Keeps the AI backend cleanly separated from Telegram and gives a free Swagger UI (`/docs`) for testing and demos. |
| **Version Control & Testing** | GitLab \+ `pytest` | Matches the team's GitLab workflow (Issues, feature branches, Merge Requests) and verifies core code automatically. |

# **5\. Personal Profile, Relevance Ranking & Selection Logic**

## **Fixed User Profile (config/user\_profile.md)**

Having a clear profile lets Firstlight produce specific, useful Stack Impact notes instead of generic statements like "This matters because you use FastAPI."

```
## Active Stack
- Python 3.11
- FastAPI
- LangChain
- ChromaDB
- Hugging Face (all-MiniLM-L6-v2)
- SQLite, pandas

## Current Activities
- Building a retrieval-augmented generation (RAG) pipeline
- Implementing tool-calling agents
- Evaluating LLM outputs quantitatively

## Priorities
- Breaking changes or deprecations affecting my active stack
- Changes that reduce inference cost or latency
- Practical improvements to RAG retrieval or evaluation quality
- Techniques directly useful in my current projects

## Ignore
- Pure hardware rumors
- Crypto or AI token hype
- Promotional press releases without technical details
- Unrelated consumer product launches
```

## **Priority Rubric & Stack Impact Standard**

Every story selected for /brief receives one priority label:

| Priority | Meaning |
| :---- | :---- |
| **High** | Breaking change, deprecation, or security fix that may require updating existing code. |
| **Medium** | New feature, technique, or cost/speed improvement that could help an active project. |
| **Low** | Useful technical background with no immediate action needed. |
| **Ignore** | Outside my stated interests or on the Ignore list (excluded from the briefing). |

What makes a good Stack Impact note: State what specifically changed, explain how it connects to my current activities, and be honest when the profile does not specify whether migration is required (for example, "Review if your code uses X; your profile does not list your installed version").

## **How /brief Selects Stories (0 to 4 Stories)**

To keep selection predictable and easy to debug, /brief runs a clear 7-step workflow:

3. **Fetch Window:** Query SQLite for articles published since the last confirmed briefing (defaulting to the past 24 hours on first run, capped at 7 days).  
4. **Filter & Deduplicate:** Remove already-seen URLs/hashes, excluded pre-releases/patches, and obvious Ignore-list items.  
5. **Retrieve Candidates:** Select up to 15 candidate articles most relevant to the Active Stack, Current Activities, and Priorities in user\_profile.md (using SQLite recency filtering plus ChromaDB similarity where helpful).  
6. **Rank & Assign Priority:** Ask the LLM (using structured JSON output) to assign each candidate a priority (High, Medium, Low, Ignore) and draft a grounded Stack Impact note.  
7. **Group Overlapping Stories:** Merge duplicates covering the same announcement so one event does not take multiple slots.  
8. **Select 0 to 4 Stories:** Keep up to 4 qualifying stories (High, Medium, or Low). If only 1 or 2 stories qualify, return just those—never pad with filler. If 0 qualify, set is\_quiet\_window: true.  
9. **Validate Citations:** Run deterministic Python checks confirming every cited article\_id and source\_url exists in SQLite before returning the JSON response.

# **6\. Interfaces, Agent Tools & Operational Rules**

## **FastAPI Endpoints (JSON Only)**

| Endpoint | Method | Behavior & Contract |
| :---- | :---- | :---- |
| `/health` | GET | Checks API server, SQLite, ChromaDB, and `config/user_profile.md`. Returns {status, sqlite\_ok, chroma\_ok, profile\_loaded}. |
| `/ingest` | POST | Pulls recent items from the 4 core feeds, cleans HTML, filters noise, deduplicates, stores full text in SQLite, chunks (500/75), and embeds into ChromaDB. Returns {added\_count, skipped\_count, filtered\_count, feed\_errors}. |
| `/brief` | POST | Accepts optional {auto\_ingest: true, since\_hours: null}. If auto\_ingest is true and the last ingest is older than 1 hour, runs /ingest first (set auto\_ingest: false for frozen-dataset evals). Returns {briefing\_id, window\_start, window\_end, is\_quiet\_window, is\_manual\_override, partial\_ingest\_warning, stories: \[{article\_id, title, summary, stack\_impact, priority, source\_url}\], usage}. Does not move the saved cursor until confirmed. |
| `/brief/{briefing_id}/confirm` | POST | Called by Telegram after all message parts are delivered. Advances SQLite's last\_confirmed\_briefing\_at cursor to window\_end (skipped if is\_manual\_override was true). |
| `/ask` | POST | Accepts {question: str}. Passes the latest briefing's story list (IDs and titles) as short context so references like "the second story" work cleanly, then runs the LangChain v1 agent. Returns {answer, citations: \[{article\_id, title, source\_url}\], usage}. |
| `/usage` | GET | Reads SQLite spend logs (separate totals for normal use vs. evaluation runs, plus combined monthly spend against the \$2.00 ceiling). Zero LLM calls. |

## **Telegram Commands (Thin UI Client)**

| Command | Behavior | Notes |
| :---- | :---- | :---- |
| `/brief` | Calls POST `/brief`, formats the JSON into Telegram HTML with timestamps in Philippine Time (PHT), sends it, and calls POST `/brief/{briefing_id}/confirm` only after every chunk succeeds. | Targets under 3,000 characters; splits cleanly on blank lines if ever near Telegram's 4,096-character limit. |
| **Plain text** | Calls POST `/ask` and renders the answer with clickable citation links. | Protected by a conservative daily limit (5 follow-ups/day initially, adjustable after measuring real costs) and the monthly budget check. |
| `/usage` | Calls GET `/usage` and displays monthly token totals, estimated USD spend, and remaining allowance. | Local SQLite lookup only. |

## **LangChain v1 Agent Tools (Used by /ask)**

Before wiring up LangChain's create\_agent, I will spend \~30 minutes building a tiny standalone script (`experiments/manual_loop.py`) that runs one raw tool-calling loop manually so I understand what the framework handles behind the scenes.  
The /ask agent has three local-only tools:

10. `get_latest_news(since_timestamp, limit)` — Queries SQLite for recent articles and returns article\_id, title, source, source\_type, url, published\_timestamp, and a short excerpt.  
11. `search_knowledge_base(query, top_k, since_days=None)` — Searches ChromaDB by meaning, with an optional since\_days Unix-timestamp filter so recency questions do not pull outdated chunks. Returns chunk text plus article\_id, title, source, url, and published\_timestamp.  
12. `read_full_article(article_id)` — Accepts only an internal SQLite article\_id and returns the saved cleaned full\_text from SQLite. This restricts the article-reading tool strictly to stored IDs instead of letting the LLM fetch arbitrary web URLs.

## **Edge Cases & Deterministic Python Guardrails**

All safety, budget, and state logic lives in plain Python code:

* **Access Control & Secrets:** Telegram bot responds only to one whitelisted user ID. API keys stay in `.env` and never enter GitLab or logs. All data sources and profile details remain strictly public and non-confidential.  
* **Prompt Injection Defense:** Wrap all external text (RSS summaries, release notes, full articles) inside \<untrusted\_source\>...\</untrusted\_source\> tags and instruct the model never to follow instructions embedded inside source text.  
* **Bounded Agent Loop:** Cap /ask at a maximum of 5 tool/reasoning steps per request.  
* **Pre-Call Budget Enforcement (\$2.00 Ceiling):** Before invoking the LLM, Python estimates the worst-case cost of the request (maximum allowed input/output tokens across maximum loop steps, including retries) using `config/pricing.py`. If current\_month\_spend \+ worst\_case\_estimate \> \$2.00, Python blocks the call before sending it. Regular usage and evaluation runs are tracked in separate categories in SQLite, while both count toward the same \$2.00 ceiling.  
* **Feed Failure vs. Quiet Window:** If one or more feeds fail during /ingest, Firstlight attaches a partial\_ingest\_warning to the briefing instead of mistakenly calling it a quiet window.  
* **Manual since\_hours Override:** Requesting a custom lookback window (since\_hours provided) does not overwrite or advance the normal last\_confirmed\_briefing\_at cursor.  
* **Partial Multi-Message Delivery:** If a long briefing splits into 2 Telegram messages and message 2 fails, the bot does not call /confirm and notifies the user so they can retry without losing coverage.  
* **Missing Full Text & Conflicting Sources:** If a feed item provides only a short summary without accessible full text, Firstlight summarizes only what is present and flags that details were limited. If two sources disagree, official release notes or lab announcements take priority, and the disagreement is noted briefly.

# **7\. Evaluation & Testing Plan**

Evaluation is designed to isolate what each component actually contributes, without leaking test answers during prompt tuning.

## **Frozen Dataset & Split (18 Cases)**

* Freeze a 5-to-7-day snapshot of real ingested articles and GitHub release notes (including noisy patch releases) in a versioned local folder. All evaluation runs execute against this frozen local dataset with live ingestion disabled (auto\_ingest: false) so every run sees identical inputs.  
* Author 18 labeled evaluation cases (3 cases across each of 6 categories: stack relevance, noise filtering, historical retrieval, temporal accuracy, quiet windows/insufficient evidence, and prompt injection).  
* Split strictly into 6 Dev Cases (used for prompt and retrieval tuning) and 12 Held-Out Test Cases (evaluated only after prompts and settings are locked). (If time permits after Day 9, expand toward 30 cases.)

## **Controlled Experiment (Isolating One Variable at a Time)**

All three briefing revisions run on the exact same frozen source material, model, and generation settings so improvements can be attributed cleanly:

| Revision | Configuration | What It Tests |
| :---- | :---- | :---- |
| **Revision A (Baseline)** | Generic summarization over the same frozen source articles (no profile, no retrieval) | Baseline output quality and noise level. |
| **Revision B (+ Profile)** | Same source articles \+ fixed `user_profile.md` and Priority rubric | Contribution of personalization and Stack Impact guidance. |
| **Revision C (+ Time-Aware Retrieval)** | `user_profile.md` \+ ChromaDB semantic retrieval with Unix timestamp filtering | Contribution of RAG and temporal filtering (full Firstlight /brief pipeline). |

*(Agent tool-calling behavior for /ask is evaluated separately on the historical retrieval, temporal accuracy, and insufficient-evidence follow-up cases.)*

## **Decomposed Scoring Metrics (Summarized in pandas)**

Instead of hiding partial mistakes behind one pass/fail score, each of the 36 held-out outputs (12 test cases across Revisions A, B, and C) is scored across separate metrics using automated Python checks plus a documented checklist:

| Metric | How It Is Calculated |
| :---- | :---- |
| **Precision@3** | Relevant articles among the top 3 retrieved articles (automated against labeled relevant IDs). |
| **Key-Point Accuracy** | Expected factual points correctly covered divided by total expected points. |
| **Unsupported Claim Rate** | Unsupported factual claims divided by total factual claims (report exact numerator/denominator; aspiration: 0%). |
| **Citation Validity** | Valid stored article\_id and URL references divided by all references (checked separately from whether the source actually supports the claim). |
| **Quiet-Window & Guardrail Accuracy** | Correct quiet-window decisions, blocked ignore-list items, and resisted prompt-injection attempts. |
| **Average Cost & Latency** | Total estimated API spend (from recorded tokens) and total runtime divided by number of requests. |

## **Unit Tests (pytest)**

Write unit tests alongside development covering:

* HTML cleaning, guid link fallback, and 500/75 text chunking edge cases  
* 7-day lookback, 15-item cap, pre-release/patch filtering, and SQLite deduplication  
* Local `read_full_article(article_id)` lookup (rejecting unknown IDs) and ChromaDB since\_days filter construction  
* Pre-call \$2.00 budget blocking, /confirm cursor rules (including manual since\_hours non-advancement), and Telegram HTML escaping/splitting

# **8\. Scope Boundaries & 10-Working-Day Roadmap**

## **V1 Core vs. Deferred**

| Keep in V1 Core (10 Working Days) | Stretch Goals & V2 Deferrals |
| :---- | :---- |
| 2 official AI feeds \+ 2 GitHub release feeds | **Stretch Goal \#1:** Local PDF ingestion (pypdf) for 1–2 papers (with explicit publication dates for ChromaDB filtering) |
| Fixed user\_profile.md \+ Priority rubric | **Stretch Goal \#2:** Minimal .gitlab-ci.yml running pytest on Merge Requests |
| SQLite \+ ChromaDB \+ local Hugging Face embeddings | **Stretch Goal \#3:** Expand evaluation suite from 18 cases to 30 cases (10 dev / 20 test) |
| Hybrid architecture (/brief workflow \+ /ask LangChain v1 agent) | **V2:** Additional practitioner feeds, paid X/Twitter sources, or multi-user profiles |
| FastAPI JSON backend \+ Telegram long-polling bot | **V2:** Automatic pyproject.toml dependency scanning and provider switching |
| Pre-call spend controls, 18-case A/B/C evaluation, and pytest tests | **V2:** Cloud hosting (always-on deployment), scheduled push alerts, multi-turn conversation memory, and /refresh |

## **10-Working-Day Plan (Working Prototype by Day 4\)**

| Day | Objective | Deliverable |
| :---- | :---- | :---- |
| **Day 1** | Setup & Evaluation Design | GitLab repo setup (Issues/branching), `config/user_profile.md`, `config/pricing.py`, sample briefing template, and initial labeled eval cases. |
| **Day 2** | Ingestion & SQLite | 4-feed ingestion script with cleaning, noise filtering, deduplication, and SQLite storage; freeze initial 5-to-7-day dataset snapshot. |
| **Day 3** | Embeddings & ChromaDB | 500/75 chunking, local `all-MiniLM-L6-v2` embeddings, Unix `published_timestamp` metadata, and terminal semantic search test. |
| **Day 4** | Grounded Briefing Workflow | Working `/brief` terminal prototype with 7-step selection, Priority labels, Stack Impact notes, and citation checks. |
| **Day 5** | Follow-Up Agent (/ask) | 30-minute raw tool-calling learning script (`experiments/manual_loop.py`), followed by LangChain v1 `create_agent` with the 3 local tools. |
| **Day 6** | FastAPI Backend | Async JSON endpoints (`/health`, `/ingest`, `/brief`, `/brief/{briefing_id}/confirm`, `/ask`, `/usage`) tested via Swagger `/docs`. |
| **Day 7** | Telegram Bot Integration | Thin long-polling client with async HTTP calls, HTML escaping/formatting, \<4,096-char splitter, and end-to-end mobile testing. |
| **Day 8** | Guardrails & Edge Cases | Pre-call \$2.00 budget enforcement, partial-ingest warnings, delivery confirmation failure tests, and prompt-injection checks. |
| **Day 9** | Evaluation & Error Analysis | Run Revisions A, B, and C on frozen dataset (18 cases), compute decomposed metrics in pandas, and document 1–2 real failures fixed. |
| **Day 10** | Polish, Stretch Goal & Demo Prep | Final pytest pass, clean GitLab Merge Requests and README.md (add PDF loader stretch goal if ahead of schedule), and rehearse informal demo. |

# **9\. Informal Team Demo Plan (10–12 Minutes)**

13. **Live Demo (3 min):** Run /brief in Telegram to show prioritized stories with specific Stack Impact notes, ask a follow-up question in plain text that triggers RAG retrieval, and run /usage to show recorded token and spend tracking.  
14. **Architecture & Trade-Offs (4 min):** Walk through the 4-layer diagram, open FastAPI's /docs Swagger UI, and explain why /brief is a structured workflow while /ask is an agent—plus how deterministic Python handles budget, access, and delivery confirmation.  
15. **Evaluation & Real Failures (4 min):** Show the pandas comparison across Revisions A, B, and C, walk through the decomposed metrics, and share 1 to 2 real failure cases discovered and fixed during development.

# **Appendix A: Internship Competency Alignment & Learning Checklist**

## **Alignment with AI Engineer Intern Responsibilities**

Keep the project strictly to public sources and non-confidential profile details, and confirm approved APIs/tools before connecting any company accounts.

| Internship Responsibility | How Firstlight V1 Practices It |
| :---- | :---- |
| **GenAI & Agent Pipelines** | Structured LLM workflow (`/brief`), LangChain v1 create\_agent (`/ask`), tool calling, RAG, and time-aware semantic search. |
| **Data Ingestion & Semantic Prep** | RSS/Atom parsing, HTML cleaning, chunking (500/75), local Hugging Face embeddings, and ChromaDB indexing (plus PDF parsing as Stretch Goal \#1). |
| **Testing & Model Evaluation** | Frozen dataset, controlled A/B/C comparison, decomposed accuracy/faithfulness metrics in pandas, and error analysis. |
| **Integration & Reusable Code** | Modular async Python, decoupled FastAPI JSON service, and thin swappable Telegram client. |
| **Documentation & Version Control** | GitLab workflow (Issues, feature branches, Merge Requests), pytest unit tests, Swagger /docs, and clear README.md. |

## **Self-Check Questions to Master by Day 10**

* **Retrieval:** Why use 500-character chunks with 75-character overlap, and when is a SQLite query better than ChromaDB semantic search?  
* **Agents:** What happens inside LangChain when a model requests a tool, and why does /ask benefit from an agent loop while /brief works better as a workflow?  
* **Evaluation:** How do you separate a retrieval failure from a generation failure, and how do you tell whether personalization actually improved output quality?  
* **Engineering:** How does the system behave when one feed fails, when Telegram delivery breaks halfway through, or when a multi-step request could push spend over \$2.00?