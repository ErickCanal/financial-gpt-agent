# Changelog

All notable changes to this project are documented here.
Format loosely follows [Keep a Changelog](https://keepachangelog.com/).

## [1.2] Options paper trading

### Added
- **Options paper trading** (`paper_options/`, `options_app.py`): simulated single-leg calls and
  puts with market orders, positions, cash, and realized and unrealized P&L per user.
  - Kafka as the event log: `market.quotes` (compacted), `orders` and `fills` (kept forever),
    keyed by tenant_id so each user's events stay in order.
  - Price producer (seeded Black-Scholes simulation), order service, fill engine (buy at the
    ask, sell at the bid, or the midpoint), position consumer and quote cache.
  - Postgres serving store with row-level security on tenant_id, forced for the owner; queries
    without a tenant return nothing. The store refuses roles that bypass RLS.
  - Idempotent consumers (`processed_events` written in the same transaction as the change) and
    a `rebuild` command that replays `fills` from offset 0.
  - Sign-in through Streamlit's OIDC support, or a local username table for demos; the tenant id
    is derived from the sign-in only.
  - Portfolio assistant: pandas computes every figure; the LLM only explains them.
  - `local` backend that runs everything in memory in the Streamlit process, for trying the app
    without Kafka or Postgres.
  - `docker-compose.yml` and `Dockerfile` for Kafka, Postgres and the services.
- 39 tests: 33 in memory, and 6 integration tests against real Postgres and Kafka (skipped unless
  configured). CI runs the integration tests against Postgres 16 and Kafka 4.3.

### Changed
- Requires `confluent-kafka>=2.12` and `psycopg[binary]>=3.2`.

## [1.1] LangGraph watchlist (tag `v1.1-langgraph`)

### Added
- **LangGraph version** (`graph.py`, `graph_app.py`): analyzes up to five tickers in parallel
  (one `Send` per ticker), ranks the signals, and makes one LLM call to explain them. A
  checkpointer keeps each conversation's earlier runs, which are shown in the sidebar, passed to
  the LLM as context, and used to flag signals that changed since the last run.
- `LLMClient.complete()` to send a ready-made prompt through the provider fallback chain.
- 13 tests (11 for the graph, 2 for the data layer). The suite now has 29.

### Changed
- `FinanceDataTool` spaces requests 1.2 seconds apart, safely across threads, to stay inside
  Alpha Vantage's free-tier limit, and reports the `Information` response as a rate limit.
- Requires `streamlit>=1.68` and `langgraph>=1.3`.

## [1.0] Single ticker (tag `v1.0-single-ticker`)

### Added
- **Layered architecture** replacing the original monolith. The buy/sell decision was
  extracted from the LLM into a deterministic `Evaluator.evaluate()` function:
  - `finance_tools.py` — Alpha Vantage data fetch + SMA20/SMA50 computation
  - `evaluator.py` — deterministic BUY/SELL/HOLD signal from SMA crossover rules
  - `llm_client.py` — LLM client that generates *narrative context only*
  - `agent_controller.py` — orchestrator wiring fetch → evaluate → narrate
  - `main_app.py` — new Streamlit entry point with signal badge, chart, and narrative
- **Multi-provider LLM fallback** in `llm_client.py`. Supports OpenAI, Claude (Anthropic),
  Deepseek, and Mistral, tried in order so a quota error on one provider no longer breaks
  the app.
- **Test suite** (15 tests) covering the decision logic, data-layer error handling, and
  orchestration. All external calls are mocked; runs offline with no API keys.
  - Includes a regression guard asserting the LLM receives the pre-computed signal and
    never makes the decision itself.
- **CI**: GitHub Actions workflow running pytest on push/PR across Python 3.11–3.12.
- `requirements.txt` / `requirements-dev.txt` dependency manifests.
- `.gitignore` excluding secrets and Python caches.
- `README.md` documenting architecture, setup, decision rules, and usage.

### Changed
- LLM role redefined: previously owned the buy/sell recommendation; now only explains a
  signal that deterministic rules have already produced.

### Security
- Require `pillow>=13.0.0` to fix CVE-2026-128067 (high) and CVE-2026-128066 (medium).
  Pillow isn't imported by this project; it's a dependency of Streamlit, which allows
  versions below 14.
- Require `h11>=0.16.0`. Earlier versions parse line endings in chunked request bodies
  too leniently, which can allow HTTP request smuggling behind a buggy proxy. h11 isn't
  imported by this project; it comes in through the LLM SDKs' HTTP client (httpx and
  httpcore).
- Dropped Python 3.10 support: Pillow 13 requires Python 3.11 or newer, so there's no
  patched Pillow for 3.10 (which reached end of life in October 2026). CI now tests
  3.11 and 3.12.

### Notes
- The original `financial_gpt_alpha_app.py` is retained unchanged for comparison.
- Known issue: the OpenAI key on the maintainer's account has hit a quota limit
  (`insufficient_quota`). The multi-provider fallback exists partly to work around this —
  add an Anthropic, Deepseek, or Mistral key to keep the app functional.
