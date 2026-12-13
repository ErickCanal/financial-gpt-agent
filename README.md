# Financial GPT Agent

> **Educational only, not financial advice.**

A stock analysis tool that gives you a **deterministic** BUY / SELL / HOLD signal from
technical indicators — and uses an LLM only to *explain* the signal, never to make the call.

## Why this design

The original version (`financial_gpt_alpha_app.py`) handed price data to GPT-4 and asked
"should I invest?" — letting a non-deterministic language model own the trading decision.
That's untestable and unpredictable: the same inputs could yield different recommendations.

This refactor **rips the decision out of the LLM** into a pure, testable `evaluate()` function.
The LLM is demoted to what it's actually good at: writing readable narrative context around a
decision that's already been made by transparent rules.

```
main_app.py (Streamlit UI)
   │
   └─ AgentController.run(symbol, question)
         ├─ FinanceDataTool.fetch_stock_data()  → DataFrame + SMA20/SMA50
         ├─ Evaluator.evaluate(df)              → Signal(action, confidence, reasons)   ← deterministic
         └─ LLMClient.generate(..., signal)     → narrative text                        ← explanation only
```

## The decision rules

The signal is computed from two simple moving-average (SMA) comparisons:

| Price vs SMA20 | SMA20 vs SMA50 | Signal | Confidence |
|----------------|----------------|--------|------------|
| Above (bullish) | Above (golden cross) | **BUY** | 80% |
| Below (bearish) | Below (death cross) | **SELL** | 80% |
| Mixed signals | | **HOLD** | 50% |

Every signal includes human-readable `reasons` explaining exactly why it fired.

## Project layout

| File | Layer | Responsibility |
|------|-------|----------------|
| `finance_tools.py` | Data | Fetch Alpha Vantage data, compute SMA20/SMA50 |
| `evaluator.py` | Decision | Deterministic BUY/SELL/HOLD logic (no LLM) |
| `llm_client.py` | Narrative | Multi-provider LLM, generates context only |
| `agent_controller.py` | Orchestration | Wires the pipeline together |
| `main_app.py` | UI | Streamlit front end, one ticker at a time |
| `graph.py` | Orchestration | LangGraph version: several tickers in parallel, ranking, run history |
| `graph_app.py` | UI | Streamlit watchlist front end for the LangGraph version |
| `paper_options/` | Options paper trading | Kafka services, Postgres store with row-level security, P&L, assistant |
| `options_app.py` | UI | Streamlit front end for options paper trading, one sandbox per signed-in user |

## Setup

### 1. Install dependencies

Requires Python 3.11 or newer.

```bash
pip install -r requirements.txt
```

### 2. Configure secrets

Create `.streamlit/secrets.toml` (already gitignored — never commit it):

```toml
APP_PASSWORD = "your_password"
ALPHA_VANTAGE_KEY = "your_alpha_vantage_key"

# At least one LLM provider is required. They're tried in this order
# as a fallback chain — if one hits a quota/outage, the next is used.
OPENAI_API_KEY    = "sk-..."
ANTHROPIC_API_KEY = "sk-ant-..."
DEEPSEEK_API_KEY  = "sk-..."
MISTRAL_API_KEY   = "..."
```

| Key | Where to get it |
|-----|-----------------|
| Alpha Vantage | https://www.alphavantage.co/support/#api-key (free) |
| OpenAI | https://platform.openai.com/account/api-keys |
| Anthropic (Claude) | https://console.anthropic.com/account/keys |
| Deepseek | https://platform.deepseek.com/api_keys |
| Mistral | https://console.mistral.ai/api-keys/ |

## Run

```bash
streamlit run main_app.py
```

Enter your password, type a stock symbol (e.g. `AAPL`), ask a question, and click **Analyze**.

### Watchlist version (LangGraph)

```bash
streamlit run graph_app.py
```

Enter up to five tickers (e.g. `AAPL, MSFT, NVDA`). The graph fetches and evaluates each ticker in
parallel, ranks the signals (BUY first, then by confidence), and makes one LLM call to explain the
result. Each browser session is a conversation: earlier runs appear in the sidebar, are given to the
LLM as context, and any signal that changed since the last run is flagged (e.g. `HOLD -> BUY`).
History is kept in memory, so it resets when the app restarts.

```
prepare -> analyze_ticker (one per ticker, in parallel) -> rank -> explain -> record
```

As in the single-ticker app, the rules decide and the LLM only explains: if every LLM provider
fails, the run still returns its signals.

## Options paper trading (Kafka, per-user tenants)

A multi-user sandbox for trading simulated calls and puts. Each signed-in user gets their own
account with $100,000 of play money and sees only their own orders, positions and P&L.
**Prices are simulated and no real money moves.**

Kafka is the event log; a consumer turns it into per-tenant state in Postgres; Streamlit reads
only Postgres:

```
price producer ─> market.quotes ─┬─> fill engine (quote cache)
                                 └─> quote cache ─────────────────> Postgres quotes_latest
options_app.py ─> order service ─> orders ─> fill engine ─> fills ─> position consumer ─> Postgres
      ▲                                                                                     │
      └──────────────── reads positions, cash, history (row-level security) ◄──────────────┘
```

| Topic | Key | Holds | Retention |
|-------|-----|-------|-----------|
| `market.quotes` | contract | bid, ask, underlying price | compacted (last quote per contract) |
| `orders` | tenant_id | market orders and sandbox resets | forever |
| `fills` | tenant_id | fills, rejections, resets | forever |

How the design meets the plan's requirements:

- **Tenant isolation.** The tenant id is derived from the sign-in (identity provider and subject),
  never from a form field. In Postgres every tenant table has a row-level-security policy on
  `app.tenant_id`, forced for the table owner too. A query that forgets to set the tenant returns
  no rows. `PostgresStore` refuses to start with a role that bypasses RLS.
- **Idempotency.** Every event has an `event_id`. A fill's id is derived from its order's id, so
  reprocessing an order produces the same fill id. The position consumer records each id in
  `processed_events` in the same transaction as the position change, so a redelivered fill
  applies once. Consumers commit offsets only after the work is done (at-least-once delivery,
  effectively-once result).
- **Ordering.** Orders and fills are keyed by tenant_id, so one user's events stay on one
  partition and apply in the order they were placed.
- **Rebuildability.** Positions, cash and history are derived from the `fills` topic.
  `python -m paper_options rebuild` truncates them and replays `fills` from offset 0; the result
  matches the live state exactly.
- **The LLM explains, pandas computes.** The assistant receives the account's numbers, computed
  in pandas from the user's own tenant view, and is told to quote only those. The app shows the
  computed figures beside the answer. If every LLM provider fails, the figures still show.

Decisions on the plan's open questions (each easy to change):

| Question | v1 decision |
|----------|-------------|
| Price source | Synthetic replay: a seeded random walk for AAPL, MSFT, NVDA and SPY, priced with Black-Scholes. A historical file or delayed feed replaces `QuoteSimulator.tick()` only. |
| Fill price | Market orders cross the spread: buy at the ask, sell at the bid. Set `PAPER_FILL_AT = "mid"` to fill at the midpoint. A contract with no bid cannot be sold. |
| Kafka hosting | Self-hosted with `docker compose` for development. Any managed Kafka works through the `[kafka]` secrets table (SASL settings pass straight to librdkafka). |
| Auth | Streamlit's built-in OIDC sign-in (`[auth]` secrets, `st.login`). A `[paper_users]` table of usernames and passwords is accepted for local demos. |
| Expiry | Orders on expired contracts are rejected. Expired positions stay on the books, flagged, marked at their last quote; they are not exercised or settled in v1. A sandbox reset clears them. |

### Try it without any infrastructure

The `local` backend runs every service in the Streamlit process, in memory (state resets on
restart). Add users to `.streamlit/secrets.toml`:

```toml
[paper_users]
alice = "choose-a-password"
bob = "another-password"
```

```bash
streamlit run options_app.py
```

### Run it with Kafka and Postgres

```bash
docker compose up -d --build   # Kafka, Postgres, tables, topics, and the four services
```

Then point the app at them in `.streamlit/secrets.toml` and run `streamlit run options_app.py`:

```toml
PAPER_BACKEND = "kafka"
PAPER_POSTGRES_DSN = "postgresql://paper_app:paper_app@localhost:5432/paper"

[kafka]
"bootstrap.servers" = "localhost:9094"

# Sign-in: an identity provider (see Streamlit's st.login docs) ...
# [auth]
# redirect_uri = "http://localhost:8501/oauth2callback"
# cookie_secret = "..."
# client_id = "..."
# client_secret = "..."
# server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
# ... or [paper_users] as above, for local use.
```

The app connects as `paper_app`, an ordinary role that row-level security applies to. Only
`init-db` and `rebuild` use `paper_admin` (BYPASSRLS). Change the passwords in
`paper_options/roles.sql` and `docker-compose.yml` before running anywhere shared.

To run a service by hand (for example against a managed cluster), see
`python -m paper_options --help`: `init-db`, `create-topics`, `prices`, `fills`, `positions`,
`quotes`, `rebuild`. Stop the `positions` service before a rebuild.


## Test

```bash
pip install -r requirements-dev.txt
python -m pytest -v
```

The suite covers the decision logic, data-layer error handling, both orchestrators, and the
options sandbox (ledger math, fill rules, and the plan's acceptance tests: isolation,
idempotency, rebuild, ordering, assistant grounding). External calls are mocked or replaced by
in-memory stand-ins, so it runs offline in a couple of seconds and consumes no API quota.

`test_paper_options_integration.py` runs the isolation, RLS-backstop, idempotency and rebuild
tests against real Postgres and Kafka. It is skipped unless `PAPER_TEST_PG_DSN`,
`PAPER_TEST_PG_ADMIN_DSN` and `PAPER_TEST_KAFKA` are set.

CI runs the unit suite on every push/PR across Python 3.11–3.12, and the integration tests
against Postgres 16 and Kafka 4.3 service containers (see `.github/workflows/tests.yml`).

## Multi-provider fallback

`LLMClient` accepts keys for up to four providers and tries them in order
(OpenAI → Claude → Deepseek → Mistral). If a provider fails — quota exceeded, outage, bad key —
it transparently falls back to the next one. You only need one key for the app to work; add more
for resilience.

## Disclaimer

This is an educational/analytical tool. The signals are based on simple moving-average crossovers
and are **not** financial advice. Do your own research before making investment decisions.
