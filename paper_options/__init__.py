"""Options paper trading: simulated calls and puts, with Kafka as the event log.

Kafka holds the facts (quotes, orders, fills). Consumers turn them into per-tenant state in
Postgres, where row-level security keeps every user to their own rows. The Streamlit app
(`options_app.py`) reads only Postgres and never consumes Kafka. No real money moves.

    price producer ──> market.quotes ──> fill engine (quote cache) ┐
    order service  ──> orders ───────────> fill engine ──> fills ──> position consumer ──> Postgres
                                                     market.quotes ──> quote cache ──────> Postgres
"""
