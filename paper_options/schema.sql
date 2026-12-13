-- Options paper trading: the serving store the Streamlit app reads.
-- Every table here except quotes_latest and processed_events is derived from the fills topic
-- and can be rebuilt by replaying it (python -m paper_options rebuild).
--
-- Tenant isolation is enforced by row-level security, not only by application code:
--   * each tenant table has a policy matching tenant_id against the app.tenant_id setting;
--   * FORCE makes the policy apply to the table owner too;
--   * when app.tenant_id is not set, current_setting(..., true) is NULL or '' and no row
--     matches, so a query that forgets to set the tenant returns nothing (fails closed).
-- Superusers and roles with BYPASSRLS skip policies: the app and the consumers must connect
-- as an ordinary role (PostgresStore refuses to start otherwise).

CREATE TABLE IF NOT EXISTS accounts (
    tenant_id    text PRIMARY KEY CHECK (tenant_id <> ''),
    cash         numeric(18, 4) NOT NULL,
    realized_pnl numeric(18, 4) NOT NULL DEFAULT 0,
    updated_at   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS positions (
    tenant_id  text NOT NULL CHECK (tenant_id <> ''),
    contract   text NOT NULL,
    qty        integer NOT NULL,
    avg_cost   numeric(18, 4) NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, contract)
);

CREATE TABLE IF NOT EXISTS fills_log (
    tenant_id text NOT NULL CHECK (tenant_id <> ''),
    event_id  text NOT NULL,
    order_id  text NOT NULL,
    kind      text NOT NULL,             -- fill | rejected | reset
    contract  text NOT NULL DEFAULT '',
    side      text NOT NULL DEFAULT '',
    qty       integer NOT NULL DEFAULT 0,
    price     numeric(18, 4) NOT NULL DEFAULT 0,
    reason    text NOT NULL DEFAULT '',
    ts        timestamptz NOT NULL,
    seq       bigserial,
    PRIMARY KEY (tenant_id, event_id)
);

-- Which events each consumer has already applied. Written in the same transaction as the
-- change itself, so an event is applied exactly once even when Kafka delivers it twice.
CREATE TABLE IF NOT EXISTS processed_events (
    consumer   text NOT NULL,
    event_id   text NOT NULL,
    applied_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (consumer, event_id)
);

-- Shared market data, not tenant data.
CREATE TABLE IF NOT EXISTS quotes_latest (
    contract         text PRIMARY KEY,
    underlying       text NOT NULL,
    strike           numeric(18, 4) NOT NULL,
    expiry           date NOT NULL,
    option_type      text NOT NULL,
    bid              numeric(18, 4) NOT NULL,
    ask              numeric(18, 4) NOT NULL,
    underlying_price numeric(18, 4) NOT NULL,
    ts               timestamptz NOT NULL
);

ALTER TABLE accounts  ENABLE ROW LEVEL SECURITY;
ALTER TABLE accounts  FORCE ROW LEVEL SECURITY;
ALTER TABLE positions ENABLE ROW LEVEL SECURITY;
ALTER TABLE positions FORCE ROW LEVEL SECURITY;
ALTER TABLE fills_log ENABLE ROW LEVEL SECURITY;
ALTER TABLE fills_log FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_isolation ON accounts;
CREATE POLICY tenant_isolation ON accounts
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));

DROP POLICY IF EXISTS tenant_isolation ON positions;
CREATE POLICY tenant_isolation ON positions
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));

DROP POLICY IF EXISTS tenant_isolation ON fills_log;
CREATE POLICY tenant_isolation ON fills_log
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
