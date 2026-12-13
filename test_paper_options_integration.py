"""Options paper trading against real Postgres and Kafka.

Skipped unless these are set (CI sets them; see .github/workflows/tests.yml):
    PAPER_TEST_PG_DSN         ordinary role, e.g. postgresql://paper_app:paper_app@localhost:5432/paper
    PAPER_TEST_PG_ADMIN_DSN   BYPASSRLS role that owns the tables
    PAPER_TEST_KAFKA          bootstrap servers, e.g. localhost:9092
"""
import os
import time
import uuid

import pytest

from paper_options.auth import tenant_id_for
from paper_options.bus import InMemoryBus, KafkaBus
from paper_options.events import TOPIC_FILLS, FillEvent, from_json
from paper_options.pricing import QuoteSimulator
from paper_options.services import (FillEngine, OrderService, PositionConsumer, PriceProducer, QuoteCache,
                                    create_topics, rebuild)

PG_DSN = os.getenv("PAPER_TEST_PG_DSN")
PG_ADMIN_DSN = os.getenv("PAPER_TEST_PG_ADMIN_DSN")
KAFKA = os.getenv("PAPER_TEST_KAFKA")

needs_pg = pytest.mark.skipif(not (PG_DSN and PG_ADMIN_DSN), reason="PAPER_TEST_PG_DSN / _ADMIN_DSN not set")
needs_kafka = pytest.mark.skipif(not KAFKA, reason="PAPER_TEST_KAFKA not set")


def _tenants():
    run = uuid.uuid4().hex[:8]
    return tenant_id_for("test", f"alice-{run}"), tenant_id_for("test", f"bob-{run}")


@pytest.fixture
def pg():
    from paper_options.store import PostgresStore
    store = PostgresStore(PG_DSN, admin_dsn=PG_ADMIN_DSN)
    store.init_schema()
    store.reset_derived()
    return store


def _fill(tenant, contract="AAPL-20270115-C-230", side="BUY", qty=1, price=2.5, order_id=None):
    return FillEvent(tenant_id=tenant, order_id=order_id or str(uuid.uuid4()), kind="fill",
                     contract=contract, side=side, qty=qty, price=price)


# ------------------------------------------------------------------ Postgres

@needs_pg
def test_store_refuses_a_role_that_bypasses_rls():
    from paper_options.store import PostgresStore
    with pytest.raises(RuntimeError, match="bypasses row-level security"):
        PostgresStore(PG_ADMIN_DSN)


@needs_pg
def test_isolation_through_views(pg):
    a, b = _tenants()
    pg.apply_fill_event(_fill(a, qty=3))
    pg.apply_fill_event(_fill(b, contract="NVDA-20270115-P-140", qty=1))
    assert pg.view(a).positions()["contract"].tolist() == ["AAPL-20270115-C-230"]
    assert pg.view(b).positions()["contract"].tolist() == ["NVDA-20270115-P-140"]
    assert len(pg.view(a).history()) == 1
    assert pg.view(a).account()["cash"] == pytest.approx(100000 - 750)


@needs_pg
def test_rls_backstop_query_without_tenant_filter():
    import psycopg
    from paper_options.store import PostgresStore
    store = PostgresStore(PG_DSN, admin_dsn=PG_ADMIN_DSN)
    store.init_schema()
    a, b = _tenants()
    store.apply_fill_event(_fill(a))
    store.apply_fill_event(_fill(b))

    with psycopg.connect(PG_DSN) as conn:
        # No tenant set at all: nothing is visible, in any tenant table.
        for table in ("positions", "accounts", "fills_log"):
            assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0
        conn.rollback()

        # Tenant A set, and a query with no WHERE clause: only A's rows come back.
        with conn.transaction():
            conn.execute("SELECT set_config('app.tenant_id', %s, true)", (a,))
            tenants = {r[0] for r in conn.execute("SELECT tenant_id FROM positions").fetchall()}
            assert tenants == {a}

        # Tenant A set, writing a row for B: refused by the policy's WITH CHECK.
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            with conn.transaction():
                conn.execute("SELECT set_config('app.tenant_id', %s, true)", (a,))
                conn.execute("INSERT INTO positions (tenant_id, contract, qty, avg_cost) VALUES (%s, 'X', 1, 1)", (b,))

        # The setting is transaction-local: after the transaction, nothing is visible again.
        assert conn.execute("SELECT count(*) FROM positions").fetchone()[0] == 0


@needs_pg
def test_postgres_idempotency(pg):
    a, _ = _tenants()
    fill = _fill(a, qty=2)
    assert pg.apply_fill_event(fill) is True
    assert pg.apply_fill_event(fill) is False
    assert pg.view(a).positions()["qty"].tolist() == [2]
    assert len(pg.view(a).history()) == 1


@needs_pg
def test_postgres_rebuild_matches(pg):
    bus = InMemoryBus()
    prices = PriceProducer(bus, QuoteSimulator(seed=5))
    prices.step()
    QuoteCache(bus, pg).step()
    orders, fills, positions = OrderService(bus), FillEngine(bus), PositionConsumer(bus, pg)
    chain = [c.symbol for c in prices.simulator.chain]
    a, b = _tenants()
    for i, (tenant, side, qty) in enumerate([(a, "BUY", 3), (b, "SELL", 2), (a, "SELL", 1), (b, "BUY", 5)]):
        orders.submit(tenant, chain[i % 3], side, qty)
        prices.step()
        fills.step()
        positions.step()
    orders.reset(b)
    orders.submit(b, chain[4], "BUY", 1)
    fills.step()
    positions.step()

    before = pg.snapshot()
    assert {a, b} <= set(before)
    assert rebuild(bus, pg, timeout=0, max_idle_polls=1) == before
    assert not pg.view(a).quotes().empty


# ------------------------------------------------------------------ Kafka (+ Postgres when available)

def _wait(predicate, step, seconds=60):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        step()
        if predicate():
            return True
    return False


@needs_kafka
def test_kafka_end_to_end():
    from paper_options.store import InMemoryStore, PostgresStore
    config = {"bootstrap.servers": KAFKA}
    create_topics(config)
    bus = KafkaBus(config)
    if PG_DSN and PG_ADMIN_DSN:
        store = PostgresStore(PG_DSN, admin_dsn=PG_ADMIN_DSN)
        store.init_schema()
    else:
        store = InMemoryStore()

    prices = PriceProducer(bus, QuoteSimulator(seed=9))
    prices.step()
    # Contracts with a real bid, so a market sell can fill (far out-of-the-money ones bid 0).
    liquid = [q for q in QuoteSimulator(seed=9).tick() if q.bid >= 1.0]
    # Own consumer groups per run, so a run never waits on members a crashed earlier run left
    # behind. A new group starts from the earliest offset, so old orders are processed again;
    # they produce fills with the same event_ids, which the position consumer drops.
    run = uuid.uuid4().hex[:8]
    fills = FillEngine(bus, group_id=f"fill-engine-{run}")
    positions = PositionConsumer(bus, store, group_id=f"position-consumer-{run}")
    orders = OrderService(bus)
    a, b = _tenants()
    call = next(q.contract for q in liquid if q.option_type == "C")
    put = next(q.contract for q in liquid if q.option_type == "P")

    orders.submit(a, call, "BUY", 2)
    orders.submit(b, put, "BUY", 1)
    for _ in range(3):  # open and close quickly: must end flat
        orders.submit(a, put, "BUY", 1)
        orders.submit(a, put, "SELL", 1)

    def step():
        fills.step(timeout=0.2)
        positions.step(timeout=0.2)

    def settled():
        return (len(store.view(a).history()) == 7 and len(store.view(b).history()) == 1)

    try:
        _check_kafka_flow(bus, store, fills, positions, a, b, call, put, settled, step)
    finally:
        positions.consumer.close()
        fills.close()

    # Rebuild from offset 0 reproduces the live state. Compared for this run's tenants only:
    # the database may also hold tenants from the Postgres-only tests, whose fills never went
    # through Kafka.
    before = store.snapshot()
    after = rebuild(bus, store, timeout=1.0)
    assert {t: after.get(t) for t in (a, b)} == {t: before[t] for t in (a, b)}


def _check_kafka_flow(bus, store, fills, positions, a, b, call, put, settled, step):
    assert _wait(settled, step, seconds=90), "orders did not flow through Kafka within 90 s"
    hist = store.view(a).history()
    assert set(hist["kind"]) == {"fill"}, hist
    assert store.view(a).positions()[["contract", "qty"]].values.tolist() == [[call, 2]]
    assert store.view(b).positions()[["contract", "qty"]].values.tolist() == [[put, 1]]

    # Redeliver A's first fill: the position does not change.
    peek = bus.consumer([TOPIC_FILLS], f"peek-{uuid.uuid4()}", from_beginning=True)
    first = None
    deadline = time.monotonic() + 30
    while first is None and time.monotonic() < deadline:
        msg = peek.poll(1.0)
        if msg and from_json(FillEvent, msg.value).tenant_id == a:
            first = msg
    peek.close()
    assert first is not None
    producer = bus.producer()
    producer.produce(TOPIC_FILLS, a, first.value)
    producer.flush()
    for _ in range(10):
        positions.step(timeout=0.3)
    assert store.view(a).positions()["qty"].tolist() == [2]
