"""The four moving parts around the log, each usable as a loop or one step at a time.

  PriceProducer     simulator -> market.quotes                     (keyed by contract)
  OrderService      UI        -> orders                            (keyed by tenant_id)
  FillEngine        orders + latest quotes -> fills                (keyed by tenant_id)
  PositionConsumer  fills -> Postgres positions, accounts, history (dedupe on event_id)
  QuoteCache        market.quotes -> Postgres quotes_latest        (for the chain and marks)

Keying orders and fills by tenant_id puts one user's events on one partition, so their fills
apply in the order they were placed. `step()` methods process what is available and return,
which is how the tests and the in-process demo drive them; `run()` loops forever.
"""
from __future__ import annotations

import time
from datetime import date

from .events import (TOPIC_FILLS, TOPIC_ORDERS, TOPIC_QUOTES, Contract, FillEvent, OrderEvent, Quote,
                     from_json, to_json)
from .pricing import QuoteSimulator

MAX_ORDER_QTY = 100


class PriceProducer:
    def __init__(self, bus, simulator: QuoteSimulator | None = None):
        self.producer = bus.producer()
        self.simulator = simulator or QuoteSimulator()

    def step(self) -> int:
        quotes = self.simulator.tick()
        for q in quotes:
            self.producer.produce(TOPIC_QUOTES, q.contract, to_json(q))
        self.producer.flush()
        return len(quotes)

    def run(self, interval: float = 1.0) -> None:
        while True:
            self.step()
            time.sleep(interval)


class OrderRejected(ValueError):
    """The order failed validation and was never sent."""


class OrderService:
    """The thin service the UI calls. tenant_id comes from the signed-in session, never a form field."""

    def __init__(self, bus, today: date | None = None):
        self.producer = bus.producer()
        self.today = today

    def submit(self, tenant_id: str, contract: str, side: str, qty: int) -> OrderEvent:
        if not tenant_id:
            raise OrderRejected("Not signed in")
        try:
            parsed = Contract.parse(contract)
        except ValueError as e:
            raise OrderRejected(str(e)) from e
        if parsed.expiry < (self.today or date.today()):
            raise OrderRejected(f"{contract} has expired")
        if side not in ("BUY", "SELL"):
            raise OrderRejected("Side must be BUY or SELL")
        if not isinstance(qty, int) or isinstance(qty, bool) or not 1 <= qty <= MAX_ORDER_QTY:
            raise OrderRejected(f"Quantity must be a whole number from 1 to {MAX_ORDER_QTY}")
        order = OrderEvent(tenant_id=tenant_id, contract=contract, side=side, qty=qty)
        self._send(order)
        return order

    def reset(self, tenant_id: str) -> OrderEvent:
        """Reset to starting cash. Sent through the log like an order, so a replay reproduces it."""
        if not tenant_id:
            raise OrderRejected("Not signed in")
        order = OrderEvent(tenant_id=tenant_id, kind="reset")
        self._send(order)
        return order

    def _send(self, order: OrderEvent) -> None:
        self.producer.produce(TOPIC_ORDERS, order.tenant_id, to_json(order))
        self.producer.flush()


class FillEngine:
    """Fills market orders against the latest simulated quote.

    Pricing: a buy fills at the ask and a sell at the bid (the order crosses the spread), which is
    what a market order does in a real market. `fill_at="mid"` fills both at the midpoint.

    Quotes are kept in memory, rebuilt on startup by reading market.quotes from the beginning
    (a compacted topic holds the last quote per contract). The order offset is committed only
    after the fill is flushed; if the engine dies in between, the order is processed again and
    produces a fill with the same event_id, which the position consumer drops.
    """

    GROUP = "fill-engine"

    def __init__(self, bus, fill_at: str = "cross", today: date | None = None, group_id: str | None = None):
        if fill_at not in ("cross", "mid"):
            raise ValueError("fill_at must be 'cross' or 'mid'")
        self.fill_at = fill_at
        self.today = today
        self.quotes: dict[str, Quote] = {}
        group = group_id or self.GROUP
        self.orders = bus.consumer([TOPIC_ORDERS], group)
        # Quote cache: no committed offsets; every start reads the topic from the beginning.
        self.quote_feed = bus.consumer([TOPIC_QUOTES], f"{group}-quotes", from_beginning=True)
        self.producer = bus.producer()
        self._warm = False

    def warm_up(self, max_seconds: float = 30.0) -> None:
        """Read market.quotes up to its end before filling anything, so the first orders after
        a start see current quotes instead of being rejected for want of one."""
        deadline = time.monotonic() + max_seconds
        while time.monotonic() < deadline:
            msg = self.quote_feed.poll(0.5)
            if msg is not None:
                q = from_json(Quote, msg.value)
                self.quotes[q.contract] = q
            elif self.quote_feed.at_end():
                break
        self._warm = True

    def _drain_quotes(self, timeout: float = 0.0) -> None:
        while (msg := self.quote_feed.poll(timeout)) is not None:
            q = from_json(Quote, msg.value)
            self.quotes[q.contract] = q

    def fill_for(self, order: OrderEvent) -> FillEvent:
        base = dict(tenant_id=order.tenant_id, order_id=order.event_id, contract=order.contract,
                    side=order.side, qty=order.qty)
        if order.kind == "reset":
            return FillEvent(tenant_id=order.tenant_id, order_id=order.event_id, kind="reset")
        quote = self.quotes.get(order.contract)
        if quote is None:
            return FillEvent(**base, kind="rejected", reason="No quote for this contract")
        if date.fromisoformat(quote.expiry) < (self.today or date.today()):
            return FillEvent(**base, kind="rejected", reason="Contract has expired")
        if self.fill_at == "mid":
            price = quote.mid
        else:
            price = quote.ask if order.side == "BUY" else quote.bid
        if price <= 0:
            return FillEvent(**base, kind="rejected", reason="No bid for this contract")
        return FillEvent(**base, kind="fill", price=price)

    def step(self, timeout: float = 0.0, max_orders: int = 500) -> int:
        if not self._warm:
            self.warm_up()
        self._drain_quotes()
        handled = 0
        while handled < max_orders and (msg := self.orders.poll(timeout)) is not None:
            self._drain_quotes()
            fill = self.fill_for(from_json(OrderEvent, msg.value))
            self.producer.produce(TOPIC_FILLS, fill.tenant_id, to_json(fill))
            self.producer.flush()
            self.orders.commit(msg)
            handled += 1
        return handled

    def run(self) -> None:
        while True:
            self.step(timeout=0.5)

    def close(self) -> None:
        self.orders.close()
        self.quote_feed.close()


class PositionConsumer:
    """Applies fills to the store. Dedupe and the state change share one transaction."""

    GROUP = "position-consumer"

    def __init__(self, bus, store, group_id: str | None = None, from_beginning: bool = False):
        self.store = store
        self.consumer = bus.consumer([TOPIC_FILLS], group_id or self.GROUP, from_beginning=from_beginning)

    def step(self, timeout: float = 0.0, max_events: int = 500) -> int:
        """Process what is available; return how many messages were read (duplicates included)."""
        seen = 0
        for _ in range(max_events):
            msg = self.consumer.poll(timeout)
            if msg is None:
                break
            self.store.apply_fill_event(from_json(FillEvent, msg.value))
            self.consumer.commit(msg)
            seen += 1
        return seen

    def run(self) -> None:
        while True:
            self.step(timeout=0.5)


class QuoteCache:
    """Keeps quotes_latest current for the options chain and for marking positions."""

    GROUP = "quote-cache"

    def __init__(self, bus, store):
        self.store = store
        self.consumer = bus.consumer([TOPIC_QUOTES], self.GROUP)

    def step(self, timeout: float = 0.0, max_events: int = 5000) -> int:
        batch, last = {}, None
        for _ in range(max_events):
            msg = self.consumer.poll(timeout)
            if msg is None:
                break
            q = from_json(Quote, msg.value)
            batch[q.contract] = q
            last = msg
        if batch:
            if hasattr(self.store, "upsert_quotes"):
                self.store.upsert_quotes(list(batch.values()))
            else:
                for q in batch.values():
                    self.store.upsert_quote(q)
        if last is not None:
            # Quotes are latest-wins, so committing only the last offset is enough: a replay of
            # an earlier batch is overwritten by later quotes.
            self.consumer.commit(last)
        return len(batch)

    def run(self) -> None:
        while True:
            self.step(timeout=0.5)


def rebuild(bus, store, timeout: float = 1.0, max_idle_polls: int = 30) -> dict:
    """Drop the derived tables and replay the fills topic from offset 0, then return the new
    snapshot. Stop the live PositionConsumer first; when it restarts, it skips what the replay
    already applied (same event_ids).

    Stops once every partition reports its end, or after `max_idle_polls` empty polls in a row
    (an empty topic never reports an end).
    """
    store.reset_derived()
    replay = PositionConsumer(bus, store, group_id=f"position-rebuild-{time.time_ns()}", from_beginning=True)
    idle = 0
    try:
        while idle < max_idle_polls:
            if replay.step(timeout=timeout):
                idle = 0
            elif replay.consumer.at_end():
                break
            else:
                idle += 1
    finally:
        replay.consumer.close()
    return store.snapshot()


# Topic settings. orders and fills are the record of what happened: kept forever so positions
# can be rebuilt from offset 0. market.quotes is compacted to the last quote per contract,
# which is what the fill engine reads on startup.
TOPIC_CONFIGS = {
    TOPIC_QUOTES: {"cleanup.policy": "compact", "min.compaction.lag.ms": "60000"},
    TOPIC_ORDERS: {"retention.ms": "-1"},
    TOPIC_FILLS: {"retention.ms": "-1"},
}


def create_topics(kafka_settings: dict, partitions: int = 3, replication: int = 1) -> list[str]:
    from confluent_kafka.admin import AdminClient, NewTopic
    admin = AdminClient(kafka_settings)
    existing = set(admin.list_topics(timeout=10).topics)
    new = [NewTopic(name, num_partitions=partitions, replication_factor=replication, config=config)
           for name, config in TOPIC_CONFIGS.items() if name not in existing]
    for name, future in (admin.create_topics(new) if new else {}).items():
        future.result()
    return [t.topic for t in new]
