"""Wiring: build the bus and store from configuration.

Two backends:
  * "kafka": Kafka + Postgres. The price producer, fill engine, position consumer and quote
    cache run as separate processes (`python -m paper_options <service>`, or docker compose).
    The app only produces orders and reads Postgres.
  * "local": everything in one process, in memory, for trying the app with no infrastructure.
    `LocalRuntime.pump()` advances the services each time the dashboard refreshes. State is
    lost on restart. Tenants are still isolated: each view sees only its own tenant.
"""
from __future__ import annotations

import os
import threading
import time
from datetime import date

from .bus import InMemoryBus, KafkaBus
from .services import FillEngine, OrderService, PositionConsumer, PriceProducer, QuoteCache
from .store import InMemoryStore, PostgresStore


def kafka_config(settings: dict | None = None) -> dict:
    """librdkafka settings from a `[kafka]` table (Streamlit secrets) or KAFKA_* env vars."""
    settings = dict(settings or {})
    if not settings:
        settings["bootstrap.servers"] = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
        for env, key in (("KAFKA_SECURITY_PROTOCOL", "security.protocol"),
                         ("KAFKA_SASL_MECHANISM", "sasl.mechanism"),
                         ("KAFKA_SASL_USERNAME", "sasl.username"),
                         ("KAFKA_SASL_PASSWORD", "sasl.password")):
            if os.getenv(env):
                settings[key] = os.environ[env]
    return settings


class KafkaRuntime:
    def __init__(self, kafka_settings: dict, postgres_dsn: str):
        self.bus = KafkaBus(kafka_config(kafka_settings))
        self.store = PostgresStore(postgres_dsn)
        self.orders = OrderService(self.bus)

    def view(self, tenant_id: str):
        return self.store.view(tenant_id)

    def pump(self, new_prices: bool = True) -> None:
        """Nothing to do: the services run in their own processes."""


class LocalRuntime:
    def __init__(self, today: date | None = None, fill_at: str = "cross", tick_seconds: float = 1.0):
        self.bus = InMemoryBus()
        self.store = InMemoryStore()
        self.orders = OrderService(self.bus, today=today)
        self._prices = PriceProducer(self.bus)
        self._fills = FillEngine(self.bus, fill_at=fill_at, today=today)
        self._positions = PositionConsumer(self.bus, self.store)
        self._quotes = QuoteCache(self.bus, self.store)
        self._lock = threading.Lock()
        self._tick_seconds = tick_seconds
        self._last_tick = float("-inf")
        self.pump()

    def view(self, tenant_id: str):
        return self.store.view(tenant_id)

    def pump(self, new_prices: bool = True) -> None:
        """Advance the in-process services. Prices tick at most once per `tick_seconds`, however
        many sessions are refreshing."""
        with self._lock:
            if new_prices and time.monotonic() - self._last_tick >= self._tick_seconds:
                self._prices.step()
                self._last_tick = time.monotonic()
            self._quotes.step()
            self._fills.step()
            self._positions.step()


def build_runtime(secrets) -> KafkaRuntime | LocalRuntime:
    backend = (secrets.get("PAPER_BACKEND") or os.getenv("PAPER_BACKEND") or "local").lower()
    if backend == "kafka":
        dsn = secrets.get("PAPER_POSTGRES_DSN") or os.getenv("PAPER_POSTGRES_DSN")
        if not dsn:
            raise ValueError("PAPER_BACKEND is kafka but PAPER_POSTGRES_DSN is not set")
        return KafkaRuntime(dict(secrets.get("kafka", {})), dsn)
    if backend == "local":
        return LocalRuntime(fill_at=secrets.get("PAPER_FILL_AT", "cross"))
    raise ValueError(f"PAPER_BACKEND must be 'kafka' or 'local', got {backend!r}")
