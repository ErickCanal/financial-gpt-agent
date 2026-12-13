"""Event schemas for the three Kafka topics, plus option contract identifiers.

Every event is a small dataclass that round-trips through JSON. Orders and fills carry a
unique `event_id`, which consumers use to drop duplicates. A fill's id is derived from the
id of the order it answers, so a fill engine that processes the same order twice emits the
same fill twice, and the position consumer applies it once.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone

TOPIC_QUOTES = "market.quotes"
TOPIC_ORDERS = "orders"
TOPIC_FILLS = "fills"

CONTRACT_MULTIPLIER = 100  # one equity option contract covers 100 shares

# Namespace for deterministic ids: uuid5(namespace, order_event_id) gives the fill's id.
_FILL_NAMESPACE = uuid.UUID("6f1d2c3a-7b8e-4c5d-9e0f-a1b2c3d4e5f6")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def new_event_id() -> str:
    return str(uuid.uuid4())


def fill_id_for(order_event_id: str) -> str:
    return str(uuid.uuid5(_FILL_NAMESPACE, order_event_id))


@dataclass(frozen=True)
class Contract:
    underlying: str
    expiry: date
    option_type: str  # "C" or "P"
    strike: float

    @property
    def symbol(self) -> str:
        strike = f"{self.strike:g}"
        return f"{self.underlying}-{self.expiry:%Y%m%d}-{self.option_type}-{strike}"

    @classmethod
    def parse(cls, symbol: str) -> "Contract":
        try:
            underlying, expiry, option_type, strike = symbol.split("-")
            parsed = cls(underlying, datetime.strptime(expiry, "%Y%m%d").date(), option_type, float(strike))
        except ValueError as e:
            raise ValueError(f"Not a contract symbol: {symbol!r}") from e
        if parsed.option_type not in ("C", "P"):
            raise ValueError(f"Option type must be C or P: {symbol!r}")
        return parsed


@dataclass
class Quote:
    contract: str
    underlying: str
    strike: float
    expiry: str  # ISO date
    option_type: str
    bid: float
    ask: float
    underlying_price: float
    ts: str = field(default_factory=now_iso)

    @property
    def mid(self) -> float:
        return round((self.bid + self.ask) / 2, 4)


@dataclass
class OrderEvent:
    """A request to trade, or a request to reset the sandbox (`kind="reset"`)."""
    tenant_id: str
    kind: str = "order"  # "order" | "reset"
    contract: str = ""
    side: str = ""  # "BUY" | "SELL"
    qty: int = 0
    event_id: str = field(default_factory=new_event_id)
    ts: str = field(default_factory=now_iso)


@dataclass
class FillEvent:
    """What happened to an order: filled, rejected, or a reset that was applied."""
    tenant_id: str
    order_id: str
    kind: str  # "fill" | "rejected" | "reset"
    contract: str = ""
    side: str = ""
    qty: int = 0
    price: float = 0.0
    reason: str = ""
    event_id: str = ""
    ts: str = field(default_factory=now_iso)

    def __post_init__(self):
        if not self.event_id:
            self.event_id = fill_id_for(self.order_id)


def to_json(event) -> bytes:
    return json.dumps(asdict(event), sort_keys=True).encode()


def from_json(cls, raw: bytes | str | dict):
    data = raw if isinstance(raw, dict) else json.loads(raw)
    return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
