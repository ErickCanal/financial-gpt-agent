"""Options paper trading: the acceptance tests from the plan, run in memory.

Postgres and Kafka versions of the isolation, RLS, idempotency and rebuild tests are in
test_paper_options_integration.py; they run when those services are available.
"""
from datetime import date
from decimal import Decimal
from unittest.mock import MagicMock

import pytest

from paper_options.assistant import PortfolioAssistant
from paper_options.auth import check_local_password, tenant_id_for
from paper_options.bus import InMemoryBus
from paper_options.events import (TOPIC_FILLS, TOPIC_ORDERS, Contract, FillEvent, OrderEvent, Quote,
                                  fill_id_for, from_json, to_json)
from paper_options.ledger import STARTING_CASH, Account, Position, apply_fill
from paper_options.portfolio import snapshot
from paper_options.pricing import QuoteSimulator, black_scholes, monthly_expiries
from paper_options.services import (FillEngine, OrderRejected, OrderService, PositionConsumer, PriceProducer,
                                    QuoteCache, rebuild)
from paper_options.store import InMemoryStore

TODAY = date(2026, 12, 14)
A = tenant_id_for("local", "alice")
B = tenant_id_for("local", "bob")


class Sandbox:
    """All services wired to one in-memory bus and store, advanced by hand."""

    def __init__(self, fill_at="cross"):
        self.bus = InMemoryBus()
        self.store = InMemoryStore()
        self.prices = PriceProducer(self.bus, QuoteSimulator(today=TODAY, seed=1))
        self.orders = OrderService(self.bus, today=TODAY)
        self.quote_cache = QuoteCache(self.bus, self.store)
        self.prices.step()
        self.quote_cache.step()
        self.fills = FillEngine(self.bus, fill_at=fill_at, today=TODAY)
        self.positions = PositionConsumer(self.bus, self.store)

    def settle(self):
        self.quote_cache.step()
        self.fills.step()
        self.positions.step()

    def contract(self, underlying="AAPL", option_type="C"):
        return next(c.symbol for c in self.prices.simulator.chain
                    if c.underlying == underlying and c.option_type == option_type)

    def quote(self, contract):
        return self.fills.quotes[contract]


# ------------------------------------------------------------------ ledger

def test_buy_then_sell_realizes_pnl_and_restores_cash_math():
    pos, acct = apply_fill(Position(), Account(), "BUY", 2, "3.10")
    assert (pos.qty, pos.avg_cost) == (2, Decimal("3.1000"))
    assert acct.cash == STARTING_CASH - Decimal("620")
    pos, acct = apply_fill(pos, acct, "SELL", 2, "3.60")
    assert pos.qty == 0
    assert acct.realized_pnl == Decimal("100.0000")
    assert acct.cash == STARTING_CASH + Decimal("100")


def test_adding_blends_average_cost():
    pos, acct = apply_fill(Position(), Account(), "BUY", 1, "2.00")
    pos, acct = apply_fill(pos, acct, "BUY", 3, "4.00")
    assert pos.qty == 4
    assert pos.avg_cost == Decimal("3.5000")


def test_short_then_cover_and_flip():
    pos, acct = apply_fill(Position(), Account(), "SELL", 2, "5.00")  # sell to open
    assert pos.qty == -2 and acct.cash == STARTING_CASH + Decimal("1000")
    pos, acct = apply_fill(pos, acct, "BUY", 3, "4.00")  # cover 2, open 1 long
    assert acct.realized_pnl == Decimal("200.0000")  # (5 - 4) x 2 x 100
    assert (pos.qty, pos.avg_cost) == (1, Decimal("4.0000"))


def test_ledger_rejects_bad_inputs():
    with pytest.raises(ValueError):
        apply_fill(Position(), Account(), "HOLD", 1, 1)
    with pytest.raises(ValueError):
        apply_fill(Position(), Account(), "BUY", 0, 1)


# ------------------------------------------------------------------ pricing and events

def test_black_scholes_put_call_parity():
    s, k, t, v, r = 100.0, 105.0, 0.5, 0.3, 0.04
    import math
    call, put = black_scholes(s, k, t, v, "C", r), black_scholes(s, k, t, v, "P", r)
    assert call - put == pytest.approx(s - k * math.exp(-r * t), abs=1e-9)


def test_expiries_are_future_third_fridays():
    expiries = monthly_expiries(TODAY)
    assert expiries == [date(2026, 12, 18), date(2027, 1, 15), date(2027, 2, 19)]
    assert all(e.weekday() == 4 for e in expiries)


def test_simulator_is_deterministic_and_quotes_are_sane():
    a = QuoteSimulator(today=TODAY, seed=3).tick()
    b = QuoteSimulator(today=TODAY, seed=3).tick()
    assert [(q.contract, q.bid, q.ask) for q in a] == [(q.contract, q.bid, q.ask) for q in b]
    assert all(0 <= q.bid < q.ask for q in a)


def test_contract_symbol_round_trips():
    c = Contract("AAPL", date(2027, 1, 15), "P", 217.5)
    assert c.symbol == "AAPL-20270115-P-217.5"
    assert Contract.parse(c.symbol) == c
    with pytest.raises(ValueError):
        Contract.parse("AAPL")


def test_events_round_trip_and_fill_id_is_derived_from_order():
    order = OrderEvent(tenant_id=A, contract="X", side="BUY", qty=1)
    assert from_json(OrderEvent, to_json(order)) == order
    fill = FillEvent(tenant_id=A, order_id=order.event_id, kind="fill")
    assert fill.event_id == fill_id_for(order.event_id)


# ------------------------------------------------------------------ auth

def test_tenant_id_depends_only_on_identity():
    assert tenant_id_for("local", "alice") == A
    assert tenant_id_for("https://accounts.google.com", "alice") != A
    assert A != B
    with pytest.raises(ValueError):
        tenant_id_for("local", "")


def test_local_password_check():
    users = {"alice": "pw"}
    assert check_local_password(users, "alice", "pw") == A
    assert check_local_password(users, "alice", "wrong") is None
    assert check_local_password(users, "mallory", "pw") is None
    assert check_local_password(users, "alice", "") is None


# ------------------------------------------------------------------ order service

def test_order_service_keys_orders_by_tenant():
    sb = Sandbox()
    order = sb.orders.submit(A, sb.contract(), "BUY", 1)
    msg = sb.bus.consumer([TOPIC_ORDERS], "t").poll()
    assert msg.key == A
    assert from_json(OrderEvent, msg.value) == order


@pytest.mark.parametrize("contract,side,qty", [
    ("AAPL-20261218-C-230", "BUY", 0),
    ("AAPL-20261218-C-230", "BUY", 101),
    ("AAPL-20261218-C-230", "BUY", 1.5),
    ("AAPL-20261218-C-230", "HOLD", 1),
    ("not-a-contract", "BUY", 1),
    ("AAPL-20261120-C-230", "BUY", 1),  # expired
])
def test_order_service_rejects_invalid_orders(contract, side, qty):
    sb = Sandbox()
    with pytest.raises(OrderRejected):
        sb.orders.submit(A, contract, side, qty)
    assert sb.bus.end_offsets(TOPIC_ORDERS) == [0, 0, 0]


def test_order_service_requires_tenant():
    with pytest.raises(OrderRejected):
        Sandbox().orders.submit("", "AAPL-20261218-C-230", "BUY", 1)


# ------------------------------------------------------------------ fill engine

def test_market_orders_cross_the_spread():
    sb = Sandbox()
    c = sb.contract()
    sb.orders.submit(A, c, "BUY", 1)
    sb.orders.submit(A, c, "SELL", 1)
    sb.settle()
    hist = sb.store.view(A).history()
    q = sb.quote(c)
    assert sorted(hist["price"]) == sorted([q.ask, q.bid])
    assert sb.store.view(A).account()["realized_pnl"] == pytest.approx((q.bid - q.ask) * 100)


def test_mid_fill_mode():
    sb = Sandbox(fill_at="mid")
    c = sb.contract()
    sb.orders.submit(A, c, "BUY", 1)
    sb.settle()
    assert sb.store.view(A).history()["price"].iloc[0] == pytest.approx(sb.quote(c).mid)


def test_order_without_quote_is_rejected_and_recorded():
    sb = Sandbox()
    unquoted = "AAPL-20270115-C-999"
    sb.orders.submit(A, unquoted, "BUY", 1)
    sb.settle()
    hist = sb.store.view(A).history()
    assert hist["kind"].tolist() == ["rejected"]
    assert sb.store.view(A).positions().empty
    assert sb.store.view(A).account()["cash"] == float(STARTING_CASH)


def test_fill_engine_reprocessing_an_order_emits_the_same_fill_id():
    sb = Sandbox()
    order = OrderEvent(tenant_id=A, contract=sb.contract(), side="BUY", qty=1)
    assert sb.fills.fill_for(order).event_id == sb.fills.fill_for(order).event_id


# ------------------------------------------------------------------ acceptance tests from the plan

def test_isolation_between_tenants():
    sb = Sandbox()
    sb.orders.submit(A, sb.contract("AAPL", "C"), "BUY", 3)
    sb.orders.submit(B, sb.contract("NVDA", "P"), "BUY", 1)
    sb.settle()

    a_view, b_view = sb.store.view(A), sb.store.view(B)
    assert a_view.positions()["contract"].tolist() == [sb.contract("AAPL", "C")]
    assert b_view.positions()["contract"].tolist() == [sb.contract("NVDA", "P")]
    assert len(a_view.history()) == 1 and len(b_view.history()) == 1

    llm = MagicMock()
    llm.complete.return_value = "ok"
    PortfolioAssistant(llm).answer(b_view, "What do I hold?", today=TODAY)
    prompt = llm.complete.call_args[0][0]
    assert "NVDA" in prompt and "AAPL-" not in prompt


def test_view_requires_tenant():
    with pytest.raises(ValueError):
        InMemoryStore().view("")


def test_duplicate_fill_event_applies_once():
    sb = Sandbox()
    sb.orders.submit(A, sb.contract(), "BUY", 2)
    sb.fills.step()
    # Publish the same fill again, as a redelivery would.
    raw = sb.bus.consumer([TOPIC_FILLS], "peek").poll().value
    sb.bus.producer().produce(TOPIC_FILLS, A, raw)
    sb.positions.step()
    assert sb.store.view(A).positions()["qty"].tolist() == [2]
    assert len(sb.store.view(A).history()) == 1


def test_rebuild_from_offset_zero_reproduces_state():
    sb = Sandbox()
    c1, c2 = sb.contract("AAPL", "C"), sb.contract("SPY", "P")
    for tenant, contract, side, qty in [(A, c1, "BUY", 3), (B, c2, "SELL", 2), (A, c1, "SELL", 1),
                                        (A, c2, "BUY", 4), (B, c2, "BUY", 2), (B, c1, "BUY", 1)]:
        sb.orders.submit(tenant, contract, side, qty)
        sb.prices.step()  # prices move between orders
        sb.settle()
    before = sb.store.snapshot()
    assert set(before) == {A, B}

    after = rebuild(sb.bus, sb.store, timeout=0, max_idle_polls=1)
    assert after == before


def test_open_then_close_quickly_ends_flat():
    sb = Sandbox()
    c = sb.contract()
    for _ in range(5):
        sb.orders.submit(A, c, "BUY", 2)
        sb.orders.submit(A, c, "SELL", 2)
    sb.settle()
    assert sb.store.view(A).positions().empty
    assert (sb.store.view(A).history()["kind"] == "fill").sum() == 10


def test_reset_restores_starting_cash_and_replays():
    sb = Sandbox()
    sb.orders.submit(A, sb.contract(), "BUY", 5)
    sb.orders.reset(A)
    sb.orders.submit(A, sb.contract("MSFT"), "BUY", 1)
    sb.settle()
    view = sb.store.view(A)
    assert view.positions()["contract"].tolist() == [sb.contract("MSFT")]
    assert view.account()["realized_pnl"] == 0
    assert view.account()["cash"] == pytest.approx(float(STARTING_CASH) - sb.quote(sb.contract("MSFT")).ask * 100)
    before = sb.store.snapshot()
    assert rebuild(sb.bus, sb.store, timeout=0, max_idle_polls=1) == before


def test_assistant_numbers_match_pandas_and_llm_only_explains():
    sb = Sandbox()
    c = sb.contract()
    sb.orders.submit(A, c, "BUY", 2)
    sb.settle()
    sb.prices.step()
    sb.quote_cache.step()

    llm = MagicMock()
    llm.complete.return_value = "Explanation."
    result = PortfolioAssistant(llm).answer(sb.store.view(A), "How am I doing?", today=TODAY)

    snap = snapshot(sb.store.view(A), today=TODAY)
    q = sb.store.view(A).quotes().set_index("contract").loc[c]
    mark = round((q.bid + q.ask) / 2, 4)
    expected_unrealized = round((mark - sb.store.view(A).positions()["avg_cost"][0]) * 2 * 100, 2)
    assert result["totals"]["unrealized_pnl"] == snap.unrealized_pnl == pytest.approx(expected_unrealized)
    assert result["totals"]["equity"] == pytest.approx(snap.cash + snap.market_value)
    assert result["text"] == "Explanation."
    prompt = llm.complete.call_args[0][0]
    assert f"${snap.unrealized_pnl:,.2f}" in prompt
    assert "do not recommend trades" in prompt.lower()


def test_assistant_returns_numbers_when_llm_fails():
    sb = Sandbox()
    llm = MagicMock()
    llm.complete.side_effect = RuntimeError("All LLM providers failed")
    result = PortfolioAssistant(llm).answer(sb.store.view(A), "?", today=TODAY)
    assert "unavailable" in result["text"]
    assert result["totals"]["cash"] == float(STARTING_CASH)


def test_expired_positions_are_flagged():
    store = InMemoryStore()
    store.apply_fill_event(FillEvent(tenant_id=A, order_id="o1", kind="fill",
                                     contract="AAPL-20261120-C-230", side="BUY", qty=1, price=1.0))
    snap = snapshot(store.view(A), today=TODAY)
    assert snap.positions["expired"].tolist() == [True]
    assert snap.unrealized_pnl == 0  # no quote: marked at cost


def test_local_runtime_end_to_end():
    from paper_options.runtime import LocalRuntime
    rt = LocalRuntime(today=TODAY)
    chain = rt.view(A).quotes()
    contract = chain["contract"].iloc[0]
    rt.orders.submit(A, contract, "BUY", 1)
    rt.pump()
    assert rt.view(A).positions()["contract"].tolist() == [contract]
    assert rt.view(B).positions().empty
