"""Position and cash arithmetic: pure functions, no I/O.

Both stores (in-memory and Postgres) call `apply_fill()` so the money math lives in one
place. Amounts are Decimals rounded to 4 places, so applying the same fills always gives the
same numbers, which the rebuild test relies on.

Sign conventions: `qty` is signed contracts (long > 0, short < 0). `avg_cost` is the average
premium per share paid (long) or received (short). Cash moves by price x qty x 100.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN

from .events import CONTRACT_MULTIPLIER

STARTING_CASH = Decimal("100000")
_Q = Decimal("0.0001")


def money(x) -> Decimal:
    return Decimal(str(x)).quantize(_Q, rounding=ROUND_HALF_EVEN)


@dataclass
class Position:
    qty: int = 0
    avg_cost: Decimal = Decimal("0")


@dataclass
class Account:
    cash: Decimal = STARTING_CASH
    realized_pnl: Decimal = Decimal("0")


def apply_fill(position: Position, account: Account, side: str, qty: int, price) -> tuple[Position, Account]:
    """Return the position and account after filling `qty` contracts on `side` at `price`."""
    if side not in ("BUY", "SELL"):
        raise ValueError(f"side must be BUY or SELL, got {side!r}")
    if qty <= 0:
        raise ValueError("qty must be positive")
    price = money(price)
    delta = qty if side == "BUY" else -qty
    mult = CONTRACT_MULTIPLIER

    cash = money(account.cash - price * delta * mult)
    realized = account.realized_pnl
    old_qty, avg = position.qty, position.avg_cost

    if old_qty == 0 or (old_qty > 0) == (delta > 0):
        # Opening or adding: blend the average cost.
        new_qty = old_qty + delta
        avg = money((abs(old_qty) * avg + abs(delta) * price) / abs(new_qty))
    else:
        # Closing some or all, possibly flipping to the other side.
        closed = min(abs(delta), abs(old_qty))
        direction = 1 if old_qty > 0 else -1
        realized = money(realized + (price - avg) * closed * direction * mult)
        new_qty = old_qty + delta
        if new_qty == 0:
            avg = Decimal("0")
        elif (new_qty > 0) != (old_qty > 0):
            avg = price  # flipped: the remainder opened at this fill's price

    return Position(new_qty, money(avg)), Account(cash, money(realized))


def unrealized_pnl(qty: int, avg_cost, mark) -> Decimal:
    return money((money(mark) - money(avg_cost)) * qty * CONTRACT_MULTIPLIER)
