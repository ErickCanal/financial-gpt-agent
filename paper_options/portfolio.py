"""Portfolio numbers, computed in pandas from one tenant's view. No LLM.

`snapshot(view)` is the single source of every number the dashboard and the assistant show:
positions marked at the latest quote midpoint, unrealized and realized P&L, and totals.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from .events import CONTRACT_MULTIPLIER, Contract


@dataclass
class PortfolioSnapshot:
    positions: pd.DataFrame  # one row per open position, with mark and unrealized P&L
    cash: float
    realized_pnl: float
    unrealized_pnl: float
    market_value: float
    equity: float
    starting_cash: float

    @property
    def total_pnl(self) -> float:
        return round(self.realized_pnl + self.unrealized_pnl, 2)

    def totals(self) -> dict:
        return {
            "cash": self.cash,
            "market_value": self.market_value,
            "equity": self.equity,
            "realized_pnl": self.realized_pnl,
            "unrealized_pnl": self.unrealized_pnl,
            "total_pnl": self.total_pnl,
            "starting_cash": self.starting_cash,
            "open_positions": int(len(self.positions)),
        }


def snapshot(view, today: date | None = None) -> PortfolioSnapshot:
    today = today or date.today()
    account = view.account()
    pos = view.positions().copy()
    quotes = view.quotes()
    quotes = quotes[["contract", "bid", "ask"]] if not quotes.empty else \
        pd.DataFrame({"contract": pd.Series(dtype=str), "bid": pd.Series(dtype=float), "ask": pd.Series(dtype=float)})

    pos = pos.merge(quotes, on="contract", how="left")
    pos["mark"] = ((pos["bid"] + pos["ask"]) / 2).round(4)
    # No quote yet: mark at cost, so unrealized P&L is zero rather than missing.
    pos["mark"] = pos["mark"].fillna(pos["avg_cost"])
    pos["market_value"] = (pos["qty"] * pos["mark"] * CONTRACT_MULTIPLIER).round(2)
    pos["unrealized_pnl"] = ((pos["mark"] - pos["avg_cost"]) * pos["qty"] * CONTRACT_MULTIPLIER).round(2)
    pos["expired"] = [Contract.parse(c).expiry < today for c in pos["contract"]]
    pos = pos[["contract", "qty", "avg_cost", "mark", "market_value", "unrealized_pnl", "expired"]]

    cash = round(float(account["cash"]), 2)
    market_value = round(float(pos["market_value"].sum()), 2)
    unrealized = round(float(pos["unrealized_pnl"].sum()), 2)
    return PortfolioSnapshot(
        positions=pos.reset_index(drop=True),
        cash=cash,
        realized_pnl=round(float(account["realized_pnl"]), 2),
        unrealized_pnl=unrealized,
        market_value=market_value,
        equity=round(cash + market_value, 2),
        starting_cash=float(account["starting_cash"]),
    )


def options_chain(view, underlying: str, expiry: str | None = None) -> pd.DataFrame:
    """Calls and puts side by side for one underlying (and one expiry if given)."""
    q = view.quotes()
    if q.empty:
        return q
    q = q[q["underlying"] == underlying]
    if expiry:
        q = q[q["expiry"] == expiry]
    return q.sort_values(["expiry", "strike", "option_type"]).reset_index(drop=True)
