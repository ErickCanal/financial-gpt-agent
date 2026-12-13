"""Portfolio assistant: the LLM explains one tenant's positions; pandas computes every number.

Same rule as the stock signal elsewhere in this repo: the deterministic layer decides, the
LLM only explains. `PortfolioAssistant.answer()` builds the numbers with `portfolio.snapshot()`
from a view that can only see the signed-in tenant, passes them to the LLM as fixed facts, and
returns them alongside the text so the UI shows the computed table, not figures from the model.
If every LLM provider fails, the numbers still come back.
"""
from __future__ import annotations

from datetime import date

from .portfolio import snapshot


def _fmt(x: float) -> str:
    return f"${x:,.2f}"


def facts_text(snap) -> str:
    lines = [
        f"Cash: {_fmt(snap.cash)}",
        f"Market value of open positions: {_fmt(snap.market_value)}",
        f"Equity (cash + market value): {_fmt(snap.equity)}",
        f"Starting cash: {_fmt(snap.starting_cash)}",
        f"Realized P&L: {_fmt(snap.realized_pnl)}",
        f"Unrealized P&L: {_fmt(snap.unrealized_pnl)}",
        f"Total P&L: {_fmt(snap.total_pnl)}",
    ]
    if snap.positions.empty:
        lines.append("Open positions: none")
    else:
        lines.append("Open positions (contract | qty, + long / - short | avg cost per share | mark | unrealized P&L):")
        for r in snap.positions.itertuples():
            flag = " (EXPIRED, not yet settled in this sandbox)" if r.expired else ""
            lines.append(f"- {r.contract} | {r.qty:+d} | {_fmt(r.avg_cost)} | {_fmt(r.mark)} | "
                         f"{_fmt(r.unrealized_pnl)}{flag}")
    return "\n".join(lines)


class PortfolioAssistant:
    def __init__(self, llm_client):
        self.llm = llm_client

    def answer(self, view, question: str, today: date | None = None) -> dict:
        snap = snapshot(view, today=today)
        facts = facts_text(snap)
        prompt = (
            "You are explaining a simulated options paper-trading account. No real money is involved.\n"
            "Contract symbols read UNDERLYING-YYYYMMDD-C/P-STRIKE. One contract covers 100 shares.\n\n"
            f"Account facts (computed exactly; treat them as the only numbers that exist):\n{facts}\n\n"
            f"Question: {question}\n\n"
            "Answer in 3 to 6 sentences. Quote numbers only from the facts above, exactly as written. "
            "Do not compute new totals, percentages or projections, and do not recommend trades. "
            "If the facts do not answer the question, say so."
        )
        try:
            text = self.llm.complete(prompt)
        except Exception as e:
            text = (f"_Assistant unavailable: {e}_\n\n"
                    "The figures shown are computed directly from your positions and do not depend on the assistant.")
        return {"text": text, "facts": facts, "totals": snap.totals(), "positions": snap.positions}
