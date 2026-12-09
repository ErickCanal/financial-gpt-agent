"""LangGraph orchestration: analyze several tickers at once and remember earlier runs.

Flow for one run:

    START -> prepare -> analyze_ticker (one per ticker, in parallel) -> rank -> explain -> record -> END

- prepare:        clean up the ticker list and clear the previous run's results.
- analyze_ticker: fetch data and evaluate ONE ticker. Deterministic, no LLM.
- rank:           sort results (BUY first, then higher confidence) and compare each signal
                  with the last run in this thread ("NVDA: HOLD -> BUY"). Deterministic.
- explain:        ONE LLM call that explains the ranked results, with recent history as context.
                  The LLM never changes an action. If every provider fails, the run still succeeds.
- record:         append a compact summary of this run to `history`.

History lives in a LangGraph checkpointer, keyed by `thread_id`. Run the graph again with
the same thread_id and `history` holds every earlier run in that conversation.

Core rule, same as AgentController: the Evaluator decides, the LLM only explains.
"""
from __future__ import annotations

import operator
import re
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Annotated, Any, Optional, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

MAX_TICKERS = 5          # Alpha Vantage's free tier allows only a few calls a minute
HISTORY_IN_PROMPT = 3    # how many earlier runs the LLM sees as context
ACTION_ORDER = {"BUY": 0, "HOLD": 1, "SELL": 2}
TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")

RESET = "__reset__"


def results_reducer(left: Optional[list], right: Any) -> list:
    """Parallel analyze_ticker nodes each add one result; prepare clears them with RESET."""
    if right == RESET:
        return []
    return (left or []) + list(right)


class TickerResult(TypedDict, total=False):
    symbol: str
    status: str            # "success" | "error"
    error: str
    action: str
    confidence: float
    reasons: list
    price: float
    sma20: float
    sma50: float
    change: str            # e.g. "HOLD -> BUY", or "" if unchanged / first time seen
    chart: list            # [{"date", "Close", "SMA20", "SMA50"}], small enough to checkpoint


class AnalysisState(TypedDict, total=False):
    tickers: list
    question: str
    rejected: list                                   # inputs that weren't valid tickers
    results: Annotated[list, results_reducer]
    ranked: list
    narrative: str
    history: Annotated[list, operator.add]           # one entry per finished run


def parse_tickers(raw: Any) -> tuple[list[str], list[str]]:
    """Accept "aapl, msft nvda" or a list. Returns (valid tickers, rejected inputs), deduped, capped."""
    items = re.split(r"[,\s]+", raw) if isinstance(raw, str) else list(raw or [])
    valid, rejected, seen = [], [], set()
    for item in items:
        sym = str(item).strip().upper()
        if not sym or sym in seen:
            continue
        seen.add(sym)
        (valid if TICKER_RE.match(sym) else rejected).append(sym)
    if len(valid) > MAX_TICKERS:
        rejected += valid[MAX_TICKERS:]
        valid = valid[:MAX_TICKERS]
    return valid, rejected


def rank_key(r: TickerResult) -> tuple:
    """Successful results first; then BUY, HOLD, SELL; then higher confidence; then symbol."""
    if r.get("status") != "success":
        return (1, 9, 0.0, r.get("symbol", ""))
    return (0, ACTION_ORDER.get(r["action"], 9), -r["confidence"], r["symbol"])


def last_actions(history: list) -> dict[str, str]:
    """The most recent action seen for each symbol across earlier runs."""
    seen: dict[str, str] = {}
    for run in history or []:
        for row in run.get("results", []):
            if row.get("action"):
                seen[row["symbol"]] = row["action"]
    return seen


def build_prompt(question: str, ranked: list, history: list) -> str:
    lines = [
        "You are a financial analyst explaining technical trading signals for several stocks.",
        "The BUY/SELL/HOLD actions below were already decided by a rules-based model.",
        "Do NOT change, override or second-guess any action. Explain them only.",
        "",
        "Current signals, ranked:",
    ]
    for r in ranked:
        if r.get("status") != "success":
            lines.append(f"- {r['symbol']}: no data ({r.get('error', 'unknown error')})")
            continue
        change = f", changed {r['change']} since last run" if r.get("change") else ""
        lines.append(
            f"- {r['symbol']}: {r['action']} ({r['confidence']:.0%}) at ${r['price']:.2f}, "
            f"SMA20 ${r['sma20']:.2f}, SMA50 ${r['sma50']:.2f}{change}. "
            f"Basis: {'; '.join(r['reasons'])}"
        )
    recent = (history or [])[-HISTORY_IN_PROMPT:]
    if recent:
        lines += ["", "Earlier in this conversation:"]
        for run in recent:
            summary = ", ".join(f"{x['symbol']} {x['action']}" for x in run["results"] if x.get("action"))
            lines.append(f"- {run['at']}: asked \"{run['question']}\" -> {summary or 'no signals'}")
    lines += [
        "",
        f"User question: {question}",
        "",
        "Answer in 4-8 sentences. Compare the stocks, mention any signal that changed since the "
        "last run, and end with the main caveats of a moving-average model.",
    ]
    return "\n".join(lines)


def build_graph(tools, evaluator, llm_client, checkpointer=None):
    """Compile the graph. Pass a checkpointer to keep history; defaults to an in-memory one."""

    def prepare(state: AnalysisState) -> dict:
        valid, rejected = parse_tickers(state.get("tickers"))
        return {"tickers": valid, "rejected": rejected, "results": RESET,
                "ranked": [], "narrative": ""}

    def fan_out(state: AnalysisState):
        if not state["tickers"]:
            return "rank"
        return [Send("analyze_ticker", {"symbol": s}) for s in state["tickers"]]

    def analyze_ticker(payload: dict) -> dict:
        symbol = payload["symbol"]
        df, err = tools.fetch_stock_data(symbol)
        if df is None:
            return {"results": [{"symbol": symbol, "status": "error", "error": err}]}
        try:
            signal = evaluator.evaluate(df)
        except ValueError as e:
            return {"results": [{"symbol": symbol, "status": "error", "error": str(e)}]}
        valid = df.dropna(subset=["SMA20", "SMA50"])
        latest = valid.iloc[-1]
        chart = [
            {"date": str(idx)[:10], "Close": float(row["Close"]),
             "SMA20": float(row["SMA20"]), "SMA50": float(row["SMA50"])}
            for idx, row in valid.iterrows()
        ]
        s = asdict(signal)
        return {"results": [{
            "symbol": symbol, "status": "success",
            "action": s["action"], "confidence": float(s["confidence"]), "reasons": list(s["reasons"]),
            "price": float(latest["Close"]), "sma20": float(latest["SMA20"]),
            "sma50": float(latest["SMA50"]), "chart": chart,
        }]}

    def rank(state: AnalysisState) -> dict:
        before = last_actions(state.get("history"))
        ranked = []
        for r in sorted(state.get("results") or [], key=rank_key):
            r = dict(r)
            prev = before.get(r["symbol"])
            r["change"] = f"{prev} -> {r['action']}" if r.get("action") and prev and prev != r["action"] else ""
            ranked.append(r)
        return {"ranked": ranked}

    def explain(state: AnalysisState) -> dict:
        ranked = state.get("ranked") or []
        if not any(r.get("status") == "success" for r in ranked):
            return {"narrative": ""}
        try:
            text = llm_client.complete(build_prompt(state.get("question", ""), ranked, state.get("history")))
        except Exception as e:
            text = (f"_Analyst narrative unavailable: {e}_\n\n"
                    "The signals above come from technical rules and don't depend on the AI narrative.")
        return {"narrative": text}

    def record(state: AnalysisState) -> dict:
        compact = [{k: r.get(k) for k in ("symbol", "status", "action", "confidence", "price", "change")}
                   for r in state.get("ranked") or []]
        return {"history": [{
            "at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "question": state.get("question", ""),
            "results": compact,
        }]}

    g = StateGraph(AnalysisState)
    g.add_node("prepare", prepare)
    g.add_node("analyze_ticker", analyze_ticker)
    g.add_node("rank", rank)
    g.add_node("explain", explain)
    g.add_node("record", record)
    g.add_edge(START, "prepare")
    g.add_conditional_edges("prepare", fan_out, ["analyze_ticker", "rank"])
    g.add_edge("analyze_ticker", "rank")
    g.add_edge("rank", "explain")
    g.add_edge("explain", "record")
    g.add_edge("record", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def run_analysis(graph, tickers: Any, question: str, thread_id: str) -> dict:
    """Run one analysis in a conversation thread and return the final state."""
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke({"tickers": tickers, "question": question}, config)
