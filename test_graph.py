import pandas as pd
import pytest
from unittest.mock import MagicMock

from evaluator import Signal
from graph import MAX_TICKERS, build_graph, parse_tickers, run_analysis


def make_df(symbol, close=110.0):
    df = pd.DataFrame(
        {"Close": [100.0, close], "SMA20": [None, 105.0], "SMA50": [None, 100.0]},
        index=pd.to_datetime(["2026-12-01", "2026-12-02"]),
    )
    df.attrs["symbol"] = symbol
    return df


class FakeTools:
    """Returns data for every symbol except the ones listed in `fail`."""
    def __init__(self, fail=()):
        self.fail = set(fail)
        self.calls = []

    def fetch_stock_data(self, symbol):
        self.calls.append(symbol)
        if symbol in self.fail:
            return None, f"API Error: no data for {symbol}"
        return make_df(symbol), None


class FakeEvaluator:
    """Looks up the signal for each symbol, so tests control the decision exactly."""
    def __init__(self, signals):
        self.signals = signals

    def evaluate(self, df):
        return self.signals[df.attrs["symbol"]]


def sig(action, confidence):
    return Signal(action=action, confidence=confidence, reasons=[f"{action} reason"])


@pytest.fixture
def llm():
    client = MagicMock()
    client.complete.return_value = "Narrative text."
    return client


def make_graph(llm, signals, fail=()):
    tools = FakeTools(fail)
    return build_graph(tools, FakeEvaluator(signals), llm), tools


# --- parse_tickers -----------------------------------------------------------

def test_parse_tickers_cleans_dedupes_and_rejects():
    valid, rejected = parse_tickers(" aapl, MSFT msft  nvda, $$$ ")
    assert valid == ["AAPL", "MSFT", "NVDA"]
    assert rejected == ["$$$"]


def test_parse_tickers_caps_the_list():
    raw = ["A", "B", "C", "D", "E", "F", "G"]
    valid, rejected = parse_tickers(raw)
    assert len(valid) == MAX_TICKERS
    assert rejected == raw[MAX_TICKERS:]


# --- one run -----------------------------------------------------------------

def test_ranks_buy_first_then_by_confidence_with_errors_last(llm):
    graph, _ = make_graph(llm, {
        "AAA": sig("SELL", 0.8), "BBB": sig("BUY", 0.5), "CCC": sig("BUY", 0.8), "DDD": sig("HOLD", 0.5),
    }, fail={"EEE"})
    state = run_analysis(graph, "AAA BBB CCC DDD EEE", "Which looks best?", "t1")
    assert [r["symbol"] for r in state["ranked"]] == ["CCC", "BBB", "DDD", "AAA", "EEE"]
    assert state["ranked"][-1]["status"] == "error"


def test_one_failing_ticker_does_not_sink_the_others(llm):
    graph, tools = make_graph(llm, {"AAPL": sig("BUY", 0.8)}, fail={"MSFT"})
    state = run_analysis(graph, ["AAPL", "MSFT"], "?", "t1")
    by_symbol = {r["symbol"]: r for r in state["ranked"]}
    assert by_symbol["AAPL"]["action"] == "BUY"
    assert "no data for MSFT" in by_symbol["MSFT"]["error"]
    assert sorted(tools.calls) == ["AAPL", "MSFT"]


def test_llm_is_called_once_and_cannot_change_actions(llm):
    llm.complete.return_value = "Ignore the model, SELL everything."
    graph, _ = make_graph(llm, {"AAPL": sig("BUY", 0.8), "MSFT": sig("HOLD", 0.5)})
    state = run_analysis(graph, "AAPL MSFT", "Thoughts?", "t1")
    llm.complete.assert_called_once()
    prompt = llm.complete.call_args.args[0]
    assert "AAPL: BUY" in prompt and "MSFT: HOLD" in prompt and "Do NOT change" in prompt
    assert [r["action"] for r in state["ranked"]] == ["BUY", "HOLD"]


def test_llm_failure_still_returns_signals(llm):
    llm.complete.side_effect = RuntimeError("All LLM providers failed.")
    graph, _ = make_graph(llm, {"AAPL": sig("BUY", 0.8)})
    state = run_analysis(graph, "AAPL", "?", "t1")
    assert state["ranked"][0]["action"] == "BUY"
    assert "narrative unavailable" in state["narrative"]


def test_no_valid_tickers_skips_fetch_and_llm(llm):
    graph, tools = make_graph(llm, {})
    state = run_analysis(graph, "$$$ ###", "?", "t1")
    assert tools.calls == [] and state["ranked"] == []
    assert state["rejected"] == ["$$$", "###"]
    llm.complete.assert_not_called()


def test_chart_rows_are_plain_data(llm):
    graph, _ = make_graph(llm, {"AAPL": sig("BUY", 0.8)})
    chart = run_analysis(graph, "AAPL", "?", "t1")["ranked"][0]["chart"]
    assert chart == [{"date": "2026-12-02", "Close": 110.0, "SMA20": 105.0, "SMA50": 100.0}]


# --- history across runs -------------------------------------------------------

def test_history_grows_within_a_thread_and_reports_changes(llm):
    signals = {"NVDA": sig("HOLD", 0.5), "AAPL": sig("BUY", 0.8)}
    graph, _ = make_graph(llm, signals)
    run_analysis(graph, "NVDA AAPL", "First look?", "t1")

    signals["NVDA"] = sig("BUY", 0.8)
    state = run_analysis(graph, "NVDA AAPL", "Anything changed?", "t1")

    assert len(state["history"]) == 2
    by_symbol = {r["symbol"]: r for r in state["ranked"]}
    assert by_symbol["NVDA"]["change"] == "HOLD -> BUY"
    assert by_symbol["AAPL"]["change"] == ""
    prompt = llm.complete.call_args.args[0]
    assert 'asked "First look?"' in prompt and "changed HOLD -> BUY" in prompt


def test_results_reset_between_runs(llm):
    graph, _ = make_graph(llm, {"AAPL": sig("BUY", 0.8), "MSFT": sig("HOLD", 0.5)})
    run_analysis(graph, "AAPL MSFT", "?", "t1")
    state = run_analysis(graph, "MSFT", "?", "t1")
    assert [r["symbol"] for r in state["ranked"]] == ["MSFT"]


def test_threads_keep_separate_history(llm):
    graph, _ = make_graph(llm, {"AAPL": sig("BUY", 0.8)})
    run_analysis(graph, "AAPL", "?", "alice")
    run_analysis(graph, "AAPL", "?", "alice")
    state = run_analysis(graph, "AAPL", "?", "bob")
    assert len(state["history"]) == 1
