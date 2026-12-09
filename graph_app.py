"""Streamlit UI for the LangGraph version: several tickers per run, with history.

Run:  streamlit run graph_app.py
Same secrets as main_app.py (.streamlit/secrets.toml).
"""
import uuid

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Financial GPT Agent: Watchlist", layout="wide")
st.title("Financial GPT Agent: Watchlist")

from dotenv import load_dotenv
load_dotenv()

# --- Auth (same as main_app.py) ---
password = st.text_input("Enter access password", type="password")
if password != st.secrets.get("APP_PASSWORD"):
    if password:
        st.warning("Access denied. Incorrect password.")
    st.stop()

from evaluator import Evaluator
from finance_tools import FinanceDataTool
from graph import MAX_TICKERS, build_graph, run_analysis
from llm_client import LLMClient


@st.cache_resource
def get_graph():
    # One compiled graph (and one in-memory checkpointer) per server process.
    # Each browser session gets its own thread_id, so histories never mix.
    return build_graph(
        tools=FinanceDataTool(api_key=st.secrets.get("ALPHA_VANTAGE_KEY")),
        evaluator=Evaluator(),
        llm_client=LLMClient(
            openai_key=st.secrets.get("OPENAI_API_KEY"),
            anthropic_key=st.secrets.get("ANTHROPIC_API_KEY"),
            deepseek_key=st.secrets.get("DEEPSEEK_API_KEY"),
            mistral_key=st.secrets.get("MISTRAL_API_KEY"),
        ),
    )


graph = get_graph()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "last" not in st.session_state:
    st.session_state.last = None

# --- Sidebar: history for this conversation ---
with st.sidebar:
    st.header("History")
    if st.button("Start a new conversation"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.last = None
        st.rerun()
    last = st.session_state.last
    runs = (last or {}).get("history", [])
    if not runs:
        st.caption("No runs yet. Each analysis you run is remembered here and used as context.")
    for run in reversed(runs):
        summary = ", ".join(f"{r['symbol']} {r['action']}" for r in run["results"] if r.get("action"))
        st.markdown(f"**{run['at']}**  \n{run['question']}  \n_{summary or 'no signals'}_")

# --- Inputs ---
tickers = st.text_input(f"Tickers (up to {MAX_TICKERS}, separated by commas or spaces)", value="AAPL, MSFT, NVDA")
question = st.text_area("Your question", value="Which of these has the strongest trend right now?")

if st.button("Analyze", type="primary"):
    with st.spinner("Fetching data and evaluating each ticker..."):
        st.session_state.last = run_analysis(graph, tickers, question, st.session_state.thread_id)
    st.rerun()

state = st.session_state.last
if not state:
    st.stop()

if state.get("rejected"):
    st.warning("Skipped: " + ", ".join(state["rejected"]) + f". Use valid symbols, at most {MAX_TICKERS} per run.")
if not state.get("ranked"):
    st.error("No valid tickers to analyze.")
    st.stop()

# --- Ranked table ---
st.subheader("Signals, ranked")
rows = []
for r in state["ranked"]:
    if r["status"] == "success":
        rows.append({"Ticker": r["symbol"], "Signal": r["action"], "Confidence": f"{r['confidence']:.0%}",
                     "Price": f"${r['price']:.2f}", "SMA20": f"${r['sma20']:.2f}", "SMA50": f"${r['sma50']:.2f}",
                     "Since last run": r["change"] or "-"})
    else:
        rows.append({"Ticker": r["symbol"], "Signal": "No data", "Confidence": "", "Price": "",
                     "SMA20": "", "SMA50": "", "Since last run": r.get("error", "")})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

# --- LLM narrative (context only) ---
if state.get("narrative"):
    st.subheader("Analyst context")
    st.markdown(state["narrative"])
    st.caption("The signals come from technical rules. The AI narrative explains them and can't change them.")

# --- Per-ticker detail ---
st.subheader("Details")
for r in state["ranked"]:
    if r["status"] != "success":
        continue
    with st.expander(f"{r['symbol']}: {r['action']} ({r['confidence']:.0%})"):
        for reason in r["reasons"]:
            st.markdown(f"- {reason}")
        chart = pd.DataFrame(r["chart"]).set_index("date")
        st.line_chart(chart[["Close", "SMA20", "SMA50"]])
