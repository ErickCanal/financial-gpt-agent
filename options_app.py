"""Streamlit UI for options paper trading. Simulated prices, no real money.

Run:  streamlit run options_app.py

Backends (set PAPER_BACKEND in .streamlit/secrets.toml):
  local  (default) everything in this process, in memory; nothing else to start
  kafka  orders go to Kafka; positions are read from Postgres, which the consumers fill
         (start them with `docker compose up`; see README)

Sign-in: an identity provider through Streamlit's `[auth]` secrets (st.login), or for local
demos a `[paper_users]` table of username = password. The tenant id comes from the sign-in,
never from anything typed on the page.
"""
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Options Paper Trading", layout="wide")

from dotenv import load_dotenv
load_dotenv()

from paper_options.assistant import PortfolioAssistant
from paper_options.auth import check_local_password, tenant_id_for
from paper_options.portfolio import options_chain, snapshot
from paper_options.runtime import build_runtime
from paper_options.services import MAX_ORDER_QTY, OrderRejected

SANDBOX_BANNER = ("**Paper trading sandbox.** Prices are simulated and no real money moves. "
                  "Educational only, not financial advice.")

st.title("Options Paper Trading")
st.warning(SANDBOX_BANNER, icon="🧪")


# --------------------------------------------------------------------------- sign-in

def signed_in_tenant() -> str | None:
    if "auth" in st.secrets:
        if not st.user.is_logged_in:
            st.button("Log in", on_click=st.login, type="primary")
            return None
        subject = st.user.get("sub") or st.user.get("email")
        return tenant_id_for(st.user.get("iss") or "oidc", subject)

    users = dict(st.secrets.get("paper_users", {}))
    if not users:
        st.error("No sign-in is configured. Add an `[auth]` section (identity provider) or a "
                 "`[paper_users]` table to .streamlit/secrets.toml. See README.")
        st.stop()
    if st.session_state.get("tenant_id"):
        return st.session_state.tenant_id
    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Sign in", type="primary"):
            tenant = check_local_password(users, username.strip(), password)
            if tenant:
                st.session_state.tenant_id = tenant
                st.session_state.display_name = username.strip()
                st.rerun()
            st.error("Wrong username or password.")
    return None


tenant_id = signed_in_tenant()
if not tenant_id:
    st.stop()


def sign_out():
    if "auth" in st.secrets:
        st.logout()
    for key in ("tenant_id", "display_name", "assistant"):
        st.session_state.pop(key, None)


with st.sidebar:
    name = st.user.get("email") if "auth" in st.secrets else st.session_state.get("display_name")
    st.markdown(f"Signed in as **{name}**")
    st.button("Sign out", on_click=sign_out)


# --------------------------------------------------------------------------- backend

@st.cache_resource
def get_runtime():
    # One runtime per server process, shared by every session. Each session reads through a
    # view bound to its own tenant id, so users never see each other's data.
    return build_runtime(st.secrets)


@st.cache_resource
def get_assistant():
    from llm_client import LLMClient
    try:
        return PortfolioAssistant(LLMClient(
            openai_key=st.secrets.get("OPENAI_API_KEY"),
            anthropic_key=st.secrets.get("ANTHROPIC_API_KEY"),
            deepseek_key=st.secrets.get("DEEPSEEK_API_KEY"),
            mistral_key=st.secrets.get("MISTRAL_API_KEY"),
        ))
    except ValueError:
        return None


runtime = get_runtime()
view = runtime.view(tenant_id)


def money(x: float) -> str:
    return f"-${abs(x):,.2f}" if x < 0 else f"${x:,.2f}"


trade_tab, portfolio_tab, history_tab, assistant_tab = st.tabs(["Trade", "Portfolio", "History", "Assistant"])

# --------------------------------------------------------------------------- trade

with trade_tab:
    runtime.pump()
    quotes = view.quotes()
    if quotes.empty:
        st.info("Waiting for the first simulated quotes. Is the price producer running?")
    else:
        col_u, col_e = st.columns(2)
        underlying = col_u.selectbox("Underlying", sorted(quotes["underlying"].unique()))
        expiries = sorted(quotes.loc[quotes["underlying"] == underlying, "expiry"].unique())
        expiry = col_e.selectbox("Expiry", expiries)
        chain = options_chain(view, underlying, expiry)
        spot = chain["underlying_price"].iloc[0]
        st.caption(f"{underlying} simulated price: {money(spot)}  ·  quotes as of {chain['ts'].max()}")

        calls = chain[chain["option_type"] == "C"].set_index("strike")[["bid", "ask"]]
        puts = chain[chain["option_type"] == "P"].set_index("strike")[["bid", "ask"]]
        table = calls.join(puts, lsuffix=" (call)", rsuffix=" (put)", how="outer").reset_index()
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(c, format="dollar") for c in table.columns})

        st.subheader("Place a market order")
        # Plain widgets rather than st.form, so the bid and ask shown follow the selection.
        c1, c2, c3, c4 = st.columns(4)
        strike = c1.selectbox("Strike", chain["strike"].unique().tolist(), format_func=money)
        option_type = c2.radio("Type", ["C", "P"], format_func={"C": "Call", "P": "Put"}.get, horizontal=True)
        side = c3.radio("Side", ["BUY", "SELL"], horizontal=True)
        qty = int(c4.number_input("Contracts", min_value=1, max_value=MAX_ORDER_QTY, value=1, step=1))
        row = chain[(chain["strike"] == strike) & (chain["option_type"] == option_type)].iloc[0]
        price = row["ask"] if side == "BUY" else row["bid"]
        st.caption(f"{row['contract']}: bid {money(row['bid'])}, ask {money(row['ask'])}. A market {side.lower()} "
                   f"fills at the {'ask' if side == 'BUY' else 'bid'}, about {money(price * 100 * qty)} "
                   f"for {qty} contract{'s' if qty > 1 else ''} (100 shares each).")
        if st.button("Send order", type="primary"):
            try:
                runtime.orders.submit(tenant_id, row["contract"], side, qty)
                runtime.pump(new_prices=False)
                st.toast(f"Order sent: {side} {qty} {row['contract']}")
            except OrderRejected as e:
                st.error(f"Order not sent: {e}")
            except Exception as e:
                st.error(f"Could not send the order: {e}")

# --------------------------------------------------------------------------- portfolio

with portfolio_tab:
    @st.fragment(run_every="2s")
    def dashboard():
        runtime.pump()
        snap = snapshot(view)
        m = st.columns(5)
        m[0].metric("Equity", money(snap.equity), delta=money(snap.equity - snap.starting_cash))
        m[1].metric("Cash", money(snap.cash))
        m[2].metric("Market value", money(snap.market_value))
        m[3].metric("Realized P&L", money(snap.realized_pnl))
        m[4].metric("Unrealized P&L", money(snap.unrealized_pnl))
        if snap.positions.empty:
            st.info("No open positions. Place an order on the Trade tab.")
        else:
            st.dataframe(snap.positions, hide_index=True, width="stretch", column_config={
                "contract": st.column_config.TextColumn("Contract"),
                "qty": st.column_config.NumberColumn("Qty (+long / -short)"),
                "avg_cost": st.column_config.NumberColumn("Avg cost / share", format="dollar"),
                "mark": st.column_config.NumberColumn("Mark (mid)", format="dollar"),
                "market_value": st.column_config.NumberColumn("Market value", format="dollar"),
                "unrealized_pnl": st.column_config.NumberColumn("Unrealized P&L", format="dollar"),
                "expired": st.column_config.CheckboxColumn("Expired"),
            })
            if snap.positions["expired"].any():
                st.caption("Expired contracts are not exercised or settled in this sandbox. Resetting the sandbox clears them.")
        st.caption("Refreshes every 2 seconds. Marks use the midpoint of the latest simulated quote.")

    dashboard()

    with st.expander("Reset sandbox"):
        st.write("Closes nothing at market: it clears every position and sets cash back to the starting amount.")
        if st.checkbox("I understand") and st.button("Reset to starting cash"):
            runtime.orders.reset(tenant_id)
            runtime.pump(new_prices=False)
            st.toast("Reset sent")

# --------------------------------------------------------------------------- history

with history_tab:
    @st.fragment(run_every="2s")
    def history():
        hist = view.history()
        if hist.empty:
            st.info("No orders yet.")
            return
        st.dataframe(hist.drop(columns=["event_id"]), hide_index=True, width="stretch",
                     column_config={"price": st.column_config.NumberColumn("Price", format="dollar")})

    history()

# --------------------------------------------------------------------------- assistant

with assistant_tab:
    assistant = get_assistant()
    st.caption("Ask about your positions and P&L. Every number is computed from your account; "
               "the assistant only explains them and does not recommend trades.")
    question = st.text_input("Question", value="How is my portfolio doing, and where does the P&L come from?")
    if st.button("Ask", disabled=assistant is None):
        with st.spinner("Explaining..."):
            st.session_state.assistant = assistant.answer(view, question)
    if assistant is None:
        st.info("Add at least one LLM key to .streamlit/secrets.toml to use the assistant.")
    result = st.session_state.get("assistant")
    if result:
        st.markdown(result["text"])
        st.markdown("**The figures behind this answer** (computed in pandas, not by the model):")
        st.dataframe(pd.DataFrame([result["totals"]]), hide_index=True, width="stretch")
