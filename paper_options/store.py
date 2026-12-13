"""The serving store: per-tenant positions, cash and trade history, plus the latest quotes.

Two implementations with one interface:
  * `PostgresStore`: the real one. Row-level security limits every query to the tenant named
    in the transaction's `app.tenant_id` setting, so a query that forgets the tenant sees
    nothing rather than everyone.
  * `InMemoryStore`: same behavior in a dict, for tests and the no-infrastructure demo.

Writers (`apply_fill_event`, `upsert_quote`) are called by the consumers. Readers go through
`view(tenant_id)`, which returns a `TenantView` that can only see that tenant's rows.
"""
from __future__ import annotations

import threading
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path

import pandas as pd

from .events import FillEvent, Quote
from .ledger import STARTING_CASH, Account, Position, apply_fill, money

POSITION_CONSUMER = "position-consumer"
SCHEMA_PATH = Path(__file__).with_name("schema.sql")

POSITION_COLUMNS = ["contract", "qty", "avg_cost"]
HISTORY_COLUMNS = ["ts", "kind", "contract", "side", "qty", "price", "reason", "order_id", "event_id"]
QUOTE_COLUMNS = ["contract", "underlying", "strike", "expiry", "option_type", "bid", "ask",
                 "underlying_price", "ts"]


def _require_tenant(tenant_id: str) -> str:
    if not tenant_id or not isinstance(tenant_id, str):
        raise ValueError("A tenant_id is required")
    return tenant_id


def _next_state(position: Position, account: Account, event: FillEvent) -> tuple[Position | None, Account]:
    """What a fills-topic event does to one position and the account. None = delete position."""
    if event.kind == "reset":
        return None, Account()
    if event.kind == "fill":
        return apply_fill(position, account, event.side, event.qty, event.price)
    return position, account  # rejected: recorded in history, no change to money


# --------------------------------------------------------------------------- in memory

class InMemoryStore:
    def __init__(self):
        self._lock = threading.RLock()
        self._accounts: dict[str, Account] = {}
        self._positions: dict[str, dict[str, Position]] = {}
        self._history: dict[str, list[dict]] = {}
        self._processed: set[tuple[str, str]] = set()
        self._quotes: dict[str, Quote] = {}

    def apply_fill_event(self, event: FillEvent, consumer: str = POSITION_CONSUMER) -> bool:
        tenant = _require_tenant(event.tenant_id)
        with self._lock:
            if (consumer, event.event_id) in self._processed:
                return False
            account = self._accounts.get(tenant, Account())
            positions = self._positions.setdefault(tenant, {})
            position = positions.get(event.contract, Position())
            new_position, new_account = _next_state(position, account, event)
            if event.kind == "reset":
                positions.clear()
            elif new_position is not None and event.kind == "fill":
                if new_position.qty == 0:
                    positions.pop(event.contract, None)
                else:
                    positions[event.contract] = new_position
            self._accounts[tenant] = new_account
            self._history.setdefault(tenant, []).append(
                {k: v for k, v in asdict(event).items() if k != "tenant_id"} | {"price": money(event.price)})
            self._processed.add((consumer, event.event_id))
            return True

    def upsert_quote(self, quote: Quote) -> None:
        with self._lock:
            self._quotes[quote.contract] = quote

    def view(self, tenant_id: str) -> "InMemoryTenantView":
        return InMemoryTenantView(self, _require_tenant(tenant_id))

    # Admin: across tenants, for the rebuild.
    def reset_derived(self) -> None:
        with self._lock:
            self._accounts.clear()
            self._positions.clear()
            self._history.clear()
            self._processed = {p for p in self._processed if p[0] != POSITION_CONSUMER}

    def snapshot(self) -> dict:
        with self._lock:
            return {
                tenant: {
                    "account": (money(acct.cash), money(acct.realized_pnl)),
                    "positions": {c: (p.qty, money(p.avg_cost)) for c, p in self._positions.get(tenant, {}).items()},
                }
                for tenant, acct in self._accounts.items()
            }


class InMemoryTenantView:
    def __init__(self, store: InMemoryStore, tenant_id: str):
        self._store = store
        self.tenant_id = tenant_id

    def account(self) -> dict:
        with self._store._lock:
            acct = self._store._accounts.get(self.tenant_id, Account())
        return {"cash": float(acct.cash), "realized_pnl": float(acct.realized_pnl),
                "starting_cash": float(STARTING_CASH)}

    def positions(self) -> pd.DataFrame:
        with self._store._lock:
            rows = [{"contract": c, "qty": p.qty, "avg_cost": float(p.avg_cost)}
                    for c, p in self._store._positions.get(self.tenant_id, {}).items()]
        return pd.DataFrame(rows, columns=POSITION_COLUMNS).sort_values("contract", ignore_index=True)

    def history(self) -> pd.DataFrame:
        with self._store._lock:
            rows = [dict(r, price=float(r["price"])) for r in self._store._history.get(self.tenant_id, [])]
        return pd.DataFrame(rows, columns=HISTORY_COLUMNS).iloc[::-1].reset_index(drop=True)

    def quotes(self) -> pd.DataFrame:
        with self._store._lock:
            rows = [asdict(q) for q in self._store._quotes.values()]
        return pd.DataFrame(rows, columns=QUOTE_COLUMNS)


# --------------------------------------------------------------------------- Postgres

class PostgresStore:
    """Postgres with row-level security.

    `dsn` is for the app and the consumers: an ordinary role, which RLS applies to.
    `admin_dsn` is only for the rebuild (truncate, cross-tenant snapshot); give it a role with
    BYPASSRLS. Leave it unset in the Streamlit app.
    """

    def __init__(self, dsn: str, admin_dsn: str | None = None, check_role: bool = True):
        import psycopg
        self._psycopg = psycopg
        self.dsn = dsn
        self.admin_dsn = admin_dsn
        if check_role:
            self._refuse_rls_bypass()

    def _connect(self, dsn: str | None = None):
        return self._psycopg.connect(dsn or self.dsn)

    def _refuse_rls_bypass(self) -> None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT rolsuper OR rolbypassrls FROM pg_roles WHERE rolname = current_user").fetchone()
        if row and row[0]:
            raise RuntimeError(
                "The Postgres role in this DSN bypasses row-level security (superuser or BYPASSRLS). "
                "Connect the app and consumers as an ordinary role so tenant isolation holds.")

    def init_schema(self) -> None:
        with self._connect(self.admin_dsn) as conn:
            conn.execute(SCHEMA_PATH.read_text())

    @staticmethod
    def _set_tenant(conn, tenant_id: str) -> None:
        # Transaction-local: the setting ends with the transaction, so it cannot leak into the
        # next use of a pooled connection.
        conn.execute("SELECT set_config('app.tenant_id', %s, true)", (_require_tenant(tenant_id),))

    def apply_fill_event(self, event: FillEvent, consumer: str = POSITION_CONSUMER) -> bool:
        tenant = _require_tenant(event.tenant_id)
        with self._connect() as conn, conn.transaction():
            self._set_tenant(conn, tenant)
            claimed = conn.execute(
                "INSERT INTO processed_events (consumer, event_id) VALUES (%s, %s) "
                "ON CONFLICT DO NOTHING RETURNING 1", (consumer, event.event_id)).fetchone()
            if not claimed:
                return False

            acct_row = conn.execute(
                "SELECT cash, realized_pnl FROM accounts WHERE tenant_id = %s FOR UPDATE", (tenant,)).fetchone()
            account = Account(acct_row[0], acct_row[1]) if acct_row else Account()
            pos_row = conn.execute(
                "SELECT qty, avg_cost FROM positions WHERE tenant_id = %s AND contract = %s FOR UPDATE",
                (tenant, event.contract)).fetchone()
            position = Position(pos_row[0], pos_row[1]) if pos_row else Position()

            new_position, new_account = _next_state(position, account, event)
            if event.kind == "reset":
                conn.execute("DELETE FROM positions WHERE tenant_id = %s", (tenant,))
            elif event.kind == "fill":
                if new_position.qty == 0:
                    conn.execute("DELETE FROM positions WHERE tenant_id = %s AND contract = %s",
                                 (tenant, event.contract))
                else:
                    conn.execute(
                        "INSERT INTO positions (tenant_id, contract, qty, avg_cost) VALUES (%s, %s, %s, %s) "
                        "ON CONFLICT (tenant_id, contract) DO UPDATE "
                        "SET qty = EXCLUDED.qty, avg_cost = EXCLUDED.avg_cost, updated_at = now()",
                        (tenant, event.contract, new_position.qty, new_position.avg_cost))
            conn.execute(
                "INSERT INTO accounts (tenant_id, cash, realized_pnl) VALUES (%s, %s, %s) "
                "ON CONFLICT (tenant_id) DO UPDATE "
                "SET cash = EXCLUDED.cash, realized_pnl = EXCLUDED.realized_pnl, updated_at = now()",
                (tenant, new_account.cash, new_account.realized_pnl))
            conn.execute(
                "INSERT INTO fills_log (tenant_id, event_id, order_id, kind, contract, side, qty, price, reason, ts) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                (tenant, event.event_id, event.order_id, event.kind, event.contract, event.side,
                 event.qty, money(event.price), event.reason, event.ts))
            return True

    def upsert_quote(self, quote: Quote) -> None:
        self.upsert_quotes([quote])

    def upsert_quotes(self, quotes: list[Quote]) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO quotes_latest (contract, underlying, strike, expiry, option_type, bid, ask, "
                "underlying_price, ts) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (contract) DO UPDATE SET bid = EXCLUDED.bid, ask = EXCLUDED.ask, "
                "underlying_price = EXCLUDED.underlying_price, ts = EXCLUDED.ts "
                "WHERE quotes_latest.ts <= EXCLUDED.ts",
                [(q.contract, q.underlying, q.strike, q.expiry, q.option_type, q.bid, q.ask,
                  q.underlying_price, q.ts) for q in quotes])

    def view(self, tenant_id: str) -> "PostgresTenantView":
        return PostgresTenantView(self, _require_tenant(tenant_id))

    # Admin: across tenants, for the rebuild. Needs admin_dsn (a BYPASSRLS role).
    def _admin(self):
        if not self.admin_dsn:
            raise RuntimeError("This operation needs admin_dsn (a role with BYPASSRLS)")
        return self._connect(self.admin_dsn)

    def reset_derived(self) -> None:
        with self._admin() as conn:
            conn.execute("TRUNCATE positions, accounts, fills_log")
            conn.execute("DELETE FROM processed_events WHERE consumer = %s", (POSITION_CONSUMER,))

    def snapshot(self) -> dict:
        with self._admin() as conn:
            accounts = conn.execute("SELECT tenant_id, cash, realized_pnl FROM accounts").fetchall()
            positions = conn.execute("SELECT tenant_id, contract, qty, avg_cost FROM positions").fetchall()
        snap = {t: {"account": (money(c), money(r)), "positions": {}} for t, c, r in accounts}
        for tenant, contract, qty, avg in positions:
            snap.setdefault(tenant, {"account": None, "positions": {}})["positions"][contract] = (qty, money(avg))
        return snap


class PostgresTenantView:
    def __init__(self, store: PostgresStore, tenant_id: str):
        self._store = store
        self.tenant_id = tenant_id

    def _query(self, sql: str, params=()) -> list[tuple]:
        with self._store._connect() as conn, conn.transaction():
            self._store._set_tenant(conn, self.tenant_id)
            return conn.execute(sql, params).fetchall()

    # The WHERE clauses below repeat the tenant on purpose: application code filters, and RLS
    # is the backstop if a query ever forgets to.
    def account(self) -> dict:
        rows = self._query("SELECT cash, realized_pnl FROM accounts WHERE tenant_id = %s", (self.tenant_id,))
        cash, realized = rows[0] if rows else (STARTING_CASH, Decimal("0"))
        return {"cash": float(cash), "realized_pnl": float(realized), "starting_cash": float(STARTING_CASH)}

    def positions(self) -> pd.DataFrame:
        rows = self._query("SELECT contract, qty, avg_cost FROM positions WHERE tenant_id = %s ORDER BY contract",
                           (self.tenant_id,))
        df = pd.DataFrame(rows, columns=POSITION_COLUMNS)
        df["avg_cost"] = df["avg_cost"].astype(float)
        return df

    def history(self) -> pd.DataFrame:
        rows = self._query(
            "SELECT ts, kind, contract, side, qty, price, reason, order_id, event_id FROM fills_log "
            "WHERE tenant_id = %s ORDER BY seq DESC", (self.tenant_id,))
        df = pd.DataFrame(rows, columns=HISTORY_COLUMNS)
        df["price"] = df["price"].astype(float)
        return df

    def quotes(self) -> pd.DataFrame:
        with self._store._connect() as conn:
            rows = conn.execute(f"SELECT {', '.join(QUOTE_COLUMNS)} FROM quotes_latest").fetchall()
        df = pd.DataFrame(rows, columns=QUOTE_COLUMNS)
        for col in ("strike", "bid", "ask", "underlying_price"):
            df[col] = df[col].astype(float)
        df["expiry"] = df["expiry"].astype(str)
        return df
