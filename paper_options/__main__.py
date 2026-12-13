"""Run one service against Kafka and Postgres.

    python -m paper_options init-db        # create tables and RLS policies (admin DSN)
    python -m paper_options create-topics  # market.quotes (compacted), orders and fills (kept forever)
    python -m paper_options prices         # simulator -> market.quotes
    python -m paper_options fills          # orders + quotes -> fills
    python -m paper_options positions      # fills -> Postgres
    python -m paper_options quotes         # market.quotes -> Postgres quotes_latest
    python -m paper_options rebuild        # truncate derived tables, replay fills from offset 0

Configuration (environment):
    KAFKA_BOOTSTRAP_SERVERS   default localhost:9092 (plus optional KAFKA_SECURITY_PROTOCOL,
                              KAFKA_SASL_MECHANISM, KAFKA_SASL_USERNAME, KAFKA_SASL_PASSWORD)
    PAPER_POSTGRES_DSN        ordinary role (RLS applies) for the consumers
    PAPER_POSTGRES_ADMIN_DSN  BYPASSRLS role, only for init-db and rebuild
    PAPER_FILL_AT             cross (buy at ask, sell at bid; default) or mid
    PAPER_PRICE_INTERVAL      seconds between quote rounds, default 1
"""
from __future__ import annotations

import argparse
import os
import sys

from .bus import KafkaBus
from .runtime import kafka_config
from .services import create_topics, FillEngine, PositionConsumer, PriceProducer, QuoteCache, rebuild


def _store(admin: bool = False):
    from .store import PostgresStore
    dsn = os.environ["PAPER_POSTGRES_DSN"]
    admin_dsn = os.getenv("PAPER_POSTGRES_ADMIN_DSN")
    if admin and not admin_dsn:
        sys.exit("This command needs PAPER_POSTGRES_ADMIN_DSN (a role with BYPASSRLS)")
    return PostgresStore(dsn, admin_dsn=admin_dsn)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m paper_options")
    parser.add_argument("service", choices=["init-db", "create-topics", "prices", "fills", "positions", "quotes", "rebuild"])
    args = parser.parse_args(argv)

    if args.service == "init-db":
        from .store import PostgresStore
        admin_dsn = os.getenv("PAPER_POSTGRES_ADMIN_DSN")
        if not admin_dsn:
            sys.exit("init-db needs PAPER_POSTGRES_ADMIN_DSN")
        PostgresStore(admin_dsn, admin_dsn=admin_dsn, check_role=False).init_schema()
        print("Schema ready.")
        return

    bus = KafkaBus(kafka_config())
    if args.service == "create-topics":
        created = create_topics(bus.config, partitions=int(os.getenv("PAPER_PARTITIONS", "3")),
                                replication=int(os.getenv("PAPER_REPLICATION", "1")))
        print(f"Topics created: {', '.join(created) or 'none (all exist)'}")
        return
    print(f"paper_options {args.service}: Kafka at {bus.config['bootstrap.servers']}", flush=True)
    if args.service == "prices":
        PriceProducer(bus).run(interval=float(os.getenv("PAPER_PRICE_INTERVAL", "1")))
    elif args.service == "fills":
        FillEngine(bus, fill_at=os.getenv("PAPER_FILL_AT", "cross")).run()
    elif args.service == "positions":
        PositionConsumer(bus, _store()).run()
    elif args.service == "quotes":
        QuoteCache(bus, _store()).run()
    elif args.service == "rebuild":
        store = _store(admin=True)
        before = store.snapshot()
        after = rebuild(bus, store)
        print(f"Rebuilt {len(after)} tenant(s). Matches pre-rebuild state: {before == after}")


if __name__ == "__main__":
    main()
