"""The event log: Kafka in production, an in-memory stand-in for tests and the local demo.

Both implement the same two-method surface the services use:

    producer = bus.producer();  producer.produce(topic, key, value_bytes);  producer.flush()
    consumer = bus.consumer([topic], group_id);  msg = consumer.poll(1.0);  consumer.commit(msg)

Consumers commit offsets by hand, after the work for a message is done, so a crash replays
the message rather than losing it (at-least-once). Consumers then drop duplicates by
`event_id`, which makes the end result effectively once.
"""
from __future__ import annotations

import threading
import zlib
from collections import defaultdict
from dataclasses import dataclass


@dataclass
class Message:
    topic: str
    partition: int
    offset: int
    key: str | None
    value: bytes


class InMemoryBus:
    """A Kafka-shaped log in one process: partitioned topics, consumer groups, committed offsets.

    Keys hash to partitions the way Kafka's do, so one tenant's events stay in order. Used by the
    tests and by `options_app.py` when no Kafka is configured.
    """

    def __init__(self, partitions: int = 3):
        self.partitions = partitions
        self._log: dict[str, list[list[tuple[str | None, bytes]]]] = {}
        self._committed: dict[tuple[str, str, int], int] = defaultdict(int)
        self._lock = threading.RLock()

    def _topic(self, topic: str):
        if topic not in self._log:
            self._log[topic] = [[] for _ in range(self.partitions)]
        return self._log[topic]

    def _partition_for(self, key: str | None) -> int:
        return zlib.crc32((key or "").encode()) % self.partitions

    def append(self, topic: str, key: str | None, value: bytes) -> None:
        with self._lock:
            self._topic(topic)[self._partition_for(key)].append((key, value))

    def read(self, topic: str, partition: int, offset: int):
        with self._lock:
            records = self._topic(topic)[partition]
            return records[offset] if offset < len(records) else None

    def end_offsets(self, topic: str) -> list[int]:
        with self._lock:
            return [len(p) for p in self._topic(topic)]

    def committed(self, group_id: str, topic: str, partition: int) -> int:
        with self._lock:
            return self._committed[(group_id, topic, partition)]

    def commit(self, group_id: str, msg: Message) -> None:
        with self._lock:
            self._committed[(group_id, msg.topic, msg.partition)] = msg.offset + 1

    def producer(self) -> "InMemoryProducer":
        return InMemoryProducer(self)

    def consumer(self, topics: list[str], group_id: str, from_beginning: bool = False) -> "InMemoryConsumer":
        return InMemoryConsumer(self, topics, group_id, from_beginning)


class InMemoryProducer:
    def __init__(self, bus: InMemoryBus):
        self.bus = bus

    def produce(self, topic: str, key: str | None, value: bytes) -> None:
        self.bus.append(topic, key, value)

    def flush(self, timeout: float = 10.0) -> int:
        return 0


class InMemoryConsumer:
    def __init__(self, bus: InMemoryBus, topics: list[str], group_id: str, from_beginning: bool):
        self.bus = bus
        self.group_id = group_id
        self._positions = {
            (t, p): 0 if from_beginning else bus.committed(group_id, t, p)
            for t in topics for p in range(bus.partitions)
        }
        self._order = list(self._positions)
        self._next = 0

    def poll(self, timeout: float = 0.0) -> Message | None:
        # Round-robin over partitions, like a Kafka consumer fetching from several.
        for i in range(len(self._order)):
            topic, partition = self._order[(self._next + i) % len(self._order)]
            offset = self._positions[(topic, partition)]
            record = self.bus.read(topic, partition, offset)
            if record is not None:
                self._positions[(topic, partition)] = offset + 1
                self._next = (self._next + i + 1) % len(self._order)
                return Message(topic, partition, offset, record[0], record[1])
        return None

    def at_end(self) -> bool:
        return all(
            self._positions[(t, p)] >= end
            for t in {t for t, _ in self._order}
            for p, end in enumerate(self.bus.end_offsets(t))
        )

    def commit(self, msg: Message) -> None:
        self.bus.commit(self.group_id, msg)

    def close(self) -> None:
        pass


class KafkaBus:
    """confluent-kafka behind the same surface as InMemoryBus.

    `config` holds librdkafka settings shared by producers and consumers, e.g.
    {"bootstrap.servers": "localhost:9092"} plus SASL settings for a managed cluster.
    """

    def __init__(self, config: dict):
        self.config = dict(config)

    def producer(self) -> "KafkaProducer":
        return KafkaProducer(self.config)

    def consumer(self, topics: list[str], group_id: str, from_beginning: bool = False) -> "KafkaConsumer":
        return KafkaConsumer(self.config, topics, group_id, from_beginning)


class KafkaProducer:
    def __init__(self, config: dict):
        from confluent_kafka import Producer
        # Idempotent producer: retries never write a duplicate, and order per partition holds.
        self._producer = Producer({**config, "enable.idempotence": True, "acks": "all"})

    def produce(self, topic: str, key: str | None, value: bytes) -> None:
        self._producer.produce(topic, key=key.encode() if key else None, value=value)
        self._producer.poll(0)

    def flush(self, timeout: float = 10.0) -> int:
        remaining = self._producer.flush(timeout)
        if remaining:
            raise RuntimeError(f"{remaining} Kafka message(s) not delivered within {timeout}s")
        return remaining


class KafkaConsumer:
    def __init__(self, config: dict, topics: list[str], group_id: str, from_beginning: bool):
        from confluent_kafka import Consumer, OFFSET_BEGINNING
        self._consumer = Consumer({
            **config,
            "group.id": group_id,
            "enable.auto.commit": False,
            "auto.offset.reset": "earliest",
            "enable.partition.eof": True,
        })
        self._eof: set[tuple[str, int]] = set()
        self._assigned: set[tuple[str, int]] = set()

        if from_beginning:
            # Read every partition from offset 0 without joining the group. A reader that always
            # starts over (the fill engine's quote cache, a rebuild) gains nothing from group
            # membership, and joining would make it wait out the session timeout of a previous
            # member that died without leaving.
            from confluent_kafka import TopicPartition
            partitions = []
            for topic in topics:
                meta = self._consumer.list_topics(topic, timeout=10).topics.get(topic)
                if meta is None or meta.error is not None or not meta.partitions:
                    raise RuntimeError(f"Kafka topic {topic!r} not found; run `python -m paper_options create-topics`")
                partitions += [TopicPartition(topic, p, OFFSET_BEGINNING) for p in meta.partitions]
            self._consumer.assign(partitions)
            self._assigned = {(p.topic, p.partition) for p in partitions}
        else:
            def on_assign(consumer, partitions):
                self._assigned |= {(p.topic, p.partition) for p in partitions}

            def on_revoke(consumer, partitions):
                self._assigned -= {(p.topic, p.partition) for p in partitions}

            self._consumer.subscribe(topics, on_assign=on_assign, on_revoke=on_revoke)

    def poll(self, timeout: float = 1.0) -> Message | None:
        from confluent_kafka import KafkaError
        msg = self._consumer.poll(timeout)
        if msg is None:
            return None
        if msg.error():
            if msg.error().code() == KafkaError._PARTITION_EOF:
                self._eof.add((msg.topic(), msg.partition()))
                return None
            raise RuntimeError(f"Kafka consumer error: {msg.error()}")
        self._eof.discard((msg.topic(), msg.partition()))
        key = msg.key().decode() if msg.key() else None
        return Message(msg.topic(), msg.partition(), msg.offset(), key, msg.value())

    def at_end(self) -> bool:
        return bool(self._assigned) and self._assigned <= self._eof

    def commit(self, msg: Message) -> None:
        from confluent_kafka import TopicPartition
        self._consumer.commit(offsets=[TopicPartition(msg.topic, msg.partition, msg.offset + 1)],
                              asynchronous=False)

    def close(self) -> None:
        self._consumer.close()
