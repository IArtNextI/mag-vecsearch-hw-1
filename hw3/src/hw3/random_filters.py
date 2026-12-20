"""Filters of every type on a random dataset (section 3.4).

Run with ``uv run python -m hw3.random_filters``.
"""

import random
from collections import Counter
from collections.abc import Iterator

import numpy as np
from qdrant_client import QdrantClient, models

from hw3.data import RESULTS_DIR, TOP_K, Payload, Record, write_jsonl
from hw3.filter_cases import PAYLOAD_INDEXES, FilterCase, filter_cases
from hw3.payload_generator import one_random_payload_please
from hw3.qdrant import (
    connect,
    describe,
    payload_index_sizes,
    recreate_collection,
    summarize,
    timed_search,
    wait_until_green,
)

COLLECTION = "random_filters"
SIZE = 200_000
RANDOM_DIM = 384
N_QUERIES = 200
SEED = 42
KNOWN_UUID_ID = 12_345


def iter_payloads(size: int) -> Iterator[Payload]:
    """The same payloads on every call."""
    random.seed(SEED)
    for i in range(size):
        yield one_random_payload_please(i)


def iter_points(size: int) -> Iterator[models.PointStruct]:
    rng = np.random.default_rng(SEED)
    for i, payload in enumerate(iter_payloads(size)):
        vector = rng.standard_normal(RANDOM_DIM, dtype=np.float32)
        yield models.PointStruct(id=i, vector=vector.tolist(), payload=payload)


def build_cases(size: int) -> tuple[list[FilterCase], Counter[str]]:
    """Filters and the number of points that satisfy each of them according to Python."""
    known_uuid = next(p["text_data"] for p in iter_payloads(size) if p["id"] == KNOWN_UUID_ID + 100)
    cases = filter_cases(known_uuid)
    expected: Counter[str] = Counter()
    for i, payload in enumerate(iter_payloads(size)):
        expected.update(case.name for case in cases if case.matches(i, payload))
    return cases, expected


def prepare_collection(client: QdrantClient) -> None:
    recreate_collection(
        client,
        COLLECTION,
        vectors_config=models.VectorParams(size=RANDOM_DIM, distance=models.Distance.COSINE),
    )
    for field, schema in PAYLOAD_INDEXES.items():
        client.create_payload_index(COLLECTION, field_name=field, field_schema=schema, wait=True)
    client.upload_points(COLLECTION, iter_points(SIZE), batch_size=256, parallel=2, wait=True)
    wait_until_green(client, COLLECTION)
    describe(client, COLLECTION)
    print("Payload indexes:", payload_index_sizes(client, COLLECTION, PAYLOAD_INDEXES))


def check_counts(client: QdrantClient, cases: list[FilterCase], expected: Counter[str]) -> None:
    """Compare the number of points matching each filter with the one found by Python."""
    for case in cases:
        count = client.count(COLLECTION, count_filter=case.query_filter, exact=True).count
        if count != expected[case.name]:
            raise RuntimeError(
                f"{case.name}: {count} points in Qdrant, {expected[case.name]} in Python"
            )
    print(f"All {len(cases)} filters match as many points as in Python", flush=True)


def evaluate(client: QdrantClient, case: FilterCase, count: int, queries: np.ndarray) -> Record:
    """Compare HNSW results with the exhaustive search; ``count`` points match the filter."""
    filters = [case.query_filter] * len(queries)
    truth, exact_times = timed_search(
        client,
        COLLECTION,
        queries,
        limit=TOP_K,
        filters=filters,
        params=models.SearchParams(exact=True),
    )
    found, times = timed_search(client, COLLECTION, queries, limit=TOP_K, filters=filters)
    record: Record = {
        "filter": case.name,
        "data_type": case.data_type,
        "matching_points": count,
        "selectivity": count / SIZE,
        **summarize(found, truth, times),
        "exact_QPS": len(queries) / float(exact_times.sum()),
    }
    print(record, flush=True)
    return record


def main() -> None:
    client = connect()
    prepare_collection(client)
    cases, expected = build_cases(SIZE)
    check_counts(client, cases, expected)
    queries = np.random.default_rng(SEED + 1).standard_normal(
        (N_QUERIES, RANDOM_DIM), dtype=np.float32
    )
    write_jsonl(
        RESULTS_DIR / "random_filters_results.jsonl",
        [evaluate(client, case, expected[case.name], queries) for case in cases],
    )


if __name__ == "__main__":
    main()
