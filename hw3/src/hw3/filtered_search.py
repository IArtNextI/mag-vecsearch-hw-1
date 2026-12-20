"""Search with the filters from ``tests.jsonl``, with and without ACORN (sections 3.1-3.3).

Run with ``uv run python -m hw3.filtered_search``.
"""

from dataclasses import dataclass

import numpy as np
from qdrant_client import QdrantClient, models

from hw3.conditions import build_filter
from hw3.data import (
    NO_ID,
    RESULTS_DIR,
    TESTS_PATH,
    TOP_K,
    Record,
    iter_payloads,
    load_vectors,
    pad_rows,
    read_jsonl,
    write_jsonl,
)
from hw3.qdrant import (
    DIM,
    connect,
    describe,
    payload_index_sizes,
    recreate_collection,
    summarize,
    timed_search,
    wait_until_green,
)

COLLECTION = "filtered"
PAYLOAD_INDEXES = {"similarity": models.PayloadSchemaType.FLOAT}  # the only field in the filters

EF_VALUES = (None, 32, 200)  # None is the default: ef_construct, that is 100
ACORN_MAX_SELECTIVITY = (0.2, 0.4, 0.7, 1.0)  # 0.4 is the default
REPEATS = 3


@dataclass(frozen=True)
class FilteredQueries:
    vectors: np.ndarray
    filters: list[models.Filter | None]
    truth: np.ndarray


def load_queries() -> FilteredQueries:
    vectors, filters, truth = [], [], []
    for test in read_jsonl(TESTS_PATH):
        vectors.append(np.array(test["query"], dtype=np.float32))
        filters.append(build_filter(test["conditions"]))
        truth.append(test["closest_ids"])
    return FilteredQueries(np.stack(vectors), filters, pad_rows(truth, TOP_K))


def prepare_collection(client: QdrantClient) -> None:
    """Create payload indexes before the upload, so that HNSW gets extra edges for them."""
    recreate_collection(
        client,
        COLLECTION,
        vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE),
    )
    for field, schema in PAYLOAD_INDEXES.items():
        client.create_payload_index(COLLECTION, field_name=field, field_schema=schema, wait=True)
    vectors = load_vectors()
    client.upload_collection(
        COLLECTION,
        vectors=vectors,
        payload=iter_payloads(),
        ids=range(len(vectors)),
        batch_size=256,
        parallel=2,
        wait=True,
    )
    wait_until_green(client, COLLECTION)
    describe(client, COLLECTION)
    print("Payload indexes:", payload_index_sizes(client, COLLECTION, PAYLOAD_INDEXES))


def evaluate(
    client: QdrantClient,
    queries: FilteredQueries,
    ef: int | None,
    max_selectivity: float | None = None,
) -> Record:
    """Run all queries ``REPEATS`` times and report the run with the median total time.

    ACORN is used if ``max_selectivity`` is given. Almost half of the queries have no filter,
    so the metrics of those with a filter are also reported separately.
    """
    acorn = (
        models.AcornSearchParams(enable=True, max_selectivity=max_selectivity)
        if max_selectivity is not None
        else None
    )
    runs = [
        timed_search(
            client,
            COLLECTION,
            queries.vectors,
            limit=TOP_K,
            filters=queries.filters,
            params=models.SearchParams(hnsw_ef=ef, acorn=acorn),
        )
        for _ in range(REPEATS)
    ]
    found, times = sorted(runs, key=lambda run: run[1].sum())[REPEATS // 2]

    has_filter = np.array([f is not None for f in queries.filters])
    wrong_count = (found != NO_ID).sum(axis=1) != (queries.truth != NO_ID).sum(axis=1)
    record: Record = {"ef": ef or "default"}
    if max_selectivity is not None:
        record["acorn_max_selectivity"] = max_selectivity
    record |= summarize(found, queries.truth, times)
    record["wrong_result_count"] = int(wrong_count.sum())
    record["with_filter"] = summarize(
        found[has_filter], queries.truth[has_filter], times[has_filter]
    )
    print(record, flush=True)
    return record


def main() -> None:
    client = connect()
    prepare_collection(client)
    queries = load_queries()
    baseline: list[Record] = []
    acorn: list[Record] = []
    # A baseline goes right before the ACORN runs with the same ef, to reduce the effect of drift.
    for ef in EF_VALUES:
        baseline.append(evaluate(client, queries, ef))
        acorn += [evaluate(client, queries, ef, value) for value in ACORN_MAX_SELECTIVITY]
    write_jsonl(RESULTS_DIR / "filtered_search_results.jsonl", baseline)
    write_jsonl(RESULTS_DIR / "filtered_search_acorn_results.jsonl", acorn)


if __name__ == "__main__":
    main()
