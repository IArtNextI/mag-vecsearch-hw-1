"""Unfiltered search in the collections of section 2.

Run with ``uv run python -m hw3.search`` after ``hw3.upload`` and ``hw3.ground_truth``.
"""

import numpy as np
from qdrant_client import QdrantClient, models

from hw3.data import RESULTS_DIR, TOP_K, Record, load_neighbours, load_vectors, write_jsonl
from hw3.metrics import drop_self
from hw3.qdrant import connect, describe, summarize, timed_search, wait_until_green
from hw3.upload import MULTIPLE, SINGLE, VECTOR_NAMES

GOOD_PRECISION = 0.95  # Precision@10 that is enough to try trading some of it for speed

# Name of the results file -> collection and the vector in it.
TARGETS: dict[str, tuple[str, str | None]] = {
    SINGLE: (SINGLE, None),
    **{name: (MULTIPLE, name) for name in VECTOR_NAMES},
}


def hnsw_params(client: QdrantClient, collection: str, using: str | None) -> dict[str, int]:
    """Parameters the index was built with: those of the vector override the collection ones."""
    config = client.get_collection(collection).config
    vectors = config.params.vectors
    own = vectors[using].hnsw_config if isinstance(vectors, dict) and using else None
    return {
        "m": own.m if own and own.m is not None else config.hnsw_config.m,
        "ef_construct": own.ef_construct
        if own and own.ef_construct is not None
        else config.hnsw_config.ef_construct,
    }


def evaluate(
    client: QdrantClient,
    target: str,
    vectors: np.ndarray,
    truth: np.ndarray,
    ef: int | None = None,
) -> Record:
    """Find neighbours of every vector; without ``ef`` Qdrant uses ``ef_construct`` instead."""
    collection, using = TARGETS[target]
    params = models.SearchParams(hnsw_ef=ef) if ef else None
    # The query itself is normally found as well, hence one extra result.
    found, times = timed_search(
        client, collection, vectors, limit=TOP_K + 1, using=using, params=params
    )
    record = hnsw_params(client, collection, using)
    if ef:
        record["ef"] = ef
    record |= summarize(drop_self(found, TOP_K), truth, times)
    print(target, record, flush=True)
    return record


def compare_graphs(client: QdrantClient, vectors: np.ndarray, truth: np.ndarray) -> None:
    """Search the denser graph of ``clip_default`` with the ef that ``single_unnamed`` uses.

    By default ef equals ef_construct, so the main runs differ in both the graph and ef.
    """
    ef = hnsw_params(client, SINGLE, None)["ef_construct"]
    write_jsonl(
        RESULTS_DIR / f"clip_default_ef_search_{ef}_results.jsonl",
        [evaluate(client, "clip_default", vectors, truth, ef)],
    )


def main() -> None:
    client = connect()
    vectors = load_vectors()
    truth = load_neighbours()
    for collection in (SINGLE, MULTIPLE):
        wait_until_green(client, collection)
        describe(client, collection)

    records: dict[str, Record] = {}
    for target in TARGETS:
        records[target] = evaluate(client, target, vectors, truth)
        write_jsonl(RESULTS_DIR / f"{target}_results.jsonl", [records[target]])

    fastest = max(records, key=lambda target: records[target]["QPS"])
    ef = 50 if records[fastest]["Precision@10"] >= GOOD_PRECISION else 200
    print(f"The fastest is {fastest}, trying ef={ef}")
    write_jsonl(
        RESULTS_DIR / f"{fastest}_ef_search_{ef}_results.jsonl",
        [evaluate(client, fastest, vectors, truth, ef)],
    )
    compare_graphs(client, vectors, truth)


if __name__ == "__main__":
    main()
