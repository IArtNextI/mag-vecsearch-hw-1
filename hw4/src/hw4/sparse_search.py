"""Sections 2.2 and 2.3: search with BM25, SPLADE and OpenSearch in collection ``hw4``.

Run with ``uv run --no-sync python -m hw4.sparse_search`` after ``hw4.sparse_upload``.
"""

from random import Random

from qdrant_client import QdrantClient, models

from hw4 import encoders
from hw4.data import RESULTS_DIR, TOP_K, load_scifact, write_jsonl
from hw4.metrics import summarize
from hw4.qdrant import HYBRID, TEXT, connect, point_ids, timed_search, wait_until_green
from hw4.sparse_upload import SPARSE_MODELS

SAMPLE_SIZE = 100
SEED = 42


def search_payload(client: QdrantClient, text: str) -> list[int]:
    query = models.TextQuery(text=text)
    return point_ids(
        client.query_points(HYBRID, query=query, using=TEXT, limit=TOP_K, with_payload=False)
    )


def encode_query(field: str, text: str) -> models.SparseVector:
    model = encoders.sparse_model(SPARSE_MODELS[field])
    return encoders.to_sparse_vector(next(iter(model.query_embed(text))))


def search_vector(client: QdrantClient, field: str, query: models.SparseVector) -> list[int]:
    return point_ids(
        client.query_points(HYBRID, query=query, using=field, limit=TOP_K, with_payload=False)
    )


def main() -> None:
    client = connect()
    data = load_scifact()
    test = data.qrels["test"]
    wait_until_green(client, HYBRID)

    found, times = timed_search(
        data.queries, lambda text: search_payload(client, text), "bm25_payload"
    )
    write_jsonl(RESULTS_DIR / "bm25_payload_search_results.jsonl", [summarize(found, test, times)])

    for field in SPARSE_MODELS:
        found, times = timed_search(
            data.queries,
            lambda text, field=field: search_vector(client, field, encode_query(field, text)),
            field,
        )
        write_jsonl(RESULTS_DIR / f"{field}_search_results.jsonl", [summarize(found, test, times)])

    # The sample is drawn from the test queries, so that MRR@10 is defined for all of them.
    sample = Random(SEED).sample(sorted(test), SAMPLE_SIZE)
    embeddings = {data.queries[i]: encode_query("splade", data.queries[i]) for i in sample}
    found, times = timed_search(
        {i: data.queries[i] for i in sample},
        lambda text: search_vector(client, "splade", embeddings[text]),
        "splade_precomputed",
    )
    sampled = {i: test[i] for i in sample}
    write_jsonl(
        RESULTS_DIR / "splade_precomputed_search_results.jsonl", [summarize(found, sampled, times)]
    )


if __name__ == "__main__":
    main()
