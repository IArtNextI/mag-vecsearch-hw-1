"""Sections 3.1 and 3.2.2: dense vectors for ``hw4`` and a second collection with ColBERT.

Run with ``uv run --no-sync python -m hw4.hybrid_upload`` after ``hw4.sparse_upload``.
"""

import time
from collections.abc import Iterator

from qdrant_client import QdrantClient, models

from hw4 import encoders
from hw4.data import RESULTS_DIR, Payload, Record, load_scifact, write_jsonl
from hw4.qdrant import (
    HYBRID,
    TEXT,
    add_vectors,
    check_vectors,
    connect,
    create_bm25_index,
    recreate_collection,
    wait_until_green,
)
from hw4.sparse_upload import DENSE_SIZE

LATE = "hw4_colbert"
COLBERT_SIZE = 96
ENCODE_BATCH_SIZE = 16
SCROLL_BATCH_SIZE = 256


def by_length(corpus: dict[int, Payload]) -> list[int]:
    """Ids from short to long documents: batches of similar lengths contain less padding."""
    return sorted(corpus, key=lambda i: len(corpus[i][TEXT]))


def add_dense(client: QdrantClient, corpus: dict[int, Payload]) -> Record:
    model = encoders.dense_model(encoders.DENSE, encoders.DOCUMENTS)
    ids = by_length(corpus)
    start = time.perf_counter()
    embeddings = model.embed([corpus[i][TEXT] for i in ids], batch_size=ENCODE_BATCH_SIZE)
    vectors = [(i, vector.tolist()) for i, vector in zip(ids, embeddings, strict=True)]
    encoded = time.perf_counter()
    add_vectors(client, HYBRID, "dense", vectors)
    uploaded = time.perf_counter()
    check_vectors(client, HYBRID, "dense", len(corpus))
    return {
        "method": "dense",
        "model": encoders.DENSE,
        "encode_time": encoded - start,
        "upload_time": uploaded - encoded,
        "total_time": uploaded - start,
    }


def create_late(client: QdrantClient) -> None:
    recreate_collection(
        client,
        LATE,
        vectors_config={
            "dense": models.VectorParams(size=DENSE_SIZE, distance=models.Distance.COSINE),
            "colbert": models.VectorParams(
                size=COLBERT_SIZE,
                distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
                hnsw_config=models.HnswConfigDiff(m=0),  # only reranks, no graph is needed
            ),
        },
    )
    create_bm25_index(client, LATE)


def read_points(client: QdrantClient) -> Iterator[models.PointStruct]:
    """Read payloads and dense vectors that are already in ``hw4``."""
    offset = None
    while True:
        records, offset = client.scroll(
            HYBRID, limit=SCROLL_BATCH_SIZE, offset=offset, with_vectors=["dense"]
        )
        for record in records:
            yield models.PointStruct(id=record.id, vector=record.vector, payload=record.payload)
        if offset is None:
            return


def fill_late(client: QdrantClient, corpus: dict[int, Payload]) -> Record:
    model = encoders.colbert_model(encoders.DOCUMENTS)
    start = time.perf_counter()
    client.upload_points(LATE, points=read_points(client), batch_size=128, wait=True)
    ids = by_length(corpus)
    embeddings = model.embed([corpus[i][TEXT] for i in ids], batch_size=ENCODE_BATCH_SIZE)
    # Token vectors of the whole corpus are large, so they are uploaded while being encoded.
    vectors = ((i, vector.tolist()) for i, vector in zip(ids, embeddings, strict=True))
    add_vectors(client, LATE, "colbert", vectors, batch_size=16)
    total = time.perf_counter() - start
    for field in ("dense", "colbert"):
        check_vectors(client, LATE, field, len(corpus))
    return {"method": "colbert", "model": encoders.COLBERT, "total_time": total}


def main() -> None:
    client = connect()
    corpus = load_scifact().corpus
    records = [add_dense(client, corpus)]
    print(records[-1], flush=True)
    create_late(client)
    records.append(fill_late(client, corpus))
    print(records[-1], flush=True)
    for name in (HYBRID, LATE):
        wait_until_green(client, name)
    write_jsonl(RESULTS_DIR / "hybrid_upload_results.jsonl", records)


if __name__ == "__main__":
    main()
