"""Collections of section 2 and the ways to fill them.

Run with ``uv run python -m hw3.upload``. Compares batch sizes and the number of processes,
and leaves both collections filled and indexed.
"""

import time
from collections.abc import Callable, Iterator

import numpy as np
from qdrant_client import QdrantClient, models

from hw3.data import RESULTS_DIR, Record, batched, iter_payloads, load_vectors, write_jsonl
from hw3.qdrant import DIM, connect, describe, recreate_collection, wait_until_green

SINGLE = "single_unnamed"
MULTIPLE = "multiple_named"
VECTOR_NAMES = ("clip_default", "clip_tuned")

UPSERT_BATCH_SIZES = (64, 256, 1024)
BATCH_SIZE = 256
PARALLEL = (1, 2, 4)


def create_single(client: QdrantClient) -> None:
    recreate_collection(
        client,
        SINGLE,
        vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE),
    )


def create_multiple(client: QdrantClient) -> None:
    recreate_collection(
        client,
        MULTIPLE,
        vectors_config={
            "clip_default": models.VectorParams(size=DIM, distance=models.Distance.COSINE),
            "clip_tuned": models.VectorParams(
                size=DIM,
                distance=models.Distance.COSINE,
                hnsw_config=models.HnswConfigDiff(m=36, ef_construct=300),
            ),
        },
        hnsw_config=models.HnswConfigDiff(m=32, ef_construct=256),
    )


def iter_points(vectors: np.ndarray, *, named: bool) -> Iterator[models.PointStruct]:
    """Read the dataset lazily; with ``named`` the same vector is stored under both names."""
    for i, (vector, payload) in enumerate(zip(vectors, iter_payloads(), strict=True)):
        values = vector.tolist()
        yield models.PointStruct(
            id=i,
            vector=dict.fromkeys(VECTOR_NAMES, values) if named else values,
            payload=payload,
        )


def upsert_all(
    client: QdrantClient, name: str, points: Iterator[models.PointStruct], batch_size: int
) -> None:
    for batch in batched(points, batch_size):
        client.upsert(name, points=batch, wait=True)


def measure(name: str, method: str, upload: Callable[[], None], **params: int) -> Record:
    start = time.perf_counter()
    upload()
    record = {
        "collection": name,
        "method": method,
        **params,
        "upload_time": time.perf_counter() - start,
    }
    print(record, flush=True)
    return record


def finish_indexing(client: QdrantClient, name: str, size: int) -> None:
    print(f"{name}: indexed {wait_until_green(client, name):.0f} s after the upload")
    describe(client, name)
    count = client.count(name, exact=True).count
    if count != size:
        raise RuntimeError(f"{name}: {count} points, expected {size}")


def main() -> None:
    """Measure the uploads one by one.

    Indexing goes on in the background after an upload, so a collection is removed or fully
    indexed before the other one is filled. Otherwise it would slow the next measurement down.
    """
    client = connect()
    vectors = load_vectors()
    records: list[Record] = []

    for size in UPSERT_BATCH_SIZES:
        create_single(client)
        points = iter_points(vectors, named=False)
        records.append(
            measure(
                SINGLE,
                "upsert",
                lambda points=points, size=size: upsert_all(client, SINGLE, points, size),
                batch_size=size,
                parallel=1,
            )
        )
    client.delete_collection(SINGLE)
    create_multiple(client)
    points = iter_points(vectors, named=True)
    records.append(
        measure(
            MULTIPLE,
            "upsert",
            lambda: upsert_all(client, MULTIPLE, points, BATCH_SIZE),
            batch_size=BATCH_SIZE,
            parallel=1,
        )
    )

    client.delete_collection(MULTIPLE)
    for parallel in PARALLEL:
        create_single(client)
        records.append(
            measure(
                SINGLE,
                "upload_points",
                lambda parallel=parallel: client.upload_points(
                    SINGLE,
                    points=iter_points(vectors, named=False),
                    batch_size=BATCH_SIZE,
                    parallel=parallel,
                    wait=True,
                ),
                batch_size=BATCH_SIZE,
                parallel=parallel,
            )
        )
    finish_indexing(client, SINGLE, len(vectors))
    for parallel in PARALLEL:
        create_multiple(client)
        records.append(
            measure(
                MULTIPLE,
                "upload_collection",
                lambda parallel=parallel: client.upload_collection(
                    MULTIPLE,
                    vectors=dict.fromkeys(VECTOR_NAMES, vectors),
                    payload=iter_payloads(),
                    ids=range(len(vectors)),
                    batch_size=BATCH_SIZE,
                    parallel=parallel,
                    wait=True,
                ),
                batch_size=BATCH_SIZE,
                parallel=parallel,
            )
        )
    finish_indexing(client, MULTIPLE, len(vectors))
    write_jsonl(RESULTS_DIR / "upload_results.jsonl", records)


if __name__ == "__main__":
    main()
