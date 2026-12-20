"""Exact nearest neighbours of every vector, found by Qdrant with ``exact=True``.

Run with ``uv run python -m hw3.ground_truth``.
"""

import time
from collections.abc import Iterator

import numpy as np
from qdrant_client import QdrantClient, models
from tqdm import tqdm

from hw3.data import GROUND_TRUTH_PATH, TOP_K, load_vectors, pad_rows, write_jsonl
from hw3.metrics import drop_self
from hw3.qdrant import DIM, connect, recreate_collection, wait_until_green

COLLECTION = "ground_truth"
BATCH_SIZE = 100


def exact_neighbours(
    client: QdrantClient, collection: str, vectors: np.ndarray, k: int = TOP_K
) -> Iterator[list[int]]:
    """Yield ids of the ``k`` most similar points for every vector, the vector itself excluded."""
    found: list[list[int]] = []
    for start in tqdm(range(0, len(vectors), BATCH_SIZE), desc="exact search"):
        requests = [
            models.QueryRequest(query=vector, limit=k + 1, params=models.SearchParams(exact=True))
            for vector in vectors[start : start + BATCH_SIZE].tolist()
        ]
        responses = client.query_batch_points(collection, requests=requests)
        found += [[int(point.id) for point in response.points] for response in responses]
    yield from drop_self(pad_rows(found, k + 1), k).tolist()


def main() -> None:
    client = connect()
    vectors = load_vectors()
    recreate_collection(
        client,
        COLLECTION,
        vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE),
        # The search is exhaustive, so do not waste time on building the graph.
        hnsw_config=models.HnswConfigDiff(m=0),
    )
    client.upload_collection(COLLECTION, vectors=vectors, ids=range(len(vectors)), wait=True)
    wait_until_green(client, COLLECTION)

    start = time.perf_counter()
    neighbours = exact_neighbours(client, COLLECTION, vectors)
    write_jsonl(GROUND_TRUTH_PATH, ({str(i): ids} for i, ids in enumerate(neighbours)))
    print(f"Exact search took {time.perf_counter() - start:.1f} s")
    client.delete_collection(COLLECTION)


if __name__ == "__main__":
    main()
