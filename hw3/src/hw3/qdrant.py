"""Helpers around the Qdrant client."""

import os
import time
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from qdrant_client import QdrantClient, models

from hw3.data import TOP_K, pad_rows
from hw3.metrics import precisions

DIM = 512
WARMUP_QUERIES = 500


def connect() -> QdrantClient:
    """Connect over gRPC: it spends less time on serializing vectors than REST."""
    return QdrantClient(host=os.getenv("QDRANT_HOST", "localhost"), prefer_grpc=True, timeout=600)


def recreate_collection(client: QdrantClient, name: str, **config: Any) -> None:  # noqa: ANN401
    client.delete_collection(name)
    client.create_collection(name, **config)


def wait_until_green(
    client: QdrantClient, name: str, *, quiet_period: float = 3.0, timeout: float = 3600.0
) -> float:
    """Wait for the optimizers to finish and return how long it took, in seconds.

    Right after an upload the status may be green for a moment, before the optimizers notice
    the new points, so it has to stay green for ``quiet_period`` seconds.
    """
    start = time.perf_counter()
    green_since: float | None = None
    while (now := time.perf_counter()) - start < timeout:
        info = client.get_collection(name)
        if info.status == models.CollectionStatus.RED:
            raise RuntimeError(f"{name} is red: {info.optimizer_status}")
        if info.status == models.CollectionStatus.GREY:
            # Optimizations are pending, e.g. after a restart; any config update resumes them.
            client.update_collection(name, optimizers_config=models.OptimizersConfigDiff())
        if info.status != models.CollectionStatus.GREEN:
            green_since = None
        elif green_since is None:
            green_since = now
        elif now - green_since >= quiet_period:
            return green_since - start
        time.sleep(0.25)
    raise TimeoutError(f"{name} is not green after {timeout:.0f} s")


def describe(client: QdrantClient, name: str) -> None:
    info = client.get_collection(name)
    print(
        f"{name}: {info.status.value}, points={info.points_count}, "
        f"indexed vectors={info.indexed_vectors_count}, segments={info.segments_count}",
        flush=True,
    )


def timed_search(
    client: QdrantClient,
    collection: str,
    queries: np.ndarray,
    *,
    limit: int,
    filters: Sequence[models.Filter | None] | None = None,
    using: str | None = None,
    params: models.SearchParams | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Send queries one by one; return ``(n, limit)`` found ids and ``(n,)`` times in seconds.

    The time is measured on the client around ``query_points``, so it includes the network
    and (de)serialization, but not the conversion of the query from NumPy.
    """
    if filters is None:
        filters = [None] * len(queries)

    def search(position: int) -> tuple[list[int], float]:
        query = queries[position].tolist()
        start = time.perf_counter()
        response = client.query_points(
            collection,
            query=query,
            using=using,
            query_filter=filters[position],
            search_params=params,
            limit=limit,
            with_payload=False,
        )
        elapsed = time.perf_counter() - start
        return [int(point.id) for point in response.points], elapsed

    for position in range(min(WARMUP_QUERIES, len(queries))):
        search(position)
    results = [search(position) for position in range(len(queries))]
    return pad_rows((ids for ids, _ in results), limit), np.array([t for _, t in results])


def summarize(found: np.ndarray, truth: np.ndarray, times: np.ndarray) -> dict[str, float]:
    """Precision and speed in the format required by the assignment."""
    total = float(times.sum())
    return {
        **precisions(found[:, :TOP_K], truth),
        "total_search_time": total,
        "QPS": len(times) / total,
    }


def payload_index_sizes(client: QdrantClient, name: str, fields: Iterable[str]) -> dict[str, int]:
    """Check that every payload index covers all points that have the field.

    The expected number comes from an exact count of points where the field is not empty.
    """
    schema = client.get_collection(name).payload_schema
    sizes: dict[str, int] = {}
    for field in fields:
        is_empty = models.IsEmptyCondition(is_empty=models.PayloadField(key=field))
        expected = client.count(
            name, count_filter=models.Filter(must_not=[is_empty]), exact=True
        ).count
        indexed = schema[field].points
        if indexed != expected:
            raise RuntimeError(f"{name}.{field}: {indexed} points indexed, expected {expected}")
        sizes[field] = indexed
    return sizes
