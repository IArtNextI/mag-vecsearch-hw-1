"""Helpers around the Qdrant client."""

import os
import time
from collections.abc import Callable, Iterable, Mapping
from itertools import islice
from typing import Any

from qdrant_client import QdrantClient, models
from tqdm import tqdm

from hw4.data import batched

HYBRID = "hw4"
TEXT = "text"
WARMUP_QUERIES = 50


def connect() -> QdrantClient:
    """Connect over gRPC: it spends less time on serializing vectors than REST."""
    return QdrantClient(host=os.getenv("QDRANT_HOST", "localhost"), prefer_grpc=True, timeout=600)


def recreate_collection(client: QdrantClient, name: str, **config: Any) -> None:  # noqa: ANN401
    client.delete_collection(name)
    client.create_collection(name, **config)


def create_bm25_index(client: QdrantClient, name: str) -> None:
    """Build a full-text index that ranks by BM25, with the same text processing as FastEmbed."""
    client.create_payload_index(
        name,
        field_name=TEXT,
        field_schema=models.TextIndexParams(
            type=models.TextIndexType.TEXT,
            tokenizer=models.TokenizerType.WORD,
            lowercase=True,
            stemmer=models.SnowballParams(
                type=models.Snowball.SNOWBALL, language=models.SnowballLanguage.ENGLISH
            ),
            stopwords=models.Language.ENGLISH,
            scoring=models.TextScoringParams(type=models.TextScoringType.BM25),
        ),
        wait=True,
    )


def add_vectors(
    client: QdrantClient,
    name: str,
    field: str,
    vectors: Iterable[tuple[int, Any]],
    batch_size: int = 128,
) -> None:
    """Fill one named vector of existing points, keeping their payload and other vectors."""
    for batch in batched(vectors, batch_size):
        points = [models.PointVectors(id=i, vector={field: vector}) for i, vector in batch]
        client.update_vectors(name, points=points, wait=True)


def wait_until_green(
    client: QdrantClient, name: str, *, quiet_period: float = 2.0, timeout: float = 600.0
) -> None:
    """Wait for the optimizers to finish.

    Right after an upload the status may be green for a moment, before the optimizers notice
    the new points, so it has to stay green for ``quiet_period`` seconds.
    """
    deadline = time.perf_counter() + timeout
    green_since: float | None = None
    while (now := time.perf_counter()) < deadline:
        status = client.get_collection(name).status
        if status == models.CollectionStatus.RED:
            raise RuntimeError(f"{name} is red")
        if status != models.CollectionStatus.GREEN:
            green_since = None
        elif green_since is None:
            green_since = now
        elif now - green_since >= quiet_period:
            return
        time.sleep(0.2)
    raise TimeoutError(f"{name} is not green after {timeout:.0f} s")


def check_vectors(client: QdrantClient, name: str, field: str, expected: int) -> None:
    has_vector = models.Filter(must=[models.HasVectorCondition(has_vector=field)])
    count = client.count(name, count_filter=has_vector, exact=True).count
    if count != expected:
        raise RuntimeError(f"{name}.{field}: {count} vectors, expected {expected}")


def timed_search(
    queries: Mapping[int, str], search: Callable[[str], list[int]], description: str
) -> tuple[dict[int, list[int]], list[float]]:
    """Search queries one by one; return the found ids and the times in seconds.

    The times cover everything ``search`` does: encoding of the query, if there is any, the
    request to Qdrant and reranking. Warm-up queries are not measured.
    """
    for text in islice(queries.values(), WARMUP_QUERIES):
        search(text)
    found: dict[int, list[int]] = {}
    times: list[float] = []
    for query_id, text in tqdm(queries.items(), desc=description, mininterval=5):
        start = time.perf_counter()
        ids = search(text)
        times.append(time.perf_counter() - start)
        found[query_id] = ids
    return found, times


def point_ids(response: models.QueryResponse) -> list[int]:
    return [int(point.id) for point in response.points]
