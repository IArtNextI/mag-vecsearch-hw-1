"""Tests that need neither the dataset nor a running Qdrant."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from hw3.conditions import build_filter
from hw3.data import NO_ID, batched, load_neighbours, pad_rows, write_jsonl
from hw3.filter_cases import FilterCase, filter_cases
from hw3.ground_truth import exact_neighbours
from hw3.metrics import drop_self, precision_at_k
from hw3.qdrant import timed_search
from hw3.random_filters import iter_payloads

N_POINTS = 3_000
PAYLOADS = list(iter_payloads(N_POINTS))
CASES = filter_cases(PAYLOADS[123]["text_data"])


def test_batched_is_lazy() -> None:
    def numbers() -> Iterator[int]:
        yield from range(3)
        raise AssertionError("read too far")

    batches = batched(numbers(), 2)
    assert next(batches) == [0, 1]
    assert list(batched(range(5), 2)) == [[0, 1], [2, 3], [4]]
    with pytest.raises(ValueError, match="positive"):
        next(batched([1], 0))


def test_neighbours_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "truth.jsonl"
    rows = np.random.default_rng(0).integers(0, 100, size=(20, 10))
    write_jsonl(path, ({str(i): row} for i, row in enumerate(rows.tolist())))
    np.testing.assert_array_equal(load_neighbours(path), rows)


def test_drop_self() -> None:
    found = np.array([[0, 5, 6], [7, 1, 8], [3, 4, 9]])
    np.testing.assert_array_equal(drop_self(found, 2), [[5, 6], [7, 8], [3, 4]])


def test_precision_at_k() -> None:
    truth = np.array([[1, 2, 3], [4, 5, 6]])
    found = np.array([[2, 1, 9], [4, NO_ID, NO_ID]])
    assert precision_at_k(found, truth, 1) == pytest.approx(0.5)
    assert precision_at_k(found, truth, 3) == pytest.approx(0.5)


def test_precision_when_fewer_points_exist() -> None:
    truth = pad_rows([[1, 2], []], 3)
    assert precision_at_k(pad_rows([[2, 1], []], 3), truth, 3) == pytest.approx(1)
    # The padding itself must not count as a hit.
    assert precision_at_k(pad_rows([[7], []], 3), truth, 3) == pytest.approx(0.5)


def test_build_filter() -> None:
    condition = models.FieldCondition(key="a", range=models.Range(gt=0.5))
    item = {"a": {"range": {"gt": 0.5}}}
    assert build_filter({}) is None
    assert build_filter({"and": [item]}) == models.Filter(must=[condition])
    assert build_filter({"or": [item]}) == models.Filter(should=[condition])
    assert build_filter({"and": [{"or": [item]}, {"b": {"match": {"value": "x"}}}]}) == (
        models.Filter(
            must=[
                models.Filter(should=[condition]),
                models.FieldCondition(key="b", match=models.MatchValue(value="x")),
            ]
        )
    )
    with pytest.raises(ValueError, match="unknown"):
        build_filter({"xor": [item]})


@pytest.fixture(scope="module")
def vectors() -> np.ndarray:
    return np.random.default_rng(0).normal(size=(N_POINTS, 16)).astype(np.float32)


@pytest.fixture(scope="module")
def client(vectors: np.ndarray) -> QdrantClient:
    """Qdrant emulated by the client library."""
    client = QdrantClient(":memory:")
    client.create_collection(
        "test", vectors_config=models.VectorParams(size=16, distance=models.Distance.COSINE)
    )
    client.upload_collection("test", vectors=vectors, payload=PAYLOADS, ids=range(N_POINTS))
    return client


def test_exact_neighbours(client: QdrantClient, vectors: np.ndarray) -> None:
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    scores = unit[:150] @ unit.T
    np.fill_diagonal(scores, -np.inf)
    found = list(exact_neighbours(client, "test", vectors[:150]))
    np.testing.assert_array_equal(found, np.argsort(-scores, axis=1)[:, :10])


def test_timed_search_pads_missing_results(client: QdrantClient, vectors: np.ndarray) -> None:
    only_two = models.Filter(must=[models.HasIdCondition(has_id=[5, 6])])
    found, times = timed_search(client, "test", vectors[:2], limit=3, filters=[only_two, None])
    assert set(found[0].tolist()) == {5, 6, NO_ID}
    assert found[1, 0] == 1
    assert (times > 0).all()


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_filter_cases(client: QdrantClient, case: FilterCase) -> None:
    expected = {i for i, payload in enumerate(PAYLOADS) if case.matches(i, payload)}
    found, _ = client.scroll("test", scroll_filter=case.query_filter, limit=N_POINTS)
    assert {point.id for point in found} == expected
    if case.name not in {"text_all_words", "text_phrase"}:  # too rare for a small sample
        assert expected
