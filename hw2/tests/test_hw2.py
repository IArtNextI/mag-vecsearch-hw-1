from pathlib import Path

import numpy as np
import pytest

from hw2.annoy_bench import Annoy
from hw2.benchmark import AnnIndex, expand, run_grid
from hw2.data import load_neighbours, normalize, read_jsonl, save_neighbours
from hw2.ground_truth import exact_neighbours
from hw2.hnsw_bench import HNSW
from hw2.ivfpq_bench import IVFPQ
from hw2.metrics import drop_self, precision_at_k


@pytest.fixture(scope="module")
def vectors() -> np.ndarray:
    return normalize(np.random.default_rng(0).normal(size=(2_000, 32)))


@pytest.fixture(scope="module")
def truth(vectors: np.ndarray) -> np.ndarray:
    return np.vstack(list(exact_neighbours(vectors, batch_size=300)))


def test_exact_neighbours_match_full_sort(vectors: np.ndarray, truth: np.ndarray) -> None:
    scores = vectors @ vectors.T
    np.fill_diagonal(scores, -np.inf)
    np.testing.assert_array_equal(truth, np.argsort(-scores, axis=1)[:, :10])


def test_exact_neighbours_keep_duplicates_but_not_the_query() -> None:
    vectors = normalize(np.array([[1, 0], [1, 0], [0, 1], [1, 2]]))
    (found,) = exact_neighbours(vectors, k=1)
    np.testing.assert_array_equal(found, [[1], [0], [3], [2]])


def test_neighbours_round_trip(tmp_path: Path, truth: np.ndarray) -> None:
    path = tmp_path / "truth.jsonl"
    save_neighbours(path, [truth[:700], truth[700:]])
    np.testing.assert_array_equal(load_neighbours(path), truth)


def test_drop_self() -> None:
    found = np.array([[0, 5, 6], [7, 1, 8], [3, 4, 9]])
    np.testing.assert_array_equal(drop_self(found, 2), [[5, 6], [7, 8], [3, 4]])


def test_precision_at_k() -> None:
    truth = np.array([[1, 2, 3], [4, 5, 6]])
    found = np.array([[2, 1, 9], [4, -1, -1]])
    assert precision_at_k(found, truth, 1) == pytest.approx(0.5)
    assert precision_at_k(found, truth, 3) == pytest.approx(0.5)


def test_expand() -> None:
    assert expand({"a": [1, 2], "b": [3]}) == [{"a": 1, "b": 3}, {"a": 2, "b": 3}]


@pytest.mark.parametrize(
    ("index_type", "build_grid", "search_grid", "min_precision"),
    [
        (Annoy, {"n_trees": [20]}, {"search_k": [10, 50_000]}, 0.99),
        (HNSW, {"M": [16], "efConstruction": [100]}, {"efSearch": [16, 512]}, 0.99),
        (IVFPQ, {"nlist": [8], "m": [16], "nbits": [8]}, {"nprobe": [1, 8]}, 0.6),
    ],
)
def test_run_grid(
    tmp_path: Path,
    vectors: np.ndarray,
    truth: np.ndarray,
    index_type: type[AnnIndex],
    build_grid: dict[str, list[int]],
    search_grid: dict[str, list[int]],
    min_precision: float,
) -> None:
    output = tmp_path / "results.jsonl"
    run_grid(index_type, build_grid, search_grid, vectors, truth, output)
    weak, strong = read_jsonl(output)
    assert weak["Precision@10"] < strong["Precision@10"]
    assert strong["Precision@10"] >= min_precision

    # The second run finds everything in the file and adds nothing.
    run_grid(index_type, build_grid, search_grid, vectors, truth, output)
    assert len(list(read_jsonl(output))) == 2
