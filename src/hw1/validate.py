"""Check the NumPy implementations against scikit-learn and against the pure Python ones.

Run with ``uv run python -m hw1.validate``.
"""

from collections.abc import Callable

import numpy as np
from sklearn.metrics.pairwise import (
    cosine_similarity as sk_cosine,
)
from sklearn.metrics.pairwise import (
    euclidean_distances as sk_euclidean,
)
from sklearn.metrics.pairwise import (
    linear_kernel as sk_dot,
)
from sklearn.metrics.pairwise import (
    manhattan_distances as sk_manhattan,
)

from hw1 import distances_np, distances_py

REFERENCES: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "dot": sk_dot,
    "cosine": sk_cosine,
    "euclidean": sk_euclidean,
    "manhattan": sk_manhattan,
}

# (number of queries, number of vectors, dimension)
SHAPES = [(1, 1, 1), (3, 7, 2), (10, 100, 3), (5, 200, 64), (4, 50, 300)]


def _check_case(name: str, queries: np.ndarray, matrix: np.ndarray) -> None:
    np_fn = distances_np.DISTANCES[name]
    py_fn = distances_py.DISTANCES[name]
    reference = REFERENCES[name]

    queries_before, matrix_before = queries.copy(), matrix.copy()

    # Batch of queries.
    got = np_fn(queries, matrix)
    expected = reference(queries, matrix)
    assert got.shape == (len(queries), len(matrix)), (name, got.shape)
    assert np.allclose(got, expected), f"{name}: numpy != sklearn"
    assert np.allclose(got, py_fn(queries.tolist(), matrix.tolist())), f"{name}: numpy != python"

    # Single query.
    got_single = np_fn(queries[0], matrix)
    assert got_single.shape == (len(matrix),), (name, got_single.shape)
    assert np.allclose(got_single, expected[0]), f"{name}: single query numpy != sklearn"
    assert np.allclose(got_single, py_fn(queries[0].tolist(), matrix.tolist())), (
        f"{name}: single query numpy != python"
    )

    # Inputs must not be modified (e.g. by in-place normalisation).
    assert np.array_equal(queries, queries_before), f"{name}: queries were modified"
    assert np.array_equal(matrix, matrix_before), f"{name}: matrix was modified"


def validate(seed: int = 0) -> int:
    """Run all checks, return the number of checked cases."""
    rng = np.random.default_rng(seed)
    cases = 0
    for name in distances_np.DISTANCES:
        for n_queries, n_vectors, dim in SHAPES:
            # Uniform [0, 1) like in the task example, plus centred data with negatives.
            for low in (0.0, -1.0):
                queries = rng.uniform(low, 1.0, size=(n_queries, dim))
                matrix = rng.uniform(low, 1.0, size=(n_vectors, dim))
                _check_case(name, queries, matrix)
                cases += 1

        # Zero vectors: cosine must return 0 instead of NaN, like scikit-learn.
        matrix = rng.uniform(-1, 1, size=(20, 8))
        matrix[3] = 0
        queries = np.vstack([np.zeros(8), rng.uniform(-1, 1, size=8)])
        _check_case(name, queries, matrix)
        cases += 1

        # float32 input stays float32 and still matches.
        queries32 = rng.uniform(-1, 1, size=(4, 16)).astype(np.float32)
        matrix32 = rng.uniform(-1, 1, size=(30, 16)).astype(np.float32)
        result32 = distances_np.DISTANCES[name](queries32, matrix32)
        assert result32.dtype == np.float32, (name, result32.dtype)
        assert np.allclose(result32, REFERENCES[name](queries32, matrix32), atol=1e-5)
        cases += 1

    # Euclidean self-distance must be ~0 even for float32 vectors with large norms, where
    # the ||q||^2 + ||m||^2 - 2 q.m expansion suffers from catastrophic cancellation.
    big = (rng.uniform(-1, 1, size=(5, 300)) * 100).astype(np.float32)
    assert np.allclose(np.diag(distances_np.euclidean_distance(big, big)), 0, atol=1e-2)
    # A single NumPy float32 vector is accepted by the pure Python version as well.
    assert np.allclose(
        distances_py.euclidean_distance(big[0], big.tolist()),
        sk_euclidean(big[:1], big)[0],
        atol=1e-3,
    )
    return cases + 2


def main() -> None:
    cases = validate()
    print(f"All checks passed: {cases} cases.")


if __name__ == "__main__":
    main()
