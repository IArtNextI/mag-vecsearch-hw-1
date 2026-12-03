"""Vector comparison functions in pure Python (no NumPy, only loops).

Same contract as :mod:`hw1.distances_np`: a single query (list of floats) gives a list
of ``n`` values, a batch of queries (list of lists) gives a ``q x n`` list of lists.
"""

import math
from collections.abc import Callable, Sequence
from numbers import Real

type Vector = Sequence[float]
type Matrix = Sequence[Sequence[float]]
type Result = list[float] | list[list[float]]


def _is_single(queries: Vector | Matrix) -> bool:
    if len(queries) == 0:
        raise ValueError("queries must not be empty")
    # numbers.Real also covers NumPy scalars (e.g. elements of a float32 array).
    return isinstance(queries[0], Real)


def _check_dims(queries: Matrix, matrix: Matrix) -> None:
    if not matrix:
        return
    dim = len(matrix[0])
    for row in matrix:
        if len(row) != dim:
            raise ValueError("matrix rows must all have the same length")
    for query in queries:
        if len(query) != dim:
            raise ValueError(f"dimension mismatch: query has {len(query)}, matrix has {dim}")


def _apply(
    pair_fn: Callable[[Vector, Vector], float],
    queries: Vector | Matrix,
    matrix: Matrix,
) -> Result:
    if _is_single(queries):
        query: Vector = queries  # type: ignore[assignment]
        _check_dims([query], matrix)
        return [pair_fn(query, row) for row in matrix]
    batch: Matrix = queries  # type: ignore[assignment]
    _check_dims(batch, matrix)
    return [[pair_fn(query, row) for row in matrix] for query in batch]


def _dot(a: Vector, b: Vector) -> float:
    total = 0.0
    for x, y in zip(a, b, strict=True):
        total += x * y
    return total


def _norm(a: Vector) -> float:
    total = 0.0
    for x in a:
        total += x * x
    return math.sqrt(total)


def _cosine(a: Vector, b: Vector) -> float:
    norm_a, norm_b = _norm(a), _norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return _dot(a, b) / (norm_a * norm_b)


def _euclidean(a: Vector, b: Vector) -> float:
    total = 0.0
    for x, y in zip(a, b, strict=True):
        diff = x - y
        total += diff * diff
    return math.sqrt(total)


def _manhattan(a: Vector, b: Vector) -> float:
    total = 0.0
    for x, y in zip(a, b, strict=True):
        total += abs(x - y)
    return total


def dot_product(queries: Vector | Matrix, matrix: Matrix) -> Result:
    """Dot product between each query and each row of ``matrix``."""
    return _apply(_dot, queries, matrix)


def cosine_similarity(queries: Vector | Matrix, matrix: Matrix) -> Result:
    """Cosine similarity; zero vectors have similarity 0 with everything."""
    return _apply(_cosine, queries, matrix)


def euclidean_distance(queries: Vector | Matrix, matrix: Matrix) -> Result:
    """Euclidean (L2) distance."""
    return _apply(_euclidean, queries, matrix)


def manhattan_distance(queries: Vector | Matrix, matrix: Matrix) -> Result:
    """Manhattan (L1) distance."""
    return _apply(_manhattan, queries, matrix)


DISTANCES = {
    "dot": dot_product,
    "cosine": cosine_similarity,
    "euclidean": euclidean_distance,
    "manhattan": manhattan_distance,
}
