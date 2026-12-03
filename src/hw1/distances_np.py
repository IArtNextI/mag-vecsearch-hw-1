"""Vector comparison functions implemented with NumPy.

Every function accepts either a single query vector of shape ``(d,)`` or a batch of
queries of shape ``(q, d)``, plus a matrix of shape ``(n, d)``. The result has shape
``(n,)`` for a single query and ``(q, n)`` for a batch. Inputs are never modified.
"""

import numpy as np

# Upper bound on the number of elements of the temporary (q, n, d) block used by the
# Manhattan distance, so that memory stays around 128 MiB for float64.
_MANHATTAN_BLOCK_ELEMENTS = 1 << 24


def _prepare(queries: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Validate shapes, promote a single query to 2-D and pick a floating dtype."""
    queries = np.asarray(queries)
    matrix = np.asarray(matrix)
    if queries.ndim not in (1, 2):
        raise ValueError(f"queries must be 1-D or 2-D, got shape {queries.shape}")
    if matrix.ndim != 2:
        raise ValueError(f"matrix must be 2-D, got shape {matrix.shape}")
    if queries.shape[-1] != matrix.shape[-1]:
        raise ValueError(
            f"dimension mismatch: queries have {queries.shape[-1]}, matrix has {matrix.shape[-1]}"
        )
    dtype = np.result_type(queries.dtype, matrix.dtype, np.float32)
    single = queries.ndim == 1
    # astype(copy=False) is a no-op for float inputs, so nothing is copied or mutated.
    queries_2d = np.atleast_2d(queries).astype(dtype, copy=False)
    return queries_2d, matrix.astype(dtype, copy=False), single


def _finalize(result: np.ndarray, single: bool) -> np.ndarray:
    return result[0] if single else result


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    """Return a normalized copy; zero rows stay zero (same convention as scikit-learn)."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return x / norms


def dot_product(queries: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Dot product between each query and each row of ``matrix``."""
    q, m, single = _prepare(queries, matrix)
    return _finalize(q @ m.T, single)


def cosine_similarity(queries: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity; zero vectors have similarity 0 with everything."""
    q, m, single = _prepare(queries, matrix)
    return _finalize(_l2_normalize(q) @ _l2_normalize(m).T, single)


def euclidean_distance(queries: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Euclidean (L2) distance via ``||q||^2 + ||m||^2 - 2 q.m``.

    The expansion avoids materialising a ``(q, n, d)`` difference tensor. It subtracts
    large, nearly equal numbers, so float32 input is computed in float64 (as scikit-learn
    does) to avoid catastrophic cancellation; the result is cast back to the input dtype.
    Rounding can still make the squared distance slightly negative: it is clipped at zero.
    """
    q, m, single = _prepare(queries, matrix)
    out_dtype = q.dtype
    q, m = q.astype(np.float64, copy=False), m.astype(np.float64, copy=False)
    q_sq = np.einsum("ij,ij->i", q, q)[:, None]
    m_sq = np.einsum("ij,ij->i", m, m)[None, :]
    sq = q_sq + m_sq - 2 * (q @ m.T)
    np.maximum(sq, 0, out=sq)
    return _finalize(np.sqrt(sq).astype(out_dtype, copy=False), single)


def manhattan_distance(queries: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Manhattan (L1) distance.

    L1 has no matrix-product form, so we broadcast ``|q - m|`` in blocks of queries to
    keep the temporary ``(block, n, d)`` tensor bounded in memory.
    """
    q, m, single = _prepare(queries, matrix)
    n, d = m.shape
    result = np.empty((q.shape[0], n), dtype=q.dtype)
    block = max(1, _MANHATTAN_BLOCK_ELEMENTS // max(1, n * d))
    for start in range(0, q.shape[0], block):
        chunk = q[start : start + block]
        result[start : start + block] = np.abs(chunk[:, None, :] - m[None, :, :]).sum(axis=2)
    return _finalize(result, single)


DISTANCES = {
    "dot": dot_product,
    "cosine": cosine_similarity,
    "euclidean": euclidean_distance,
    "manhattan": manhattan_distance,
}

# Whether a larger value means "closer" for each function.
HIGHER_IS_CLOSER = {"dot": True, "cosine": True, "euclidean": False, "manhattan": False}
