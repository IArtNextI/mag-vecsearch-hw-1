"""Search quality metrics."""

import numpy as np

PRECISION_KS = (1, 3, 5, 10)


def drop_self(found: np.ndarray, k: int) -> np.ndarray:
    """Remove the query's own id from each row and keep the first ``k`` results.

    Row ``i`` must hold the results for query ``i``; ``found`` has at least ``k + 1`` columns.
    If the query is not among its own results, the extra last result is dropped instead.
    """
    if found.shape[1] <= k:
        raise ValueError(f"need at least {k + 1} results per query, got {found.shape[1]}")
    is_self = found == np.arange(len(found))[:, None]
    # A stable sort moves the query's own id to the end and keeps the order of the others.
    order = np.argsort(is_self, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(found, order, axis=1)


def precision_at_k(found: np.ndarray, truth: np.ndarray, k: int) -> float:
    """Mean share of the first ``k`` found ids that belong to the true top ``k``."""
    hits = (found[:, :k, None] == truth[:, None, :k]).any(axis=2)
    return float(hits.mean())
