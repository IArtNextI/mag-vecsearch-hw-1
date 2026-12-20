"""Search quality metrics."""

import numpy as np

from hw3.data import NO_ID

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
    """Mean share of the true top ``k`` that is among the first ``k`` found ids.

    A strict filter may leave fewer than ``k`` points. Then the share is taken of the points
    that exist, so a perfect answer still scores 1.
    """
    truth = truth[:, :k]
    exists = truth != NO_ID
    hits = (truth[:, :, None] == found[:, None, :k]).any(axis=2) & exists
    expected = exists.sum(axis=1)
    return float(np.where(expected == 0, 1.0, hits.sum(axis=1) / np.maximum(expected, 1)).mean())


def precisions(found: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    return {f"Precision@{k}": precision_at_k(found, truth, k) for k in PRECISION_KS}
