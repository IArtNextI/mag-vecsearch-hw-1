"""Exact nearest neighbours of every vector, found by brute force with NumPy.

Run with ``uv run python -m hw2.ground_truth``.
"""

import argparse
import time
from collections.abc import Iterator

import numpy as np
from tqdm import tqdm

from hw2.data import GROUND_TRUTH_PATH, TOP_K, load_vectors, save_neighbours


def exact_neighbours(
    vectors: np.ndarray, k: int = TOP_K, batch_size: int = 500
) -> Iterator[np.ndarray]:
    """Yield ``(batch, k)`` ids of the most similar vectors, the query itself excluded.

    ``vectors`` must be normalized. Only a ``(batch_size, n)`` block of the similarity matrix
    is kept in memory. The query is excluded by its id rather than by dropping the first
    result: for duplicated vectors the first result may be another copy.
    """
    n = len(vectors)
    if not 0 < k < n:
        raise ValueError(f"k must be in [1, {n - 1}], got {k}")
    for start in range(0, n, batch_size):
        batch = vectors[start : start + batch_size]
        rows = np.arange(len(batch))
        scores = batch @ vectors.T
        scores[rows, start + rows] = -np.inf
        top = np.argpartition(scores, -k, axis=1)[:, -k:]
        top.sort(axis=1)  # equal scores inside the top are then ordered by id
        order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1, kind="stable")
        yield np.take_along_axis(top, order, axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=500)
    args = parser.parse_args()

    vectors = load_vectors()
    start = time.perf_counter()
    n_batches = -(-len(vectors) // args.batch_size)
    batches = exact_neighbours(vectors, batch_size=args.batch_size)
    save_neighbours(GROUND_TRUTH_PATH, tqdm(batches, total=n_batches, desc="brute force"))
    print(f"Saved {GROUND_TRUTH_PATH} in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
