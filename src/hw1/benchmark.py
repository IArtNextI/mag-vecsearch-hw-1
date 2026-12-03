"""Benchmark pure Python implementations against NumPy ones.

Run with ``uv run python -m hw1.benchmark`` (``--quick`` for a smaller grid).
"""

import argparse
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from itertools import product

import numpy as np
import pandas as pd

from hw1 import distances_np, distances_py

N_QUERIES = 10
DEFAULT_SIZES = (100, 1_000, 10_000)
DEFAULT_DIMS = (3, 50, 300)


@dataclass(frozen=True)
class BenchResult:
    metric: str
    n_vectors: int
    dim: int
    python_s: float
    numpy_s: float

    @property
    def speedup(self) -> float:
        return self.python_s / self.numpy_s


def _best_time(fn: Callable[[], object], min_total_s: float = 0.2, max_repeats: int = 50) -> float:
    """Best-of-N wall time; repeats until ``min_total_s`` is spent (at least 1 run)."""
    best = float("inf")
    total = 0.0
    for _ in range(max_repeats):
        start = time.perf_counter()
        fn()
        elapsed = time.perf_counter() - start
        best = min(best, elapsed)
        total += elapsed
        if total >= min_total_s:
            break
    return best


def run_benchmark(
    sizes: tuple[int, ...] = DEFAULT_SIZES,
    dims: tuple[int, ...] = DEFAULT_DIMS,
    n_queries: int = N_QUERIES,
    seed: int = 0,
) -> pd.DataFrame:
    """Time every metric for every (n_vectors, dim) pair with a batch of queries."""
    rng = np.random.default_rng(seed)
    rows: list[BenchResult] = []
    for n_vectors, dim in product(sizes, dims):
        queries = rng.random((n_queries, dim))
        matrix = rng.random((n_vectors, dim))
        # Conversion to lists is done once, outside of the timed region.
        queries_list, matrix_list = queries.tolist(), matrix.tolist()
        for name in distances_np.DISTANCES:
            np_call = partial(distances_np.DISTANCES[name], queries, matrix)
            py_call = partial(distances_py.DISTANCES[name], queries_list, matrix_list)
            numpy_s = _best_time(np_call)
            python_s = _best_time(py_call, max_repeats=3)
            rows.append(BenchResult(name, n_vectors, dim, python_s, numpy_s))
    frame = pd.DataFrame([r.__dict__ | {"speedup": r.speedup} for r in rows])
    return frame.sort_values(["metric", "n_vectors", "dim"], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="smaller grid for a smoke run")
    args = parser.parse_args()
    frame = run_benchmark(sizes=(100, 1_000), dims=(3, 50)) if args.quick else run_benchmark()
    pd.set_option("display.width", 120)
    print(f"{N_QUERIES} queries per run, best wall time in seconds")
    print(frame.to_string(index=False, float_format=lambda x: f"{x:.3g}"))


if __name__ == "__main__":
    main()
