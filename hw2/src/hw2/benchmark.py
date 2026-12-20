"""Grid search over build and search parameters, common for all algorithms."""

import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

from hw2.data import RESULTS_DIR, TOP_K, append_jsonl, load_neighbours, load_vectors, read_jsonl
from hw2.metrics import PRECISION_KS, drop_self, precision_at_k

WARMUP_QUERIES = 1_000

type Params = dict[str, int]
type Grid = Mapping[str, Sequence[int]]


class AnnIndex(ABC):
    """An ANN index that is built once and then queried with different search parameters."""

    @abstractmethod
    def build(self, vectors: np.ndarray) -> None:
        """Build the index using all CPU cores."""

    @abstractmethod
    def search(self, vectors: np.ndarray, k: int, params: Params) -> np.ndarray:
        """Return ``(len(vectors), k)`` ids found in a single thread, padded with -1.

        ``vectors`` are always the first rows of the matrix passed to :meth:`build`.
        """


def expand(grid: Grid) -> list[Params]:
    """All combinations of the grid values."""
    return [dict(zip(grid, values, strict=True)) for values in product(*grid.values())]


def evaluate(
    index: AnnIndex, vectors: np.ndarray, truth: np.ndarray, params: Params
) -> dict[str, float]:
    """Search neighbours of every vector and measure speed and precision."""
    index.search(vectors[:WARMUP_QUERIES], TOP_K + 1, params)
    start = time.perf_counter()
    # The query itself is normally found as well, hence one extra result.
    found = index.search(vectors, TOP_K + 1, params)
    elapsed = time.perf_counter() - start

    found = drop_self(found, TOP_K)
    precision = {f"Precision@{k}": precision_at_k(found, truth, k) for k in PRECISION_KS}
    return {**precision, "total_search_time": elapsed, "QPS": len(vectors) / elapsed}


def run_grid(
    index_type: type[AnnIndex],
    build_grid: Grid,
    search_grid: Grid,
    vectors: np.ndarray,
    truth: np.ndarray,
    output: Path,
) -> None:
    """Evaluate all parameter combinations, appending each result to ``output``.

    Combinations that are already in ``output`` are skipped, so an interrupted run can be
    continued by starting it again.
    """
    names = [*build_grid, *search_grid]
    done: set[tuple[Any, ...]] = set()
    if output.exists():
        done = {tuple(record[name] for name in names) for record in read_jsonl(output)}

    for build_params in expand(build_grid):
        pending = [
            params
            for params in expand(search_grid)
            if (*build_params.values(), *params.values()) not in done
        ]
        if not pending:
            continue

        index = index_type(**build_params)
        start = time.perf_counter()
        index.build(vectors)
        indexing_time = time.perf_counter() - start
        print(f"{build_params}: built in {indexing_time:.1f} s", flush=True)

        for params in pending:
            metrics = evaluate(index, vectors, truth, params)
            append_jsonl(
                output, {**build_params, **params, **metrics, "indexing_time": indexing_time}
            )
            print(
                f"  {params}: P@10={metrics['Precision@10']:.4f} QPS={metrics['QPS']:.0f}",
                flush=True,
            )


def run_benchmark(
    name: str, index_type: type[AnnIndex], build_grid: Grid, search_grid: Grid
) -> None:
    """Run the full grid on the dataset and write ``results/{name}_results.jsonl``."""
    output = RESULTS_DIR / f"{name}_results.jsonl"
    run_grid(index_type, build_grid, search_grid, load_vectors(), load_neighbours(), output)
    print(f"Results are in {output}")
