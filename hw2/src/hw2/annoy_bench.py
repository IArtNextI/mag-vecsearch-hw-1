"""Annoy benchmark. Run with ``uv run python -m hw2.annoy_bench``."""

import numpy as np
from annoy import AnnoyIndex

from hw2.benchmark import AnnIndex, Params, run_benchmark

BUILD_GRID = {"n_trees": [10, 25, 50, 100, 200]}
SEARCH_GRID = {"search_k": [100, 500, 1000, 5000]}
SEED = 42


class Annoy(AnnIndex):
    def __init__(self, n_trees: int) -> None:
        self.n_trees = n_trees
        self.index: AnnoyIndex | None = None

    def build(self, vectors: np.ndarray) -> None:
        self.index = AnnoyIndex(vectors.shape[1], "angular")
        self.index.set_seed(SEED)
        for i, vector in enumerate(vectors):
            self.index.add_item(i, vector.tolist())
        self.index.build(self.n_trees, n_jobs=-1)

    def search(self, vectors: np.ndarray, k: int, params: Params) -> np.ndarray:
        if self.index is None:
            raise RuntimeError("build the index first")
        found = np.full((len(vectors), k), -1, dtype=np.int64)
        # Annoy has no batch search. Searching by item id runs the same algorithm as searching
        # by vector, but does not spend time on converting the query from Python to C++.
        for i in range(len(vectors)):
            ids = self.index.get_nns_by_item(i, k, search_k=params["search_k"])
            found[i, : len(ids)] = ids
        return found


if __name__ == "__main__":
    run_benchmark("annoy", Annoy, BUILD_GRID, SEARCH_GRID)
