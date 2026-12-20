"""HNSW benchmark (Faiss). Run with ``uv run python -m hw2.hnsw_bench``."""

import faiss
import numpy as np

from hw2.benchmark import AnnIndex, Params, run_benchmark
from hw2.faiss_utils import all_cores, faiss_threads

BUILD_GRID = {"M": [8, 16, 32, 64], "efConstruction": [32, 64, 100, 128, 256]}
SEARCH_GRID = {"efSearch": [32, 64, 100, 128, 256]}


class HNSW(AnnIndex):
    # The parameter names follow the record example from the assignment.
    def __init__(self, M: int, efConstruction: int) -> None:  # noqa: N803
        self.m = M
        self.ef_construction = efConstruction
        self.index: faiss.IndexHNSWFlat | None = None

    def build(self, vectors: np.ndarray) -> None:
        with faiss_threads(all_cores()):
            # L2 on normalized vectors gives the same ranking as cosine similarity.
            self.index = faiss.IndexHNSWFlat(vectors.shape[1], self.m)
            self.index.hnsw.efConstruction = self.ef_construction
            self.index.add(vectors)

    def search(self, vectors: np.ndarray, k: int, params: Params) -> np.ndarray:
        if self.index is None:
            raise RuntimeError("build the index first")
        self.index.hnsw.efSearch = params["efSearch"]
        with faiss_threads(1):
            _, found = self.index.search(vectors, k)
        return found


if __name__ == "__main__":
    run_benchmark("hnsw", HNSW, BUILD_GRID, SEARCH_GRID)
