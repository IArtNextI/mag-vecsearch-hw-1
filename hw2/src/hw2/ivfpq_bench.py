"""IVFPQ benchmark (Faiss). Run with ``uv run python -m hw2.ivfpq_bench``."""

import faiss
import numpy as np

from hw2.benchmark import AnnIndex, Params, run_benchmark
from hw2.faiss_utils import all_cores, faiss_threads

BUILD_GRID = {"nlist": [64, 128, 256, 512, 1024], "m": [16, 32], "nbits": [8]}
# Faiss clips nprobe to nlist, so nlist=64 gives the same results for nprobe=64 and 128.
SEARCH_GRID = {"nprobe": [1, 2, 4, 8, 16, 32, 64, 128]}


class IVFPQ(AnnIndex):
    def __init__(self, nlist: int, m: int, nbits: int) -> None:
        self.nlist = nlist
        self.m = m
        self.nbits = nbits
        self.index: faiss.IndexIVFPQ | None = None

    def build(self, vectors: np.ndarray) -> None:
        dim = vectors.shape[1]
        with faiss_threads(all_cores()):
            # L2 on normalized vectors gives the same ranking as cosine similarity.
            quantizer = faiss.IndexFlatL2(dim)
            self.index = faiss.IndexIVFPQ(quantizer, dim, self.nlist, self.m, self.nbits)
            self.index.train(vectors)
            self.index.add(vectors)

    def search(self, vectors: np.ndarray, k: int, params: Params) -> np.ndarray:
        if self.index is None:
            raise RuntimeError("build the index first")
        self.index.nprobe = params["nprobe"]
        with faiss_threads(1):
            _, found = self.index.search(vectors, k)
        return found


if __name__ == "__main__":
    run_benchmark("ivfpq", IVFPQ, BUILD_GRID, SEARCH_GRID)
