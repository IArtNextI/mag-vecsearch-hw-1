"""Helpers for Faiss."""

import os
from collections.abc import Iterator
from contextlib import contextmanager

import faiss


@contextmanager
def faiss_threads(n_threads: int) -> Iterator[None]:
    """Temporarily change the number of OpenMP threads used by Faiss."""
    previous = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(n_threads)
    try:
        yield
    finally:
        faiss.omp_set_num_threads(previous)


def all_cores() -> int:
    return os.process_cpu_count() or 1
