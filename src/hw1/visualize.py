"""2-D projections of embeddings with PCA, t-SNE and UMAP."""

import time
from typing import Literal

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

type Method = Literal["pca", "tsne", "umap"]

QUESTION_GROUPS = ("what", "how", "why", "which", "who", "where/when", "yes/no", "other")
_YES_NO = {"is", "are", "can", "do", "does", "should", "will", "would", "could", "did", "was"}


def question_group(text: str) -> str:
    """Label a question by its first word, used only to colour the scatter plots."""
    first = text.split(maxsplit=1)[0].lower().strip("\"'(") if text.strip() else ""
    if first in {"what", "how", "why", "which", "who"}:
        return first
    if first in {"where", "when"}:
        return "where/when"
    if first in _YES_NO:
        return "yes/no"
    return "other"


def reduce_2d(x: np.ndarray, method: Method, seed: int = 42) -> tuple[np.ndarray, float]:
    """Project ``x`` to 2-D, return the projection and the wall time in seconds."""
    start = time.perf_counter()
    if method == "pca":
        projection = PCA(n_components=2, random_state=seed).fit_transform(x)
    elif method == "tsne":
        projection = TSNE(
            n_components=2, init="pca", perplexity=30, random_state=seed, n_jobs=-1
        ).fit_transform(x)
    elif method == "umap":
        import umap  # noqa: PLC0415 -- heavy import (numba), only needed here

        # No random_state: fixing it forces UMAP to run single-threaded, which would make
        # the timing comparison with (multi-threaded) t-SNE unfair.
        reducer = umap.UMAP(
            n_components=2, n_neighbors=15, min_dist=0.1, n_jobs=-1, compatibility_layout=True
        )
        projection = reducer.fit_transform(x)
    else:
        raise ValueError(f"unknown method {method!r}")
    return np.asarray(projection), time.perf_counter() - start


def warm_up_umap(x: np.ndarray, seed: int = 0) -> float:
    """Trigger numba JIT compilation of UMAP before timing it; returns the time spent.

    UMAP uses exact nearest neighbours for small inputs (< 4096 points) and NN-descent for
    larger ones, and each path is compiled on its first call (~30 s each). Without this,
    the first small and the first large run would mostly measure compilation.
    """
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    for size in (500, 5_000):
        reduce_2d(x[rng.choice(len(x), size=min(size, len(x)), replace=False)], "umap")
    return time.perf_counter() - start
