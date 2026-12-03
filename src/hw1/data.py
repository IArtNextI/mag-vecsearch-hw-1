"""Corpus of English questions built from the Quora Question Pairs dataset (SetFit/qqp)."""

from dataclasses import dataclass

import numpy as np
from datasets import load_dataset

DATASET_NAME = "SetFit/qqp"


@dataclass(frozen=True)
class Corpus:
    texts: list[str]
    # Pairs (i, j) of corpus indices that QQP labels as paraphrases ("duplicate").
    duplicate_pairs: list[tuple[int, int]]

    def __len__(self) -> int:
        return len(self.texts)


def _normalize(text: str) -> str:
    return " ".join(text.split()).strip()


def load_corpus(size: int = 25_000, split: str = "validation", seed: int = 42) -> Corpus:
    """Collect ``size`` unique questions from shuffled QQP pairs.

    Both questions of each pair are added, so many paraphrase pairs end up in the corpus
    together. They give an objective sanity check for nearest-neighbour search: the
    paraphrase of a question should be among its nearest neighbours.
    """
    dataset = load_dataset(DATASET_NAME, split=split).shuffle(seed=seed)
    index: dict[str, int] = {}
    texts: list[str] = []
    pairs: list[tuple[int, int]] = []

    def add(text: str) -> int | None:
        key = _normalize(text)
        if not key:
            return None
        if key not in index:
            if len(texts) >= size:
                return None
            index[key] = len(texts)
            texts.append(key)
        return index[key]

    for row in dataset:
        i, j = add(row["text1"]), add(row["text2"])
        if row["label"] == 1 and i is not None and j is not None and i != j:
            pairs.append((i, j))
        if len(texts) >= size:
            break
    if len(texts) < size:
        raise ValueError(f"split {split!r} has only {len(texts)} unique questions")
    return Corpus(texts=texts, duplicate_pairs=pairs)


def sample_indices(n_total: int, size: int, seed: int = 0) -> np.ndarray:
    """Random subset of corpus indices (sorted) for experiments with smaller samples."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_total, size=min(size, n_total), replace=False))
