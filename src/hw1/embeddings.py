"""GloVe word vectors and sentence embeddings built from them."""

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from tqdm import tqdm

from hw1 import distances_np

# Words, numbers and contractions ("don't", "it's"); punctuation is dropped because a
# "?" token is present in almost every question and only shifts all vectors equally.
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")

type Weighting = Literal["mean", "sif"]


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


class WordVectors:
    """A subset of a GloVe vocabulary: ``word -> row`` of ``vectors``."""

    def __init__(self, words: Sequence[str], vectors: np.ndarray) -> None:
        self.index = {word: i for i, word in enumerate(words)}
        self.vectors = vectors

    @property
    def dim(self) -> int:
        return self.vectors.shape[1]

    def lookup(self, token: str) -> int | None:
        """Exact match first (cased models such as 840B), then lowercase (6B is uncased)."""
        row = self.index.get(token)
        return row if row is not None else self.index.get(token.lower())


def load_glove_subset(
    glove_path: Path, vocabulary: Iterable[str], cache_path: Path | None = None
) -> WordVectors:
    """Stream a GloVe ``.txt`` file and keep only the words we need.

    The full 840B.300d file is 5.6 GB / 2.2M words; loading it whole would take several GB
    of RAM, while our corpus needs only a few tens of thousands of words. Parsing is done
    on bytes and floats are decoded only for matching lines, which keeps it fast.
    """
    vocab = set(vocabulary)  # materialise once: `vocabulary` may be a one-shot iterator
    wanted = vocab | {w.lower() for w in vocab}
    source = glove_path.name
    if cache_path is not None and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        same_source = "source" in cached.files and str(cached["source"]) == source
        if same_source and wanted <= set(cached["queried"].tolist()):
            return WordVectors(cached["words"].tolist(), cached["vectors"])
    if not glove_path.exists():
        raise FileNotFoundError(f"GloVe file not found: {glove_path} (see README.md)")

    wanted_bytes = {w.encode() for w in wanted}
    words: list[str] = []
    seen: set[str] = set()
    rows: list[np.ndarray] = []
    dim: int | None = None
    with glove_path.open("rb") as f:
        for line in tqdm(f, desc=f"reading {glove_path.name}", unit=" lines", mininterval=5):
            if line[: line.find(b" ")] not in wanted_bytes:
                continue
            if dim is None:
                dim = line.count(b" ")
            # rsplit handles the few 840B "words" that contain spaces.
            parts = line.rstrip().rsplit(b" ", dim)
            word = parts[0].decode("utf-8", errors="replace")
            if word in wanted and word not in seen:
                seen.add(word)
                words.append(word)
                rows.append(np.array(parts[1:], dtype=np.float32))
    if not rows:
        raise ValueError(f"none of the {len(wanted)} requested words found in {glove_path}")
    vectors = np.vstack(rows)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path,
            words=np.array(words),
            vectors=vectors,
            queried=np.array(sorted(wanted)),
            source=np.array(source),
        )
    return WordVectors(words, vectors)


def sif_weights(tokenized: Iterable[list[str]], a: float = 1e-3) -> dict[str, float]:
    """Smooth inverse frequency weights ``a / (a + p(w))`` (Arora et al., 2017).

    ``p(w)`` is estimated on the corpus itself, so frequent words ("what", "the", "is")
    get small weights and rare, content-bearing words dominate the average.
    """
    counts = Counter(token.lower() for tokens in tokenized for token in tokens)
    total = sum(counts.values())
    return {word: a / (a + count / total) for word, count in counts.items()}


def embed_sentences(
    texts: Sequence[str],
    word_vectors: WordVectors,
    out_path: Path,
    weighting: Weighting = "mean",
    batch_size: int = 4096,
) -> tuple[np.memmap, int]:
    """Embed every text as a (weighted) average of its word vectors.

    The result is written to a ``.npy`` file through ``np.lib.format.open_memmap``, so
    the full matrix never has to sit in RAM, and is returned re-opened read-only.
    Texts without a single known word get a zero vector; their count is returned.
    """
    tokenized = [tokenize(text) for text in texts]
    weights = sif_weights(tokenized) if weighting == "sif" else None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=np.float32, shape=(len(texts), word_vectors.dim)
    )
    n_empty = 0
    for start in range(0, len(texts), batch_size):
        block = np.zeros((min(batch_size, len(texts) - start), word_vectors.dim), np.float32)
        for offset, tokens in enumerate(tokenized[start : start + batch_size]):
            rows, w = [], []
            for token in tokens:
                row = word_vectors.lookup(token)
                if row is not None:
                    rows.append(row)
                    w.append(1.0 if weights is None else weights[token.lower()])
            if rows:
                coefs = np.asarray(w, dtype=np.float32)
                block[offset] = coefs @ word_vectors.vectors[rows] / coefs.sum()
            else:
                n_empty += 1
        out[start : start + len(block)] = block
    out.flush()
    del out
    return np.load(out_path, mmap_mode="r"), n_empty


def oov_rate(texts: Sequence[str], word_vectors: WordVectors) -> float:
    """Share of tokens that are missing from the word-vector vocabulary."""
    tokens = [token for text in texts for token in tokenize(text)]
    missing = sum(word_vectors.lookup(token) is None for token in tokens)
    return missing / max(1, len(tokens))


def nearest_neighbors(
    query_ids: Sequence[int],
    matrix: np.ndarray,
    metric: str = "cosine",
    k: int = 5,
    batch_size: int = 512,
) -> np.ndarray:
    """Top-``k`` neighbours (excluding the query itself) using our NumPy distances."""
    fn = distances_np.DISTANCES[metric]
    higher_is_closer = distances_np.HIGHER_IS_CLOSER[metric]
    if not 0 < k < len(matrix):
        raise ValueError(f"k must be in [1, {len(matrix) - 1}], got {k}")
    query_ids = np.asarray(query_ids)
    result = np.empty((len(query_ids), k), dtype=np.int64)
    for start in range(0, len(query_ids), batch_size):
        ids = query_ids[start : start + batch_size]
        scores = fn(np.asarray(matrix[ids]), matrix)
        if higher_is_closer:
            scores = -scores
        scores[np.arange(len(ids)), ids] = np.inf  # never return the query itself
        top = np.argpartition(scores, k, axis=1)[:, :k]
        order = np.take_along_axis(scores, top, axis=1).argsort(axis=1)
        result[start : start + len(ids)] = np.take_along_axis(top, order, axis=1)
    return result


def paraphrase_recall(
    duplicate_pairs: Sequence[tuple[int, int]],
    matrix: np.ndarray,
    metric: str = "cosine",
    k: int = 10,
) -> float:
    """Share of QQP paraphrase pairs (both directions) where the partner is in the top-k."""
    sources = np.array([i for i, j in duplicate_pairs] + [j for i, j in duplicate_pairs])
    targets = np.array([j for i, j in duplicate_pairs] + [i for i, j in duplicate_pairs])
    neighbors = nearest_neighbors(sources, matrix, metric=metric, k=k)
    return float((neighbors == targets[:, None]).any(axis=1).mean())
