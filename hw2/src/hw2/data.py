"""Paths, dataset loading and JSONL helpers shared by all scripts."""

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VECTORS_PATH = ROOT / "data" / "vectors.npy"
RESULTS_DIR = ROOT / "results"
GROUND_TRUTH_PATH = RESULTS_DIR / "ground_truth.jsonl"

TOP_K = 10


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Return an L2-normalized float32 copy; zero rows stay zero.

    On unit vectors the rankings by cosine similarity, dot product and L2 distance are the
    same, so every library can use whichever of them it supports best.
    """
    result = np.array(vectors, dtype=np.float32, order="C")
    norms = np.linalg.norm(result, axis=1, keepdims=True)
    norms[norms == 0] = 1
    result /= norms
    return result


def load_vectors(path: Path = VECTORS_PATH) -> np.ndarray:
    """Load the dataset as L2-normalized float32 vectors."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found, run scripts/download_data.sh first")
    return normalize(np.load(path, mmap_mode="r"))


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")


def save_neighbours(path: Path, batches: Iterable[np.ndarray]) -> None:
    """Write batches of neighbour ids as ``{"query_id": [neighbour ids]}`` lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    query_id = 0
    with partial.open("w", encoding="utf-8") as file:
        for batch in batches:
            for neighbours in batch.tolist():
                file.write(json.dumps({str(query_id): neighbours}) + "\n")
                query_id += 1
    partial.replace(path)


def load_neighbours(path: Path = GROUND_TRUTH_PATH) -> np.ndarray:
    """Read the file written by :func:`save_neighbours` into an ``(n, k)`` array."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found, run `python -m hw2.ground_truth` first")
    rows: list[list[int]] = []
    for expected_id, record in enumerate(read_jsonl(path)):
        ((query_id, neighbours),) = record.items()
        if int(query_id) != expected_id:
            raise ValueError(f"{path}: expected query {expected_id}, got {query_id}")
        rows.append(neighbours)
    return np.array(rows, dtype=np.int64)
