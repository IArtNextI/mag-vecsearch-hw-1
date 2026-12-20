"""Paths, dataset loading and JSONL helpers shared by all scripts."""

import json
from collections.abc import Iterable, Iterator
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
VECTORS_PATH = DATA_DIR / "vectors.npy"
PAYLOADS_PATH = DATA_DIR / "payloads.jsonl"
TESTS_PATH = DATA_DIR / "tests.jsonl"
RESULTS_DIR = ROOT / "results"
GROUND_TRUTH_PATH = RESULTS_DIR / "ground_truth.jsonl"

TOP_K = 10
NO_ID = -1  # pads the rows of id matrices when there are fewer than k results

type Payload = dict[str, Any]
type Record = dict[str, Any]


def load_vectors(path: Path = VECTORS_PATH) -> np.ndarray:
    """Memory-map the dataset, so that only the rows in use are read from the disk."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found, run scripts/download_data.sh first")
    return np.load(path, mmap_mode="r")


def iter_payloads(path: Path = PAYLOADS_PATH) -> Iterator[Payload]:
    return read_jsonl(path)


def batched[T](items: Iterable[T], size: int) -> Iterator[list[T]]:
    """Split any iterable into lists of ``size`` items without reading it whole."""
    if size < 1:
        raise ValueError(f"batch size must be positive, got {size}")
    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield batch


def read_jsonl(path: Path) -> Iterator[Record]:
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, records: Iterable[Record]) -> None:
    """Write all records, replacing the file only after the last one is ready."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    with partial.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    partial.replace(path)
    print(f"Saved {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}", flush=True)


def load_neighbours(path: Path = GROUND_TRUTH_PATH) -> np.ndarray:
    """Read ``{"query_id": [neighbour ids]}`` lines into an ``(n, k)`` array."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found, run `python -m hw3.ground_truth` first")
    rows: list[list[int]] = []
    for expected_id, record in enumerate(read_jsonl(path)):
        ((query_id, neighbours),) = record.items()
        if int(query_id) != expected_id:
            raise ValueError(f"{path}: expected query {expected_id}, got {query_id}")
        rows.append(neighbours)
    return pad_rows(rows, TOP_K)


def pad_rows(rows: Iterable[list[int]], width: int) -> np.ndarray:
    """Stack id lists of different lengths, filling the missing places with ``NO_ID``."""
    return np.array([row[:width] + [NO_ID] * (width - len(row)) for row in rows], dtype=np.int64)
