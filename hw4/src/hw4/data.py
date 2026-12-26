"""Paths, SciFact loading and JSONL helpers shared by all scripts."""

import json
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Literal

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MODELS_DIR = DATA_DIR / "models"
RESULTS_DIR = ROOT / "results"

DATASET = "mteb/scifact"
TOP_K = 10

type Split = Literal["train", "test"]
type Payload = dict[str, str]
type Record = dict[str, Any]
type Qrels = dict[int, set[int]]


@dataclass(frozen=True)
class Scifact:
    """SciFact ids are decimal strings, so they are stored as integers and used as point ids."""

    corpus: dict[int, Payload]  # original `_id`, `title` and `text`
    queries: dict[int, str]
    qrels: dict[Split, Qrels]

    def all_qrels(self) -> Qrels:
        """Judgments of both splits together."""
        merged: Qrels = {}
        for qrels in self.qrels.values():
            for query_id, relevant in qrels.items():
                merged.setdefault(query_id, set()).update(relevant)
        return merged


def load_scifact() -> Scifact:
    """Read SciFact from the local copy, downloading it on the first call."""
    os.environ.setdefault("HF_DATASETS_CACHE", str(DATA_DIR / "datasets"))
    from datasets import load_dataset  # noqa: PLC0415  (reads the variable above on import)

    corpus = load_dataset(DATASET, "corpus", split="corpus")
    queries = load_dataset(DATASET, "queries", split="queries")
    qrels: dict[Split, Qrels] = {"train": {}, "test": {}}
    for split, judgments in qrels.items():
        for row in load_dataset(DATASET, "default", split=split):
            if row["score"] > 0:
                judgments.setdefault(int(row["query-id"]), set()).add(int(row["corpus-id"]))
    return Scifact(
        corpus={
            int(row["_id"]): {key: row[key] for key in ("_id", "title", "text")} for row in corpus
        },
        queries={int(row["_id"]): row["text"] for row in queries},
        qrels=qrels,
    )


def batched[T](items: Iterable[T], size: int) -> Iterator[list[T]]:
    """Split any iterable into lists of ``size`` items without reading it whole."""
    if size < 1:
        raise ValueError(f"batch size must be positive, got {size}")
    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield batch


def write_jsonl(path: Path, records: Iterable[Record]) -> None:
    """Write all records, replacing the file only after the last one is ready."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    with partial.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    partial.replace(path)
    print(f"Saved {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}", flush=True)
