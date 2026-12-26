"""Tests that need neither the dataset, nor the models, nor a running Qdrant."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from fastembed import SparseEmbedding

from hw4.data import Scifact, batched, write_jsonl
from hw4.encoders import to_sparse_vector
from hw4.final_experiments import rank
from hw4.final_search import Weights, best, merge, normalize
from hw4.final_upload import with_titles
from hw4.metrics import mrr_at_k, summarize
from hw4.qdrant import timed_search


def test_mrr() -> None:
    qrels = {1: {10}, 2: {20, 21}, 3: {30}, 4: {40}}
    found = {1: [10, 11], 2: [5, 21, 20], 3: [1, 2, 3]}  # nothing was found for query 4
    assert mrr_at_k(found, qrels) == pytest.approx((1 + 1 / 2 + 0 + 0) / 4)
    assert mrr_at_k(found, qrels, k=1) == pytest.approx(1 / 4)
    with pytest.raises(ValueError, match="judged"):
        mrr_at_k(found, {})


def test_mrr_ignores_results_after_the_tenth() -> None:
    assert mrr_at_k({1: [*range(10), 99]}, {1: {99}}) == 0
    assert mrr_at_k({1: [*range(9), 99]}, {1: {99}}) == pytest.approx(0.1)


def test_summarize_counts_all_queries_in_qps() -> None:
    record = summarize({1: [10], 2: [20], 3: []}, {1: {10}}, times=[0.5, 0.75, 0.25])
    assert record == {"MRR@10": 1.0, "total_search_time": 1.5, "QPS": 2.0}


def test_timed_search_returns_every_query() -> None:
    queries = {7: "a", 8: "bb"}
    found, times = timed_search(queries, lambda text: [len(text)], "test")
    assert found == {7: [1], 8: [2]}
    assert len(times) == 2
    assert min(times) > 0


def test_all_qrels_merges_splits() -> None:
    data = Scifact(corpus={}, queries={}, qrels={"train": {1: {5}, 2: {6}}, "test": {1: {7}}})
    assert data.all_qrels() == {1: {5, 7}, 2: {6}}
    assert data.qrels["train"] == {1: {5}, 2: {6}}  # the splits themselves do not change


def test_batched_is_lazy() -> None:
    def numbers() -> Iterator[int]:
        yield from range(3)
        raise AssertionError("read too far")

    assert next(batched(numbers(), 2)) == [0, 1]
    assert list(batched(range(5), 2)) == [[0, 1], [2, 3], [4]]


def test_write_jsonl(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "a" / "b.jsonl", [{"MRR@10": 0.5}, {"k": 2}])
    assert (tmp_path / "a" / "b.jsonl").read_text() == '{"MRR@10": 0.5}\n{"k": 2}\n'


def test_to_sparse_vector() -> None:
    vector = to_sparse_vector(SparseEmbedding(indices=np.array([3, 1]), values=np.array([0.5, 2])))
    assert (vector.indices, vector.values) == ([3, 1], [0.5, 2.0])


def test_with_titles_keeps_the_original() -> None:
    corpus = {
        1: {"_id": "1", "title": "T", "text": "body"},
        2: {"_id": "2", "title": "", "text": "x"},
    }
    documents = with_titles(corpus)
    assert documents[1] == {"_id": "1", "title": "T", "text": "T\nbody"}
    assert documents[2]["text"] == "x"
    assert corpus[1]["text"] == "body"


def test_normalize() -> None:
    assert normalize({1: 2.0, 2: 4.0, 3: 3.0}) == {1: 0.0, 2: 1.0, 3: 0.5}
    assert normalize({1: 7.0}) == {1: 1.0}
    assert normalize({}) == {}


def test_merge_and_best() -> None:
    parts = {"dense": {1: 0.9, 2: 0.8, 3: 0.7}, "bm25": {3: 12.0, 4: 2.0}}
    assert best(merge(parts, Weights()), 2) == [1, 2]
    assert best(merge(parts, Weights(bm25=2)), 10) == [3, 1, 2, 4]
    assert best({5: 1.0, 4: 1.0}, 10) == [4, 5]  # ties are broken in a stable way


def test_rank_applies_reranker_only_to_the_top() -> None:
    parts = {1: {"dense": {1: 1.0, 2: 0.9, 3: 0.0}, "reranker": {1: -5.0, 2: 5.0, 3: 100.0}}}
    assert rank(parts, Weights()) == {1: [1, 2, 3]}
    assert rank(parts, Weights(reranker=1, rerank_top=2)) == {1: [2, 1, 3]}
