"""Section 4: the pipeline for the competition.

Dense, SPLADE and BM25 candidates are merged by a weighted sum of normalized scores; optionally
the best of them are rescored by a cross-encoder, whose score joins the same sum.

Run with ``uv run --no-sync python -m hw4.final_search`` after ``hw4.final_upload``.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient, models

from hw4 import encoders
from hw4.data import RESULTS_DIR, TOP_K, load_scifact, write_jsonl
from hw4.final_upload import FINAL
from hw4.metrics import mrr_at_k, summarize
from hw4.qdrant import TEXT, connect, timed_search, wait_until_green

CANDIDATES = 50  # from each retriever
MAX_QUERY_TIME = 1.5  # seconds, the limit from the assignment

type Scores = dict[int, float]


@dataclass(frozen=True)
class Weights:
    dense: float = 1.0
    splade: float = 0.0
    bm25: float = 0.0
    reranker: float = 0.0
    rerank_top: int = 0  # how many candidates the cross-encoder scores, 0 switches it off


# The best setting found by hw4.final_experiments.
BEST = Weights(splade=0.7, bm25=0.5)


def normalize(scores: Scores) -> Scores:
    """Scale scores to [0, 1]: scores of different models are not comparable otherwise."""
    if not scores:
        return {}
    low, high = min(scores.values()), max(scores.values())
    if high == low:
        return dict.fromkeys(scores, 1.0)
    return {i: (score - low) / (high - low) for i, score in scores.items()}


def merge(parts: Mapping[str, Scores], weights: Weights) -> Scores:
    """Weighted sum of the normalized scores; a document missing from a list gets zero there."""
    merged: Scores = {}
    for name, scores in parts.items():
        weight = getattr(weights, name)
        if weight:
            for i, score in normalize(scores).items():
                merged[i] = merged.get(i, 0.0) + weight * score
    return merged


def best(scores: Scores, k: int) -> list[int]:
    return sorted(scores, key=lambda i: (-scores[i], i))[:k]


def retrieve(client: QdrantClient, text: str, weights: Weights) -> dict[str, Scores]:
    """Get candidates with their scores from the retrievers that have a non-zero weight."""
    requests: dict[str, models.QueryRequest] = {}
    if weights.dense:
        vector = next(iter(encoders.dense_model(encoders.FINAL_DENSE).query_embed(text)))
        requests["dense"] = models.QueryRequest(
            query=vector.tolist(), using="dense", limit=CANDIDATES
        )
    if weights.splade:
        embedding = next(iter(encoders.sparse_model(encoders.SPLADE).query_embed(text)))
        requests["splade"] = models.QueryRequest(
            query=encoders.to_sparse_vector(embedding), using="splade", limit=CANDIDATES
        )
    if weights.bm25:
        requests["bm25"] = models.QueryRequest(
            query=models.TextQuery(text=text), using=TEXT, limit=CANDIDATES
        )
    responses = client.query_batch_points(FINAL, requests=list(requests.values()))
    return {
        name: {int(point.id): point.score for point in response.points}
        for name, response in zip(requests, responses, strict=True)
    }


def rerank(
    client: QdrantClient, text: str, ids: list[int], model: TextCrossEncoder | None = None
) -> Scores:
    model = model or encoders.cross_encoder(encoders.FINAL_CROSS_ENCODER)
    records = client.retrieve(FINAL, ids=ids, with_payload=[TEXT])
    documents = [record.payload[TEXT] for record in records]
    scores = model.rerank(text, documents)
    return {int(record.id): score for record, score in zip(records, scores, strict=True)}


def search(client: QdrantClient, text: str, weights: Weights = BEST) -> list[int]:
    parts = retrieve(client, text, weights)
    merged = merge(parts, weights)
    if weights.rerank_top:
        parts["reranker"] = rerank(client, text, best(merged, weights.rerank_top))
        merged = merge(parts, weights)
    return best(merged, TOP_K)


def main() -> None:
    client = connect()
    data = load_scifact()
    qrels = data.all_qrels()
    queries = {i: data.queries[i] for i in sorted(qrels)}
    wait_until_green(client, FINAL)

    found, times = timed_search(queries, lambda text: search(client, text), "final")
    record = summarize(found, qrels, times)
    record["MRR"] = record.pop("MRR@10")
    write_jsonl(RESULTS_DIR / "final_hybrid_results.jsonl", [record])

    per_split = {split: round(mrr_at_k(found, own), 4) for split, own in data.qrels.items()}
    print(f"{BEST}\n{record}\nMRR@10 by split: {per_split}, slowest query: {max(times):.3f} s")
    if max(times) > MAX_QUERY_TIME:
        print(f"WARNING: some queries take longer than the limit of {MAX_QUERY_TIME} s")


if __name__ == "__main__":
    main()
