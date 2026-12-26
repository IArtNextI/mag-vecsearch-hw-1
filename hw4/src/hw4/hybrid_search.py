"""Section 3.2: fusion, ColBERT and cross-encoder over the same dense and BM25 candidates.

Run with ``uv run --no-sync python -m hw4.hybrid_search`` after ``hw4.hybrid_upload``.
"""

from collections.abc import Callable

from qdrant_client import QdrantClient, models

from hw4 import encoders
from hw4.data import RESULTS_DIR, TOP_K, Record, load_scifact, write_jsonl
from hw4.hybrid_upload import LATE
from hw4.metrics import summarize
from hw4.qdrant import HYBRID, TEXT, connect, point_ids, timed_search, wait_until_green

CANDIDATES = 10  # from each of the two methods
RRF_KS = (1, 2, 5, 10, 20, 60, 100)


def encode_dense(text: str) -> list[float]:
    return next(iter(encoders.dense_model(encoders.DENSE).query_embed(text))).tolist()


def prefetch(text: str) -> list[models.Prefetch]:
    """Requests for candidates, the same for all methods of the section."""
    return [
        models.Prefetch(query=encode_dense(text), using="dense", limit=CANDIDATES),
        models.Prefetch(query=models.TextQuery(text=text), using=TEXT, limit=CANDIDATES),
    ]


def search_single(client: QdrantClient, text: str, using: str) -> list[int]:
    """Search by one of the two methods, as a baseline."""
    query = encode_dense(text) if using == "dense" else models.TextQuery(text=text)
    return point_ids(
        client.query_points(HYBRID, query=query, using=using, limit=TOP_K, with_payload=False)
    )


def search_fusion(
    client: QdrantClient, text: str, query: models.RrfQuery | models.FusionQuery
) -> list[int]:
    return point_ids(
        client.query_points(
            HYBRID, prefetch=prefetch(text), query=query, limit=TOP_K, with_payload=False
        )
    )


def search_colbert(client: QdrantClient, text: str) -> list[int]:
    query = next(iter(encoders.colbert_model().query_embed(text))).tolist()
    return point_ids(
        client.query_points(
            LATE,
            prefetch=prefetch(text),
            query=query,
            using="colbert",
            limit=TOP_K,
            with_payload=False,
        )
    )


def search_cross_encoder(client: QdrantClient, text: str) -> list[int]:
    """Take the union of the candidates in random order and sort it by the model's scores."""
    points = client.query_points(
        HYBRID,
        prefetch=prefetch(text),
        query=models.SampleQuery(sample=models.Sample.RANDOM),
        limit=2 * CANDIDATES,
        with_payload=[TEXT],
    ).points
    documents = [point.payload[TEXT] for point in points]
    scores = encoders.cross_encoder(encoders.CROSS_ENCODER).rerank(text, documents)
    ranked = sorted(zip(scores, points, strict=True), key=lambda pair: pair[0], reverse=True)
    return [int(point.id) for _, point in ranked[:TOP_K]]


def main() -> None:
    client = connect()
    data = load_scifact()
    test = data.qrels["test"]
    queries = {i: data.queries[i] for i in sorted(test)}
    for name in (HYBRID, LATE):
        wait_until_green(client, name)
    records: list[Record] = []

    def evaluate(method: Record, search: Callable[[str], list[int]]) -> None:
        found, times = timed_search(queries, search, str(method))
        records.append(method | summarize(found, test, times))
        print(records[-1], flush=True)

    evaluate({"method": "dense"}, lambda text: search_single(client, text, "dense"))
    evaluate({"method": "bm25_payload"}, lambda text: search_single(client, text, TEXT))
    for k in RRF_KS:
        rrf = models.RrfQuery(rrf=models.Rrf(k=k))
        evaluate({"method": "rrf", "k": k}, lambda text, q=rrf: search_fusion(client, text, q))
    dbsf = models.FusionQuery(fusion=models.Fusion.DBSF)
    evaluate({"method": "dbsf"}, lambda text: search_fusion(client, text, dbsf))
    evaluate(
        {"method": "colbert", "model": encoders.COLBERT}, lambda text: search_colbert(client, text)
    )
    evaluate(
        {"method": "cross_encoder", "model": encoders.CROSS_ENCODER},
        lambda text: search_cross_encoder(client, text),
    )
    write_jsonl(RESULTS_DIR / "hybrid_search_results.jsonl", records)


if __name__ == "__main__":
    main()
