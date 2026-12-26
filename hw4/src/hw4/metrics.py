"""Search quality and speed metrics."""

from collections.abc import Mapping, Sequence

from hw4.data import TOP_K, Qrels, Record

type Ranking = Mapping[int, Sequence[int]]  # query id -> document ids, the best one first


def mrr_at_k(found: Ranking, qrels: Qrels, k: int = TOP_K) -> float:
    """Mean reciprocal rank of the first relevant document over all queries of ``qrels``.

    A query without a relevant document in the first ``k`` results, or without any results,
    contributes zero.
    """
    if not qrels:
        raise ValueError("no judged queries")
    total = 0.0
    for query_id, relevant in qrels.items():
        for rank, document_id in enumerate(found.get(query_id, ())[:k], start=1):
            if document_id in relevant:
                total += 1 / rank
                break
    return total / len(qrels)


def summarize(found: Ranking, qrels: Qrels, times: Sequence[float]) -> Record:
    """Quality over the judged queries and speed over all searched ones."""
    total = sum(times)
    return {
        "MRR@10": mrr_at_k(found, qrels),
        "total_search_time": total,
        "QPS": len(times) / total,
    }
