"""Section 4: search for the best weights of the competition pipeline.

Run with ``uv run --no-sync python -m hw4.final_experiments`` after ``hw4.final_upload``.
Every retriever is asked once per query, then all the combinations of weights are compared
without new requests.
"""

from collections.abc import Iterable, Mapping
from dataclasses import asdict, replace
from itertools import product

from tqdm import tqdm

from hw4 import encoders
from hw4.data import RESULTS_DIR, TOP_K, Qrels, Record, Scifact, load_scifact, write_jsonl
from hw4.final_search import Scores, Weights, best, merge, rerank, retrieve
from hw4.metrics import mrr_at_k
from hw4.qdrant import connect

type Parts = Mapping[int, dict[str, Scores]]  # query id -> name of the source -> scores

SPLADE_WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)
BM25_WEIGHTS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)
RERANKER_WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 2.0)
RERANK_TOPS = (5, 10)


def rank(parts: Parts, weights: Weights) -> dict[int, list[int]]:
    """The same ranking as in ``final_search.search``, but from the saved scores."""
    found: dict[int, list[int]] = {}
    for query_id, scores in parts.items():
        merged = merge({k: v for k, v in scores.items() if k != "reranker"}, weights)
        if weights.rerank_top:
            top = best(merged, weights.rerank_top)
            rescored = {i: scores["reranker"][i] for i in top}
            merged = merge(scores | {"reranker": rescored}, weights)
        found[query_id] = best(merged, TOP_K)
    return found


def compare(parts: Parts, data: Scifact, settings: Iterable[Weights]) -> list[Record]:
    """MRR@10 on both splits together, which the competition uses, and on each of them."""
    everything = data.all_qrels()
    splits: dict[str, Qrels] = {"MRR@10": everything} | {
        f"MRR@10_{split}": qrels for split, qrels in data.qrels.items()
    }
    records: list[Record] = []
    for weights in settings:
        found = rank(parts, weights)
        records.append(
            asdict(weights) | {name: mrr_at_k(found, qrels) for name, qrels in splits.items()}
        )
    return records


def best_weights(records: list[Record], metric: str = "MRR@10") -> Weights:
    record = max(records, key=lambda record: record[metric])
    return Weights(**{name: record[name] for name in asdict(Weights())})


def main() -> None:
    client = connect()
    data = load_scifact()
    queries = {i: data.queries[i] for i in sorted(data.all_qrels())}

    everything = Weights(dense=1, splade=1, bm25=1)
    parts = {
        i: retrieve(client, text, everything)
        for i, text in tqdm(queries.items(), desc="retrieve", mininterval=5)
    }
    single = [Weights(dense=0, splade=1), Weights(dense=0, bm25=1)]
    fusion = [Weights(splade=s, bm25=b) for s, b in product(SPLADE_WEIGHTS, BM25_WEIGHTS)]
    records = compare(parts, data, single + fusion)
    first_stage = best_weights(records)
    print(f"Best without reranking: {first_stage}", flush=True)

    # About half an hour on CPU.
    name = encoders.FINAL_CROSS_ENCODER_FP16 if encoders.has_gpu() else encoders.FINAL_CROSS_ENCODER
    model = encoders.cross_encoder(name, encoders.DOCUMENTS)
    for i, text in tqdm(queries.items(), desc="rerank", mininterval=5):
        top = best(merge(parts[i], first_stage), max(RERANK_TOPS))
        parts[i]["reranker"] = rerank(client, text, top, model)
    reranking = [
        replace(first_stage, reranker=weight, rerank_top=top)
        for weight, top in product(RERANKER_WEIGHTS, RERANK_TOPS)
        if weight
    ]
    records += compare(parts, data, reranking)
    write_jsonl(RESULTS_DIR / "final_experiments.jsonl", records)

    print(f"Best: {best_weights(records)}, {max(r['MRR@10'] for r in records):.4f}")
    # An honest estimate for new queries: the weights are chosen on train and checked on test.
    chosen = max(records, key=lambda record: record["MRR@10_train"])
    print(f"Chosen on train: {chosen}")


if __name__ == "__main__":
    main()
