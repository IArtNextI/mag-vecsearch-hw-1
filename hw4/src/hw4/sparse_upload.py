"""Section 2.1: collection ``hw4`` with the BM25 payload index and three sparse vectors.

Run with ``uv run --no-sync python -m hw4.sparse_upload``.
"""

import time
from collections.abc import Iterable
from statistics import mean

from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models

from hw4 import encoders
from hw4.data import RESULTS_DIR, Payload, Record, batched, load_scifact, write_jsonl
from hw4.qdrant import (
    HYBRID,
    TEXT,
    add_vectors,
    check_vectors,
    connect,
    create_bm25_index,
    recreate_collection,
    wait_until_green,
)

DENSE_SIZE = 384
BATCH_SIZE = 128
SPARSE_MODELS = {
    "bm25": encoders.BM25,
    "splade": encoders.SPLADE,
    "opensearch": encoders.OPENSEARCH,
}
# Small batches: SPLADE returns a score for each of 30 522 vocabulary entries for every token.
ENCODE_BATCH_SIZES = {"bm25": 256, "splade": 8, "opensearch": 8}


def create_main(client: QdrantClient) -> None:
    recreate_collection(
        client,
        HYBRID,
        vectors_config={
            "dense": models.VectorParams(size=DENSE_SIZE, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={
            "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF),
            "splade": models.SparseVectorParams(),
            "opensearch": models.SparseVectorParams(),
        },
    )


def upload_texts(client: QdrantClient, corpus: dict[int, Payload]) -> None:
    for batch in batched(corpus.items(), BATCH_SIZE):
        points = [models.PointStruct(id=i, vector={}, payload=payload) for i, payload in batch]
        client.upsert(HYBRID, points=points, wait=True)


def prepare_payload_search(client: QdrantClient, corpus: dict[int, Payload]) -> Record:
    start = time.perf_counter()
    upload_texts(client, corpus)
    uploaded = time.perf_counter()
    create_bm25_index(client, HYBRID)
    indexed = time.perf_counter()
    return {
        "method": "bm25_payload",
        "upload_time": uploaded - start,
        "index_time": indexed - uploaded,
        "total_time": indexed - start,
    }


def encode_documents(
    model: SparseTextEmbedding, corpus: dict[int, Payload], batch_size: int
) -> Iterable[tuple[int, models.SparseVector]]:
    """Encode documents from short to long, so that batches contain less padding."""
    ids = sorted(corpus, key=lambda i: len(corpus[i][TEXT]))
    embeddings = model.embed([corpus[i][TEXT] for i in ids], batch_size=batch_size)
    return zip(ids, map(encoders.to_sparse_vector, embeddings), strict=True)


def add_sparse(client: QdrantClient, field: str, corpus: dict[int, Payload]) -> Record:
    model = encoders.sparse_model(SPARSE_MODELS[field], encoders.DOCUMENTS)
    start = time.perf_counter()
    if field == "bm25":  # an extra pass over the corpus, a part of encoding for this method
        model = encoders.sparse_model(encoders.BM25, avg_len=average_length(corpus))
    vectors = list(encode_documents(model, corpus, ENCODE_BATCH_SIZES[field]))
    encoded = time.perf_counter()
    add_vectors(client, HYBRID, field, vectors, BATCH_SIZE)
    uploaded = time.perf_counter()
    check_vectors(client, HYBRID, field, len(corpus))
    return {
        "method": field,
        "model": SPARSE_MODELS[field],
        "encode_time": encoded - start,
        "upload_time": uploaded - encoded,
        "total_time": uploaded - start,
        "nonzero_per_document": mean(len(vector.indices) for _, vector in vectors),
    }


def average_length(corpus: dict[int, Payload]) -> float:
    """Average number of terms that FastEmbed BM25 keeps in a document.

    FastEmbed normalizes by the length after the removal of stop words and does not expose it.
    With ``b=0`` a weight is ``f * (k + 1) / (f + k)``, so the frequency ``f`` can be restored.
    """
    k = 1.2
    model = encoders.sparse_model(encoders.BM25, k=k, b=0.0)
    embeddings = model.embed([payload[TEXT] for payload in corpus.values()])
    return mean(float((k * e.values / (k + 1 - e.values)).sum()) for e in embeddings)


def main() -> None:
    client = connect()
    corpus = load_scifact().corpus
    create_main(client)
    records = [prepare_payload_search(client, corpus)]
    print(records[-1], flush=True)
    for field in SPARSE_MODELS:
        records.append(add_sparse(client, field, corpus))
        print(records[-1], flush=True)
    wait_until_green(client, HYBRID)
    write_jsonl(RESULTS_DIR / "sparse_upload_results.jsonl", records)


if __name__ == "__main__":
    main()
