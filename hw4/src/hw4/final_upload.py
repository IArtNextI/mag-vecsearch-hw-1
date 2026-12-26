"""Section 4: collection ``hw4_final`` with embeddings of titles together with texts.

Run with ``uv run --no-sync python -m hw4.final_upload``.
"""

import time

from qdrant_client import QdrantClient, models

from hw4 import encoders
from hw4.data import RESULTS_DIR, Payload, Record, batched, load_scifact, write_jsonl
from hw4.hybrid_upload import by_length
from hw4.qdrant import (
    TEXT,
    add_vectors,
    check_vectors,
    connect,
    create_bm25_index,
    recreate_collection,
    wait_until_green,
)

FINAL = "hw4_final"
DENSE_SIZE = 1024
ENCODE_BATCH_SIZE = 8


def with_titles(corpus: dict[int, Payload]) -> dict[int, Payload]:
    """Put the title in front of the text, so that all the retrievers can see it."""
    return {
        i: payload | {TEXT: f"{payload['title']}\n{payload[TEXT]}".strip()}
        for i, payload in corpus.items()
    }


def create_final(client: QdrantClient, documents: dict[int, Payload]) -> None:
    recreate_collection(
        client,
        FINAL,
        vectors_config={
            "dense": models.VectorParams(size=DENSE_SIZE, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={"splade": models.SparseVectorParams()},
    )
    for batch in batched(documents.items(), 128):
        points = [models.PointStruct(id=i, vector={}, payload=payload) for i, payload in batch]
        client.upsert(FINAL, points=points, wait=True)
    create_bm25_index(client, FINAL)


def add_embeddings(client: QdrantClient, field: str, documents: dict[int, Payload]) -> Record:
    ids = by_length(documents)
    texts = [documents[i][TEXT] for i in ids]
    start = time.perf_counter()
    if field == "dense":
        name = encoders.FINAL_DENSE_FP16 if encoders.has_gpu() else encoders.FINAL_DENSE
        embeddings = encoders.dense_model(name, encoders.DOCUMENTS).embed(
            texts, batch_size=ENCODE_BATCH_SIZE
        )
        vectors = [(i, e.tolist()) for i, e in zip(ids, embeddings, strict=True)]
    else:
        name = encoders.SPLADE
        embeddings = encoders.sparse_model(name, encoders.DOCUMENTS).embed(
            texts, batch_size=ENCODE_BATCH_SIZE
        )
        vectors = [(i, encoders.to_sparse_vector(e)) for i, e in zip(ids, embeddings, strict=True)]
    encoded = time.perf_counter()
    add_vectors(client, FINAL, field, vectors)
    check_vectors(client, FINAL, field, len(documents))
    return {"method": field, "model": name, "encode_time": encoded - start}


def main() -> None:
    client = connect()
    documents = with_titles(load_scifact().corpus)
    create_final(client, documents)
    records: list[Record] = []
    for field in ("dense", "splade"):
        records.append(add_embeddings(client, field, documents))
        print(records[-1], flush=True)
    wait_until_green(client, FINAL)
    write_jsonl(RESULTS_DIR / "final_upload_results.jsonl", records)


if __name__ == "__main__":
    main()
