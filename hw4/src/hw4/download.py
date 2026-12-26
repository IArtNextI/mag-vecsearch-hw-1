"""Download SciFact and the weights of all models into ``hw4/data``.

Run with ``uv run --no-sync python -m hw4.download``. Existing files are not downloaded again.
"""

from hw4 import encoders
from hw4.data import load_scifact


def main() -> None:
    data = load_scifact()
    judged = {split: len(qrels) for split, qrels in data.qrels.items()}
    print(f"SciFact: {len(data.corpus)} documents, {len(data.queries)} queries, judged: {judged}")

    # Lazy models download the weights, but do not load them into memory.
    encoders.sparse_model(encoders.BM25, lazy=True)
    encoders.dense_model(encoders.DENSE, lazy=True)
    encoders.cross_encoder(encoders.CROSS_ENCODER, lazy=True)
    encoders.colbert_model(lazy=True)
    encoders.sparse_model(encoders.SPLADE, lazy=True)
    encoders.sparse_model(encoders.OPENSEARCH, lazy=True)
    encoders.dense_model(encoders.FINAL_DENSE, lazy=True)
    encoders.dense_model(encoders.FINAL_DENSE_FP16, lazy=True)
    encoders.cross_encoder(encoders.FINAL_CROSS_ENCODER, lazy=True)
    encoders.cross_encoder(encoders.FINAL_CROSS_ENCODER_FP16, lazy=True)
    print("All models are ready")


if __name__ == "__main__":
    main()
