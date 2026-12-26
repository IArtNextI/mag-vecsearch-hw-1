"""FastEmbed models used in the homework. Everything runs locally through ONNX Runtime.

Documents are encoded on GPU if ``fastembed-gpu`` is installed. Queries are always encoded on CPU,
so the search times do not depend on the way the collections were filled.
"""

from functools import cache

from fastembed import LateInteractionTextEmbedding, SparseEmbedding, SparseTextEmbedding
from fastembed import TextEmbedding as DenseEmbedding
from fastembed.common.model_description import ModelSource, PoolingType
from fastembed.common.types import Device
from fastembed.rerank.cross_encoder import TextCrossEncoder
from onnxruntime import get_available_providers
from qdrant_client import models

from hw4.data import MODELS_DIR

BM25 = "Qdrant/bm25"
SPLADE = "prithivida/Splade_PP_en_v1"
OPENSEARCH = "opensearch-project/opensearch-neural-sparse-encoding-doc-v3-gte"
DENSE = "sentence-transformers/all-MiniLM-L6-v2"
COLBERT = "answerdotai/answerai-colbert-small-v1"
CROSS_ENCODER = "Xenova/ms-marco-MiniLM-L-6-v2"

# Section 4. The search has to run on CPU, so the queries go through the INT8 versions. FP16 is fast
# only on GPU and INT8 is not supported there, so documents are encoded by FP16 if there is a GPU.
FINAL_DENSE = "Alibaba-NLP/gte-large-en-v1.5"
FINAL_DENSE_FP16 = f"{FINAL_DENSE}-fp16"  # a name for FastEmbed, the weights are in the same repo
FINAL_CROSS_ENCODER = "Alibaba-NLP/gte-reranker-modernbert-base"
FINAL_CROSS_ENCODER_FP16 = f"{FINAL_CROSS_ENCODER}-fp16"  # for experiments on GPU

CACHE_DIR = str(MODELS_DIR)
QUERIES = Device.CPU
DOCUMENTS = Device.AUTO


def has_gpu() -> bool:
    return "CUDAExecutionProvider" in get_available_providers()


@cache
def register_custom_models() -> None:
    """Describe the models that FastEmbed does not know."""
    files = {FINAL_DENSE: "onnx/model_quantized.onnx", FINAL_DENSE_FP16: "onnx/model_fp16.onnx"}
    for name, model_file in files.items():
        DenseEmbedding.add_custom_model(
            model=name,
            pooling=PoolingType.CLS,
            normalization=True,
            sources=ModelSource(hf=FINAL_DENSE),
            dim=1024,
            model_file=model_file,
        )
    files = {
        FINAL_CROSS_ENCODER: "onnx/model_quantized.onnx",
        FINAL_CROSS_ENCODER_FP16: "onnx/model_fp16.onnx",
    }
    for name, model_file in files.items():
        TextCrossEncoder.add_custom_model(
            model=name, sources=ModelSource(hf=FINAL_CROSS_ENCODER), model_file=model_file
        )


@cache
def sparse_model(
    name: str, device: Device = QUERIES, *, lazy: bool = False, **options: float
) -> SparseTextEmbedding:
    """Load a sparse model; ``options`` are the parameters of BM25: ``k``, ``b``, ``avg_len``."""
    return SparseTextEmbedding(name, cache_dir=CACHE_DIR, cuda=device, lazy_load=lazy, **options)


@cache
def dense_model(name: str, device: Device = QUERIES, *, lazy: bool = False) -> DenseEmbedding:
    register_custom_models()
    return DenseEmbedding(name, cache_dir=CACHE_DIR, cuda=device, lazy_load=lazy)


@cache
def colbert_model(device: Device = QUERIES, *, lazy: bool = False) -> LateInteractionTextEmbedding:
    return LateInteractionTextEmbedding(COLBERT, cache_dir=CACHE_DIR, cuda=device, lazy_load=lazy)


@cache
def cross_encoder(name: str, device: Device = QUERIES, *, lazy: bool = False) -> TextCrossEncoder:
    register_custom_models()
    return TextCrossEncoder(name, cache_dir=CACHE_DIR, cuda=device, lazy_load=lazy)


def to_sparse_vector(embedding: SparseEmbedding) -> models.SparseVector:
    return models.SparseVector(indices=embedding.indices.tolist(), values=embedding.values.tolist())
