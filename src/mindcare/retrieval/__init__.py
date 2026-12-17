"""Gói truy xuất thông tin (Retrieval) và tổng hợp câu trả lời có trích nguồn (RAG)."""

from mindcare.retrieval.base import (
    AnswerWithSources,
    RerankerParams,
    RetrievalConfig,
    RetrievedChunk,
    Retriever,
    RetrieverParams,
)
from mindcare.retrieval.citations import disorder_label, format_citation
from mindcare.retrieval.dense import DenseRetriever
from mindcare.retrieval.engine import (
    DEFAULT_RETRIEVAL_CONFIG,
    RagEngine,
    build_engine,
    build_retriever,
    load_chunks_for_config,
    load_index_for_config,
    needs_dense_index,
)
from mindcare.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from mindcare.retrieval.rerankers import CrossEncoderReranker, RerankingRetriever
from mindcare.retrieval.sparse import BM25Retriever, Bm25Tokenizer, tokenize_for_bm25

__all__ = [
    "DEFAULT_RETRIEVAL_CONFIG",
    "AnswerWithSources",
    "BM25Retriever",
    "Bm25Tokenizer",
    "CrossEncoderReranker",
    "DenseRetriever",
    "HybridRetriever",
    "RagEngine",
    "RerankerParams",
    "RerankingRetriever",
    "RetrievalConfig",
    "RetrievedChunk",
    "Retriever",
    "RetrieverParams",
    "build_engine",
    "build_retriever",
    "disorder_label",
    "format_citation",
    "load_chunks_for_config",
    "load_index_for_config",
    "needs_dense_index",
    "reciprocal_rank_fusion",
    "tokenize_for_bm25",
]
