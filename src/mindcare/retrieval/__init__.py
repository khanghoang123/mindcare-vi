"""Gói truy xuất thông tin (Retrieval) và tổng hợp câu trả lời có trích nguồn (RAG)."""

from mindcare.retrieval.base import (
    AnswerWithSources,
    RetrievalConfig,
    RetrievedChunk,
    Retriever,
    RetrieverParams,
)
from mindcare.retrieval.citations import format_citation
from mindcare.retrieval.dense import DenseRetriever
from mindcare.retrieval.engine import (
    DEFAULT_RETRIEVAL_CONFIG,
    RagEngine,
    build_engine,
    build_retriever,
)

__all__ = [
    "DEFAULT_RETRIEVAL_CONFIG",
    "AnswerWithSources",
    "DenseRetriever",
    "RagEngine",
    "RetrievalConfig",
    "RetrievedChunk",
    "Retriever",
    "RetrieverParams",
    "build_engine",
    "build_retriever",
    "format_citation",
]
