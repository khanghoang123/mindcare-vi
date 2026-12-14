"""Gói tạo Vector Embedding và quản lý chỉ mục tìm kiếm (Indexing)."""

from mindcare.indexing.build import build_index
from mindcare.indexing.embeddings import DEFAULT_EMBED_MODEL, get_embed_model
from mindcare.indexing.vector_store import (
    INDEX_META_FILENAME,
    VECTOR_INDEX_ID,
    IndexMetadata,
    VectorStoreKind,
    count_points,
    create_storage_context,
    file_sha256,
    get_index_persist_dir,
    get_qdrant_client,
    get_qdrant_clients,
    get_qdrant_vector_store,
    is_index_persisted,
    load_index,
    load_persisted_index,
    read_index_meta,
    write_index_meta,
)

__all__ = [
    "DEFAULT_EMBED_MODEL",
    "INDEX_META_FILENAME",
    "VECTOR_INDEX_ID",
    "IndexMetadata",
    "VectorStoreKind",
    "build_index",
    "count_points",
    "create_storage_context",
    "file_sha256",
    "get_embed_model",
    "get_index_persist_dir",
    "get_qdrant_client",
    "get_qdrant_clients",
    "get_qdrant_vector_store",
    "is_index_persisted",
    "load_index",
    "load_persisted_index",
    "read_index_meta",
    "write_index_meta",
]
