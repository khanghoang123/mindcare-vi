"""Dựng VectorStoreIndex (lưu đĩa hoặc Qdrant) từ danh sách TextNode kèm `index_meta.json`."""

import logging
import time
import uuid
from pathlib import Path

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from qdrant_client import QdrantClient

from mindcare.config import Settings, get_settings, load_yaml_config
from mindcare.exceptions import ConfigError
from mindcare.indexing.embeddings import DEFAULT_EMBED_MODEL, get_embed_model
from mindcare.indexing.vector_store import (
    VECTOR_INDEX_ID,
    VectorStoreKind,
    count_points,
    create_storage_context,
    file_sha256,
    get_index_persist_dir,
    get_qdrant_client,
    get_qdrant_vector_store,
    is_index_persisted,
    load_index,
    load_persisted_index,
    read_index_meta,
    write_index_meta,
)
from mindcare.ingestion.pipeline import (
    DEFAULT_INGESTION_CONFIG,
    IngestionConfig,
    get_processed_nodes_path,
    load_processed_nodes,
    run_ingestion,
)

logger = logging.getLogger(__name__)


def _infer_embedding_dim(vector_index: VectorStoreIndex) -> int:
    """Lấy số chiều vector từ SimpleVectorStore sau khi embedding xong."""
    vector_store = vector_index.storage_context.vector_store
    data = getattr(vector_store, "data", None)
    embedding_dict = getattr(data, "embedding_dict", None)
    if isinstance(embedding_dict, dict) and embedding_dict:
        first_vector = next(iter(embedding_dict.values()))
        return len(first_vector)
    return 0


def _qdrant_embedding_dim(client: QdrantClient, collection: str) -> int:
    """Lấy số chiều vector từ cấu hình collection Qdrant."""
    info = client.get_collection(collection_name=collection)
    vectors = info.config.params.vectors
    if vectors is None:
        return 0
    size = getattr(vectors, "size", None)
    if isinstance(size, int):
        return size
    if isinstance(vectors, dict):
        first = next(iter(vectors.values()), None)
        first_size = getattr(first, "size", None)
        if isinstance(first_size, int):
            return first_size
    return 0


def _prepare_qdrant_nodes(nodes: list[TextNode]) -> list[TextNode]:
    """Đổi `node.id_` sang UUID5 tính từ `chunk_id` vì Qdrant chỉ nhận UUID hoặc số nguyên."""
    prepared: list[TextNode] = []
    for node in nodes:
        chunk_id = str(node.metadata.get("chunk_id") or node.node_id)
        metadata = dict(node.metadata)
        metadata["chunk_id"] = chunk_id
        prepared.append(
            node.model_copy(
                update={
                    "id_": str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id)),
                    "metadata": metadata,
                }
            )
        )
    return prepared


def _collection_exists(client: QdrantClient, collection: str, settings: Settings) -> bool:
    """Kiểm tra collection có tồn tại không và báo lỗi rõ nếu Qdrant chưa chạy."""
    try:
        return client.collection_exists(collection)
    except Exception as exc:
        raise ConfigError(
            f"Không kết nối được Qdrant tại '{settings.qdrant_url}' ({exc}). "
            "Hãy mở Docker Desktop rồi chạy 'make qdrant-up'."
        ) from exc


def build_index(
    ingestion_config_path: str | Path = DEFAULT_INGESTION_CONFIG,
    *,
    index_name: str | None = None,
    embed_model_name: str = DEFAULT_EMBED_MODEL,
    vector_store: VectorStoreKind = "simple",
    rebuild: bool = False,
    ingest_only: bool = False,
    settings: Settings | None = None,
    nodes: list[TextNode] | None = None,
) -> VectorStoreIndex | None:
    """Tách đoạn (nếu cần), tính embedding và nạp vào index lưu đĩa hoặc collection Qdrant."""
    active_settings = settings or get_settings()
    cfg = load_yaml_config(ingestion_config_path, IngestionConfig)
    resolved_index_name = index_name or cfg.name
    persist_dir = get_index_persist_dir(resolved_index_name, settings=active_settings)
    processed_path = get_processed_nodes_path(cfg.name, settings=active_settings)

    if ingest_only:
        run_ingestion(config_path=ingestion_config_path, settings=active_settings)
        return None

    def _load_or_run_nodes() -> list[TextNode]:
        if nodes is not None:
            return nodes
        if not rebuild and processed_path.exists():
            return load_processed_nodes(processed_path)
        return run_ingestion(config_path=ingestion_config_path, settings=active_settings)

    if vector_store == "simple":
        if not rebuild and is_index_persisted(persist_dir):
            meta = read_index_meta(persist_dir)
            if (
                meta is not None
                and meta.processed_sha256 is not None
                and processed_path.exists()
                and file_sha256(processed_path) != meta.processed_sha256
            ):
                raise ConfigError(
                    f"Chunk trong '{processed_path}' đã thay đổi so với index "
                    f"'{resolved_index_name}'. Hãy chạy lại với '--rebuild'."
                )
            return load_persisted_index(
                index_name=resolved_index_name,
                embed_model_name=embed_model_name,
                settings=active_settings,
                expected_ingestion_config=cfg.name,
            )

        active_nodes = _load_or_run_nodes()
        processed_hash = file_sha256(processed_path) if processed_path.exists() else None
        embed_model = get_embed_model(embed_model_name, settings=active_settings)
        logger.info(
            "Đang tính embedding ('%s') và dựng index lưu đĩa '%s' cho %d TextNode...",
            embed_model_name,
            resolved_index_name,
            len(active_nodes),
        )
        embed_start = time.perf_counter()
        storage_context = create_storage_context()
        vector_index = VectorStoreIndex(
            active_nodes,
            storage_context=storage_context,
            embed_model=embed_model,
            show_progress=True,
        )
        embed_elapsed = time.perf_counter() - embed_start
        vector_index.set_index_id(VECTOR_INDEX_ID)

        persist_dir.mkdir(parents=True, exist_ok=True)
        storage_context.persist(persist_dir=str(persist_dir))
        write_index_meta(
            persist_dir,
            embed_model=embed_model_name,
            embedding_dim=_infer_embedding_dim(vector_index),
            ingestion_config=cfg.name,
            num_nodes=len(active_nodes),
            vector_store="simple",
            processed_sha256=processed_hash,
        )
        logger.info(
            "Đã tạo mới index lưu đĩa '%s' (%d nodes, embedding %.2fs) tại '%s'.",
            resolved_index_name,
            len(active_nodes),
            embed_elapsed,
            persist_dir,
        )
        return vector_index

    # Nhánh Qdrant
    client = get_qdrant_client(active_settings)
    exists = _collection_exists(client, resolved_index_name, active_settings)

    if exists and not rebuild:
        meta = read_index_meta(persist_dir)
        if (
            meta is not None
            and meta.processed_sha256 is not None
            and processed_path.exists()
            and file_sha256(processed_path) != meta.processed_sha256
        ):
            raise ConfigError(
                f"Chunk trong '{processed_path}' đã thay đổi so với collection "
                f"'{resolved_index_name}'. Hãy chạy lại với '--rebuild'."
            )
        logger.info(
            "Collection Qdrant '%s' đã sẵn sàng, bỏ qua bước embedding (dùng '--rebuild' nếu muốn dựng lại).",
            resolved_index_name,
        )
        return load_index(
            resolved_index_name,
            embed_model_name,
            vector_store="qdrant",
            expected_ingestion_config=cfg.name,
            settings=active_settings,
        )

    active_nodes = _load_or_run_nodes()
    processed_hash = file_sha256(processed_path) if processed_path.exists() else None
    qdrant_nodes = _prepare_qdrant_nodes(active_nodes)

    # Xóa collection cũ trước rồi mới khởi tạo QdrantVectorStore (store ghi nhớ trạng thái lúc init).
    if exists and rebuild:
        logger.info("Đang xóa collection Qdrant cũ '%s' để dựng lại...", resolved_index_name)
        client.delete_collection(collection_name=resolved_index_name)

    store = get_qdrant_vector_store(resolved_index_name, settings=active_settings)
    embed_model = get_embed_model(embed_model_name, settings=active_settings)
    logger.info(
        "Đang tính embedding ('%s') và nạp %d điểm vào collection Qdrant '%s'...",
        embed_model_name,
        len(qdrant_nodes),
        resolved_index_name,
    )
    embed_start = time.perf_counter()
    storage_context = StorageContext.from_defaults(vector_store=store)
    vector_index = VectorStoreIndex(
        qdrant_nodes,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True,
    )
    embed_elapsed = time.perf_counter() - embed_start

    n_points = count_points(client, resolved_index_name, settings=active_settings)
    if n_points != len(qdrant_nodes):
        raise ConfigError(
            f"Số điểm trong collection '{resolved_index_name}' ({n_points}) không khớp "
            f"số chunk đã nạp ({len(qdrant_nodes)})."
        )

    embedding_dim = _qdrant_embedding_dim(client, resolved_index_name)
    write_index_meta(
        persist_dir,
        embed_model=embed_model_name,
        embedding_dim=embedding_dim,
        ingestion_config=cfg.name,
        num_nodes=len(qdrant_nodes),
        vector_store="qdrant",
        processed_sha256=processed_hash,
    )
    logger.info(
        "Đã nạp collection Qdrant '%s' (%d điểm, dim=%d, embedding %.2fs).",
        resolved_index_name,
        n_points,
        embedding_dim,
        embed_elapsed,
    )
    return vector_index
