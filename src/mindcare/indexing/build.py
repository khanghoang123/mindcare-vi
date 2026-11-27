"""Dựng VectorStoreIndex từ danh sách TextNode, gán index_id='vector' và lưu xuống đĩa."""

import logging
from pathlib import Path

from llama_index.core import VectorStoreIndex
from llama_index.core.schema import TextNode

from mindcare.config import Settings, get_settings, load_yaml_config
from mindcare.indexing.embeddings import DEFAULT_EMBED_MODEL, get_embed_model
from mindcare.indexing.vector_store import (
    VECTOR_INDEX_ID,
    create_storage_context,
    get_index_persist_dir,
    is_index_persisted,
    load_persisted_index,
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
    """Lấy số chiều vector từ kho lưu trữ sau khi embedding xong."""
    vector_store = vector_index.storage_context.vector_store
    data = getattr(vector_store, "data", None)
    embedding_dict = getattr(data, "embedding_dict", None)
    if isinstance(embedding_dict, dict) and embedding_dict:
        first_vector = next(iter(embedding_dict.values()))
        return len(first_vector)
    return 0


def build_index(
    config_path: str | Path = DEFAULT_INGESTION_CONFIG,
    rebuild: bool = False,
    embed_model_name: str = DEFAULT_EMBED_MODEL,
    settings: Settings | None = None,
    nodes: list[TextNode] | None = None,
) -> VectorStoreIndex:
    """Nạp VectorStoreIndex từ đĩa nếu đã có, hoặc tính embedding và tạo mới từ TextNode."""
    active_settings = settings or get_settings()
    cfg = load_yaml_config(config_path, IngestionConfig)
    persist_dir = get_index_persist_dir(cfg.name, settings=active_settings)

    if not rebuild and is_index_persisted(persist_dir):
        return load_persisted_index(
            index_name=cfg.name,
            embed_model_name=embed_model_name,
            settings=active_settings,
        )

    if nodes is None:
        processed_path = get_processed_nodes_path(cfg.name, settings=active_settings)
        if not rebuild and processed_path.exists():
            nodes = load_processed_nodes(processed_path)
        else:
            nodes = run_ingestion(config_path=config_path, settings=active_settings)

    embed_model = get_embed_model(embed_model_name, settings=active_settings)
    logger.info(
        "Đang tính embedding ('%s') và dựng VectorStoreIndex cho %d TextNode...",
        embed_model_name,
        len(nodes),
    )
    storage_context = create_storage_context()
    vector_index = VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True,
    )
    vector_index.set_index_id(VECTOR_INDEX_ID)

    persist_dir.mkdir(parents=True, exist_ok=True)
    storage_context.persist(persist_dir=str(persist_dir))
    write_index_meta(
        persist_dir,
        embed_model=embed_model_name,
        embedding_dim=_infer_embedding_dim(vector_index),
        ingestion_config=cfg.name,
        num_nodes=len(nodes),
    )
    logger.info(
        "Đã tạo mới và lưu VectorStoreIndex (%d nodes) tại '%s'.",
        len(nodes),
        persist_dir,
    )
    return vector_index
