"""Quản lý StorageContext, metadata chỉ mục và nạp VectorStoreIndex từ đĩa."""

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.base.embeddings.base import BaseEmbedding
from pydantic import BaseModel

from mindcare.config import Settings, get_settings
from mindcare.exceptions import ConfigError
from mindcare.indexing.embeddings import DEFAULT_EMBED_MODEL, get_embed_model

logger = logging.getLogger(__name__)

VECTOR_INDEX_ID = "vector"
INDEX_META_FILENAME = "index_meta.json"


class IndexMetadata(BaseModel):
    """Thông tin kiểm chứng mô hình embedding và cấu hình đã dùng khi dựng index."""

    embed_model: str
    embedding_dim: int
    ingestion_config: str
    num_nodes: int
    built_at: str


def get_index_persist_dir(
    config_name: str,
    settings: Settings | None = None,
) -> Path:
    """Trả về đường dẫn thư mục lưu index theo tên cấu hình (`data/index_storage/<config_name>`)."""
    active_settings = settings or get_settings()
    return active_settings.index_dir / config_name


def is_index_persisted(persist_dir: Path) -> bool:
    """Kiểm tra thư mục lưu trữ đã có đủ dữ liệu index của LlamaIndex chưa."""
    return (
        persist_dir.exists()
        and (persist_dir / "docstore.json").exists()
        and (persist_dir / "index_store.json").exists()
    )


def create_storage_context(persist_dir: Path | None = None) -> StorageContext:
    """Khởi tạo `StorageContext` mới hoặc nạp từ thư mục đã persist trên đĩa."""
    if persist_dir is not None:
        return StorageContext.from_defaults(persist_dir=str(persist_dir))
    return StorageContext.from_defaults()


def write_index_meta(
    persist_dir: Path,
    *,
    embed_model: str,
    embedding_dim: int,
    ingestion_config: str,
    num_nodes: int,
) -> Path:
    """Ghi file `index_meta.json` để chống nạp nhầm mô hình embedding ở các tuần sau."""
    meta = IndexMetadata(
        embed_model=embed_model,
        embedding_dim=embedding_dim,
        ingestion_config=ingestion_config,
        num_nodes=num_nodes,
        built_at=datetime.now(UTC).isoformat(),
    )
    meta_path = persist_dir / INDEX_META_FILENAME
    meta_path.write_text(
        json.dumps(meta.model_dump(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return meta_path


def read_index_meta(persist_dir: Path) -> IndexMetadata | None:
    """Đọc `index_meta.json` nếu có trong thư mục index."""
    meta_path = persist_dir / INDEX_META_FILENAME
    if not meta_path.exists():
        return None
    return IndexMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))


def load_persisted_index(
    index_name: str,
    embed_model_name: str = DEFAULT_EMBED_MODEL,
    settings: Settings | None = None,
    embed_model: BaseEmbedding | None = None,
    expected_ingestion_config: str | None = None,
) -> VectorStoreIndex:
    """Nạp `VectorStoreIndex` từ đĩa mà không phụ thuộc vào gói `ingestion/`."""
    persist_dir = get_index_persist_dir(index_name, settings=settings)
    if not is_index_persisted(persist_dir):
        raise ConfigError(
            f"Không tìm thấy VectorStoreIndex tại '{persist_dir}'. "
            "Hãy chạy 'uv run python scripts/build_index.py' trước."
        )

    meta = read_index_meta(persist_dir)
    if meta is not None and meta.embed_model != embed_model_name:
        raise ConfigError(
            f"Lệch mô hình embedding cho index '{index_name}': "
            f"index được dựng bằng '{meta.embed_model}', "
            f"nhưng đang yêu cầu nạp bằng '{embed_model_name}'."
        )
    if (
        meta is not None
        and expected_ingestion_config is not None
        and meta.ingestion_config != expected_ingestion_config
    ):
        raise ConfigError(
            f"Lệch cấu hình ingestion cho index '{index_name}': "
            f"index được dựng từ '{meta.ingestion_config}', "
            f"nhưng cấu hình retrieval đang trỏ tới '{expected_ingestion_config}'."
        )

    active_embed_model = embed_model or get_embed_model(embed_model_name, settings=settings)
    logger.info("Đang nạp VectorStoreIndex sẵn có từ '%s'...", persist_dir)
    storage_context = create_storage_context(persist_dir=persist_dir)
    loaded_index = load_index_from_storage(
        storage_context,
        index_id=VECTOR_INDEX_ID,
        embed_model=active_embed_model,
    )
    if not isinstance(loaded_index, VectorStoreIndex):
        raise ConfigError(f"Index nạp từ '{persist_dir}' không phải là VectorStoreIndex.")

    logger.info("Đã nạp thành công VectorStoreIndex '%s'.", index_name)
    return loaded_index
