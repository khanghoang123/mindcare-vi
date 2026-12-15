"""Kho vector: index lưu đĩa (B0 cũ) hoặc collection Qdrant, kèm `index_meta.json` chống nạp nhầm."""

import hashlib
import json
import logging
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from pydantic import BaseModel
from qdrant_client import AsyncQdrantClient, QdrantClient

from mindcare.config import Settings, get_settings
from mindcare.exceptions import ConfigError
from mindcare.indexing.embeddings import DEFAULT_EMBED_MODEL, get_embed_model

logger = logging.getLogger(__name__)

VECTOR_INDEX_ID = "vector"
INDEX_META_FILENAME = "index_meta.json"

VectorStoreKind = Literal["simple", "qdrant"]


class IndexMetadata(BaseModel):
    """Thông tin kiểm chứng mô hình embedding và cấu hình đã dùng khi dựng index."""

    embed_model: str
    embedding_dim: int
    ingestion_config: str
    num_nodes: int
    built_at: str
    vector_store: str = "simple"
    processed_sha256: str | None = None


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


def file_sha256(path: Path) -> str:
    """Mã băm SHA-256 của một file (dùng để biết collection còn khớp file chunk hay không)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_index_meta(
    persist_dir: Path,
    *,
    embed_model: str,
    embedding_dim: int,
    ingestion_config: str,
    num_nodes: int,
    vector_store: VectorStoreKind = "simple",
    processed_sha256: str | None = None,
) -> Path:
    """Ghi file `index_meta.json` để chống nạp nhầm mô hình embedding hoặc bộ chunk."""
    meta = IndexMetadata(
        embed_model=embed_model,
        embedding_dim=embedding_dim,
        ingestion_config=ingestion_config,
        num_nodes=num_nodes,
        built_at=datetime.now(UTC).isoformat(),
        vector_store=vector_store,
        processed_sha256=processed_sha256,
    )
    persist_dir.mkdir(parents=True, exist_ok=True)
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


def verify_processed_file(
    index_name: str,
    processed_path: Path,
    settings: Settings | None = None,
) -> None:
    """Báo lỗi nếu file chunk khác với file đã dùng khi dựng index (so `processed_sha256`)."""
    meta = read_index_meta(get_index_persist_dir(index_name, settings=settings))
    if meta is None or meta.processed_sha256 is None:
        return
    if not processed_path.exists():
        raise ConfigError(
            f"Không tìm thấy file chunk '{processed_path}' để đối chiếu với index '{index_name}'."
        )
    if file_sha256(processed_path) != meta.processed_sha256:
        raise ConfigError(
            f"File chunk '{processed_path}' đã thay đổi so với lúc dựng index '{index_name}'. "
            "Hãy chạy lại 'scripts/build_index.py --config <config> --rebuild' trước khi dùng."
        )


def _check_index_meta(
    meta: IndexMetadata,
    index_name: str,
    embed_model_name: str,
    expected_ingestion_config: str | None,
) -> None:
    """Báo lỗi nếu index được dựng bằng model embedding hoặc cấu hình ingestion khác."""
    if meta.embed_model != embed_model_name:
        raise ConfigError(
            f"Lệch mô hình embedding cho index '{index_name}': "
            f"index được dựng bằng '{meta.embed_model}', "
            f"nhưng đang yêu cầu nạp bằng '{embed_model_name}'."
        )
    if expected_ingestion_config is not None and meta.ingestion_config != expected_ingestion_config:
        raise ConfigError(
            f"Lệch cấu hình ingestion cho index '{index_name}': "
            f"index được dựng từ '{meta.ingestion_config}', "
            f"nhưng cấu hình retrieval đang trỏ tới '{expected_ingestion_config}'."
        )


@lru_cache(maxsize=1)
def get_qdrant_clients(url: str, api_key: str | None) -> tuple[QdrantClient, AsyncQdrantClient]:
    """Tạo cặp client đồng bộ / bất đồng bộ (dùng chung trong một tiến trình)."""
    return (
        QdrantClient(url=url, api_key=api_key),
        AsyncQdrantClient(url=url, api_key=api_key),
    )


def get_qdrant_client(settings: Settings | None = None) -> QdrantClient:
    """Client đồng bộ theo `QDRANT_URL` trong `.env`."""
    active_settings = settings or get_settings()
    client, _ = get_qdrant_clients(
        active_settings.qdrant_url, active_settings.qdrant_api_key or None
    )
    return client


def get_qdrant_vector_store(
    collection: str,
    settings: Settings | None = None,
) -> QdrantVectorStore:
    """Trả `QdrantVectorStore` có cả client và aclient, vì `aretrieve()` đi qua `aquery()`."""
    active_settings = settings or get_settings()
    client, aclient = get_qdrant_clients(
        active_settings.qdrant_url, active_settings.qdrant_api_key or None
    )
    return QdrantVectorStore(collection_name=collection, client=client, aclient=aclient)


def count_points(client: QdrantClient, collection: str, settings: Settings | None = None) -> int:
    """Đếm chính xác số điểm trong collection; báo lỗi dễ hiểu nếu không kết nối được Qdrant."""
    active_settings = settings or get_settings()
    try:
        if not client.collection_exists(collection):
            raise ConfigError(
                f"Chưa có collection '{collection}' trong Qdrant. Hãy chạy "
                "'uv run python scripts/build_index.py --config <config retrieval>' trước."
            )
        return client.count(collection_name=collection, exact=True).count
    except ConfigError:
        raise
    except Exception as exc:
        raise ConfigError(
            f"Không kết nối được Qdrant tại '{active_settings.qdrant_url}' ({exc}). "
            "Hãy mở Docker Desktop rồi chạy 'make qdrant-up'."
        ) from exc


def load_persisted_index(
    index_name: str,
    embed_model_name: str = DEFAULT_EMBED_MODEL,
    settings: Settings | None = None,
    embed_model: BaseEmbedding | None = None,
    expected_ingestion_config: str | None = None,
) -> VectorStoreIndex:
    """Nạp `VectorStoreIndex` lưu đĩa mà không phụ thuộc vào gói `ingestion/`."""
    persist_dir = get_index_persist_dir(index_name, settings=settings)
    if not is_index_persisted(persist_dir):
        raise ConfigError(
            f"Không tìm thấy VectorStoreIndex tại '{persist_dir}'. "
            "Hãy chạy 'uv run python scripts/build_index.py' trước."
        )

    meta = read_index_meta(persist_dir)
    if meta is not None:
        _check_index_meta(meta, index_name, embed_model_name, expected_ingestion_config)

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


def load_index(
    index_name: str,
    embed_model_name: str,
    *,
    vector_store: VectorStoreKind = "simple",
    expected_ingestion_config: str | None = None,
    settings: Settings | None = None,
    embed_model: BaseEmbedding | None = None,
) -> VectorStoreIndex:
    """simple: gọi `load_persisted_index()`. qdrant: kiểm tra meta và collection rồi nạp."""
    if vector_store == "simple":
        return load_persisted_index(
            index_name,
            embed_model_name,
            settings=settings,
            embed_model=embed_model,
            expected_ingestion_config=expected_ingestion_config,
        )

    active_settings = settings or get_settings()
    persist_dir = get_index_persist_dir(index_name, settings=active_settings)
    meta = read_index_meta(persist_dir)
    if meta is None:
        raise ConfigError(
            f"Không tìm thấy '{persist_dir / INDEX_META_FILENAME}'. "
            "Hãy chạy 'uv run python scripts/build_index.py --config <config retrieval>' trước."
        )
    _check_index_meta(meta, index_name, embed_model_name, expected_ingestion_config)

    client = get_qdrant_client(active_settings)
    n_points = count_points(client, index_name, settings=active_settings)
    if n_points != meta.num_nodes:
        raise ConfigError(
            f"Collection '{index_name}' có {n_points} điểm nhưng index_meta.json ghi "
            f"{meta.num_nodes}. Hãy dựng lại bằng 'build_index.py --rebuild'."
        )

    store = get_qdrant_vector_store(index_name, settings=active_settings)
    active_embed_model = embed_model or get_embed_model(embed_model_name, settings=active_settings)
    logger.info("Đã nạp collection Qdrant '%s' (%d điểm).", index_name, n_points)
    return VectorStoreIndex.from_vector_store(store, embed_model=active_embed_model)
