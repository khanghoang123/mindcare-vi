"""Khởi tạo và cache mô hình Embedding đa ngữ trên Hugging Face (`BAAI/bge-m3`)."""

import logging
from functools import lru_cache

from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from mindcare.config import Settings, get_settings

logger = logging.getLogger(__name__)

DEFAULT_EMBED_MODEL = "BAAI/bge-m3"


@lru_cache(maxsize=2)
def _load_embed_model(model_name: str, token: str | None) -> HuggingFaceEmbedding:
    """Nạp và giữ mô hình trong RAM theo cặp `(model_name, token)`."""
    logger.info("Đang nạp mô hình embedding '%s'...", model_name)
    if token:
        return HuggingFaceEmbedding(model_name=model_name, token=token)
    return HuggingFaceEmbedding(model_name=model_name)


def get_embed_model(
    model_name: str = DEFAULT_EMBED_MODEL,
    settings: Settings | None = None,
) -> HuggingFaceEmbedding:
    """Nạp mô hình HuggingFaceEmbedding, tự truyền `HF_TOKEN` nếu đã cấu hình trong `.env`."""
    active_settings = settings or get_settings()
    raw_token = active_settings.hf_token.strip()
    token = raw_token if raw_token and not raw_token.startswith("your_") else None
    return _load_embed_model(model_name, token)
