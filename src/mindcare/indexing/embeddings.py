"""Khởi tạo và cache mô hình Embedding đa ngữ trên Hugging Face (`BAAI/bge-m3`)."""

import logging
from functools import lru_cache

from llama_index.embeddings.huggingface import HuggingFaceEmbedding

logger = logging.getLogger(__name__)

DEFAULT_EMBED_MODEL = "BAAI/bge-m3"


@lru_cache(maxsize=2)
def get_embed_model(model_name: str = DEFAULT_EMBED_MODEL) -> HuggingFaceEmbedding:
    """Nạp mô hình HuggingFaceEmbedding (được cache trong RAM để không nạp lại nhiều lần)."""
    logger.info("Đang nạp mô hình embedding '%s'...", model_name)
    return HuggingFaceEmbedding(model_name=model_name)
