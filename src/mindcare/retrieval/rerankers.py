"""Sắp xếp lại ứng viên bằng cross-encoder: chấm từng cặp (câu hỏi, chunk) rồi xếp theo điểm."""

import asyncio
import logging
from collections.abc import Sequence
from functools import lru_cache

from sentence_transformers import CrossEncoder

from mindcare.config import Settings, get_settings
from mindcare.exceptions import RetrievalError
from mindcare.retrieval.base import RerankerParams, RetrievedChunk, Retriever

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str, max_length: int, token: str | None) -> CrossEncoder:
    """Nạp và giữ cross-encoder trong RAM theo `(model_name, max_length, token)`."""
    logger.info("Đang nạp cross-encoder '%s'...", model_name)
    return CrossEncoder(model_name, max_length=max_length, device="cpu", token=token)


class CrossEncoderReranker:
    """Chấm mức liên quan của từng chunk với câu hỏi bằng một cross-encoder chạy trên CPU."""

    def __init__(self, params: RerankerParams, settings: Settings | None = None) -> None:
        active_settings = settings or get_settings()
        self.model_name = params.model
        self._batch_size = params.batch_size
        self._model = _load_cross_encoder(
            params.model, params.max_length, active_settings.optional_hf_token
        )

    def score(self, query: str, chunks: Sequence[RetrievedChunk]) -> list[float]:
        """Điểm của từng chunk theo đúng thứ tự đầu vào; chunk đưa vào nguyên văn, gồm dòng tiêu đề."""
        if not chunks:
            return []
        pairs = [(query, chunk.text) for chunk in chunks]
        scores = self._model.predict(pairs, batch_size=self._batch_size, show_progress_bar=False)
        return [float(value) for value in scores]


class RerankingRetriever:
    """Lấy ứng viên từ bộ truy xuất gốc, chấm lại bằng cross-encoder rồi trả `top_k` chunk.

    Bộ truy xuất gốc quyết định số ứng viên và việc từ chối sớm (`similarity_cutoff`); reranker
    chỉ đổi thứ tự. `score` của chunk trả về là điểm của cross-encoder (cao hơn là liên quan hơn).
    """

    def __init__(self, base: Retriever, reranker: CrossEncoderReranker, *, top_k: int = 3) -> None:
        self._base = base
        self._reranker = reranker
        self._top_k = top_k

    async def aretrieve(self, query: str) -> list[RetrievedChunk]:
        """Truy xuất ứng viên, chấm lại trong luồng riêng để không chặn event loop, xếp theo điểm."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        candidates = await self._base.aretrieve(cleaned_query)
        if not candidates:
            return []
        try:
            scores = await asyncio.to_thread(self._reranker.score, cleaned_query, candidates)
        except Exception as exc:
            raise RetrievalError(
                f"Lỗi khi chấm lại ứng viên bằng '{self._reranker.model_name}': {exc}"
            ) from exc

        # `sorted` giữ thứ tự của bộ truy xuất gốc khi hai chunk cùng điểm.
        ranked = sorted(zip(candidates, scores, strict=True), key=lambda pair: -pair[1])
        return [chunk.model_copy(update={"score": score}) for chunk, score in ranked[: self._top_k]]
