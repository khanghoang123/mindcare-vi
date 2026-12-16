"""Truy xuất hybrid: trộn kết quả của nhánh dense và nhánh BM25 bằng Reciprocal Rank Fusion."""

import asyncio
from collections.abc import Sequence

from mindcare.retrieval.base import RetrievedChunk, Retriever

# Hạng giả của một mục không có trong danh sách; chỉ dùng để xếp các mục cùng điểm.
_ABSENT_RANK = 1 << 30


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    *,
    k: int = 60,
) -> list[tuple[str, float]]:
    """Trộn các danh sách mã đã xếp hạng theo `điểm(d) = Σ 1 / (k + hạng của d)`, hạng tính từ 1.

    Công thức của Cormack và cộng sự (2009). Hai mục cùng điểm được xếp theo hạng ở danh sách
    đầu, rồi danh sách sau, để kết quả luôn tất định.
    """
    scores: dict[str, float] = {}
    ranks: dict[str, list[int]] = {}
    for list_idx, ranked in enumerate(ranked_lists):
        for rank, item_id in enumerate(ranked, start=1):
            item_ranks = ranks.setdefault(item_id, [_ABSENT_RANK] * len(ranked_lists))
            if item_ranks[list_idx] != _ABSENT_RANK:
                continue  # Lặp lại trong cùng một danh sách: chỉ tính lần xuất hiện đầu.
            item_ranks[list_idx] = rank
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], ranks[item[0]]))


class HybridRetriever:
    """Lấy ứng viên từ nhánh dense và nhánh BM25, trộn bằng RRF rồi trả về `top_k` chunk.

    `score` của chunk trả về là điểm RRF, chỉ phản ánh thứ hạng (khoảng 0.01-0.03 với `k = 60`).
    Khi có `cutoff`, ngưỡng so với cosine cao nhất của nhánh dense: dưới ngưỡng thì trả danh
    sách rỗng để engine từ chối mà không gọi LLM.
    """

    def __init__(
        self,
        dense: Retriever,
        sparse: Retriever,
        *,
        top_k: int = 3,
        rrf_k: int = 60,
        cutoff: float | None = None,
    ) -> None:
        self._dense = dense
        self._sparse = sparse
        self._top_k = top_k
        self._rrf_k = rrf_k
        self._cutoff = cutoff

    async def aretrieve(self, query: str) -> list[RetrievedChunk]:
        """Truy xuất hai nhánh, trộn theo hạng và trả `top_k` chunk có điểm RRF cao nhất."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        dense_hits, sparse_hits = await asyncio.gather(
            self._dense.aretrieve(cleaned_query),
            self._sparse.aretrieve(cleaned_query),
        )
        if self._cutoff is not None and (
            not dense_hits or max(chunk.score for chunk in dense_hits) < self._cutoff
        ):
            return []

        # Chunk có ở cả hai nhánh: giữ bản của nhánh dense (cùng nội dung và metadata).
        chunks_by_id = {chunk.chunk_id: chunk for chunk in sparse_hits}
        chunks_by_id.update({chunk.chunk_id: chunk for chunk in dense_hits})
        fused = reciprocal_rank_fusion(
            [
                [chunk.chunk_id for chunk in dense_hits],
                [chunk.chunk_id for chunk in sparse_hits],
            ],
            k=self._rrf_k,
        )
        return [
            chunks_by_id[chunk_id].model_copy(update={"score": score})
            for chunk_id, score in fused[: self._top_k]
        ]
