"""Bộ truy xuất vector đặc (Dense Retriever) cho cấu hình Baseline B0."""

from llama_index.core import VectorStoreIndex
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.schema import MetadataMode, NodeWithScore

from mindcare.exceptions import RetrievalError
from mindcare.retrieval.base import RetrievedChunk


def _parse_page(raw_page: object) -> int | None:
    """Chuyển đổi giá trị trang trong metadata sang số nguyên hợp lệ."""
    if isinstance(raw_page, bool):
        return None
    if isinstance(raw_page, int):
        return raw_page
    if isinstance(raw_page, str) and raw_page.strip().isdigit():
        return int(raw_page.strip())
    return None


def _to_retrieved_chunk(node_with_score: NodeWithScore) -> RetrievedChunk:
    """Chuyển đổi `NodeWithScore` của LlamaIndex sang schema `RetrievedChunk`."""
    node = node_with_score.node
    metadata = node.metadata or {}
    chunk_id = str(metadata.get("chunk_id") or node.node_id)
    page = _parse_page(metadata.get("page"))
    disorder = str(metadata["disorder"]) if metadata.get("disorder") else None
    section_type = str(metadata["section_type"]) if metadata.get("section_type") else None
    score = float(node_with_score.score) if node_with_score.score is not None else 0.0

    return RetrievedChunk(
        chunk_id=chunk_id,
        text=node.get_content(metadata_mode=MetadataMode.NONE),
        score=score,
        page=page,
        disorder=disorder,
        section_type=section_type,
    )


class DenseRetriever:
    """Truy xuất top-k đoạn văn bản gần nhất theo vector embedding (kèm lọc cutoff tùy chọn)."""

    def __init__(
        self,
        index: VectorStoreIndex,
        top_k: int = 3,
        cutoff: float | None = None,
    ) -> None:
        self._retriever = index.as_retriever(similarity_top_k=top_k)
        self._postprocessor = (
            SimilarityPostprocessor(similarity_cutoff=cutoff) if cutoff is not None else None
        )

    async def aretrieve(self, query: str) -> list[RetrievedChunk]:
        """Truy xuất các đoạn liên quan nhất tới `query` và lọc theo `cutoff` nếu có."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        try:
            nodes = await self._retriever.aretrieve(cleaned_query)
            if self._postprocessor is not None:
                nodes = self._postprocessor.postprocess_nodes(nodes, query_str=cleaned_query)
        except Exception as exc:
            raise RetrievalError(f"Lỗi khi truy xuất ngữ cảnh từ chỉ mục vector: {exc}") from exc

        return [_to_retrieved_chunk(node_with_score) for node_with_score in nodes]
