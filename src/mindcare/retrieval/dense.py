"""Bộ truy xuất vector đặc (Dense Retriever) cho cấu hình Baseline B0."""

from llama_index.core import VectorStoreIndex
from llama_index.core.schema import MetadataMode, NodeWithScore

from mindcare.exceptions import RetrievalError
from mindcare.retrieval.base import RetrievedChunk


def _parse_page(raw_page: object) -> int | None:
    """Lấy số trang kiểu int hợp lệ từ metadata."""
    return raw_page if isinstance(raw_page, int) and not isinstance(raw_page, bool) else None


def to_retrieved_chunk(node_with_score: NodeWithScore) -> RetrievedChunk:
    """Chuyển đổi `NodeWithScore` của LlamaIndex sang schema `RetrievedChunk`."""
    node = node_with_score.node
    metadata = node.metadata or {}
    chunk_id = str(metadata.get("chunk_id") or node.node_id)
    page = _parse_page(metadata.get("page"))
    disorder = str(metadata["disorder"]) if metadata.get("disorder") else None
    subsection = str(metadata["subsection"]) if metadata.get("subsection") else None
    section_type = str(metadata["section_type"]) if metadata.get("section_type") else None
    score = float(node_with_score.score) if node_with_score.score is not None else 0.0

    return RetrievedChunk(
        chunk_id=chunk_id,
        text=node.get_content(metadata_mode=MetadataMode.NONE),
        score=score,
        page=page,
        disorder=disorder,
        subsection=subsection,
        section_type=section_type,
    )


class DenseRetriever:
    """Truy xuất top-k đoạn văn bản gần nhất theo vector embedding.

    Khi có `cutoff`, ngưỡng so với cosine top-1 như nhánh dense của `HybridRetriever`: dưới
    ngưỡng thì trả danh sách rỗng để engine từ chối mà không gọi LLM, còn đạt ngưỡng thì giữ
    đủ `top_k` chunk.
    """

    def __init__(
        self,
        index: VectorStoreIndex,
        top_k: int = 3,
        cutoff: float | None = None,
    ) -> None:
        self._retriever = index.as_retriever(similarity_top_k=top_k)
        self._cutoff = cutoff

    async def aretrieve(self, query: str) -> list[RetrievedChunk]:
        """Truy xuất các đoạn liên quan nhất tới `query`; trả rỗng khi top-1 dưới `cutoff`."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        try:
            nodes = await self._retriever.aretrieve(cleaned_query)
        except Exception as exc:
            raise RetrievalError(f"Lỗi khi truy xuất ngữ cảnh từ chỉ mục vector: {exc}") from exc

        chunks = [to_retrieved_chunk(node_with_score) for node_with_score in nodes]
        if self._cutoff is not None and (
            not chunks or max(chunk.score for chunk in chunks) < self._cutoff
        ):
            return []
        return chunks
