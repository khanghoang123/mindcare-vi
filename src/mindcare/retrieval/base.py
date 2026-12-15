"""Schema cấu hình truy xuất, kết quả trích nguồn và giao diện chung `Retriever`."""

from typing import Literal, Protocol

from pydantic import BaseModel, Field


class RetrieverParams(BaseModel):
    """Tham số bộ truy xuất trong file `configs/retrieval/*.yaml`."""

    # dense: vector trên Qdrant/index lưu đĩa; bm25: từ khóa, dựng trong RAM từ file chunk;
    # hybrid: trộn kết quả dense và bm25 bằng Reciprocal Rank Fusion.
    mode: Literal["dense", "bm25", "hybrid"] = "dense"
    # Số chunk đưa vào LLM (eval ghi đè bằng `eval_k`).
    similarity_top_k: int = Field(default=3, gt=0)
    # Ngưỡng cosine của nhánh dense (hybrid: so với cosine top-1 của nhánh dense); không áp
    # cho điểm BM25 hay điểm RRF.
    similarity_cutoff: float | None = Field(default=None, ge=0.0, le=1.0)
    # Cách tách token cho BM25: theo âm tiết, hoặc theo từ bằng `underthesea`.
    bm25_tokenizer: Literal["syllable", "word"] = "syllable"
    # hybrid: số ứng viên lấy từ mỗi nhánh trước khi trộn, và hằng số `k` của RRF.
    candidate_top_k: int = Field(default=30, gt=0)
    rrf_k: int = Field(default=60, gt=0)


class RetrievalConfig(BaseModel):
    """Cấu hình đầy đủ cho một cấu hình RAG (`configs/retrieval/*.yaml`)."""

    name: str = Field(..., min_length=1)
    index_name: str = Field(..., min_length=1)
    ingestion_config: str = Field(..., min_length=1)
    embedding_model: str = Field(..., min_length=1)
    # simple: index lưu đĩa (B0 cũ); qdrant: index_name là tên collection.
    vector_store: Literal["simple", "qdrant"] = "simple"
    retrieval: RetrieverParams = Field(default_factory=RetrieverParams)
    response_mode: Literal["compact", "refine", "tree_summarize", "simple_summarize"] = "compact"
    prompt: str = Field(..., min_length=1)
    refusal_text: str = Field(
        default="Mình chưa tìm thấy thông tin phù hợp trong tài liệu để trả lời câu này.",
        min_length=1,
    )


class RetrievedChunk(BaseModel):
    """Một đoạn văn bản được truy xuất ra từ kho chỉ mục kèm điểm tương đồng và nguồn."""

    chunk_id: str
    text: str
    score: float
    page: int | None = None
    disorder: str | None = None
    subsection: str | None = None
    section_type: str | None = None


class AnswerWithSources(BaseModel):
    """Kết quả trả lời đầy đủ của RAG Engine (kèm danh sách đoạn nguồn và độ trễ)."""

    question: str
    answer: str
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    refused: bool = False
    model: str
    latency_ms: float = Field(ge=0.0)


class Retriever(Protocol):
    """Giao diện chung cho mọi bộ truy xuất (dense, BM25, hybrid)."""

    async def aretrieve(self, query: str) -> list[RetrievedChunk]:
        """Truy xuất danh sách đoạn văn bản liên quan nhất tới câu hỏi `query`."""
        ...
