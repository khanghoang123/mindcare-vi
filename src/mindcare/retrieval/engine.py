"""RAG Engine tách bạch truy xuất và tổng hợp câu trả lời có trích nguồn."""

import asyncio
import logging
import time
from pathlib import Path

from llama_index.core import PromptTemplate, VectorStoreIndex, get_response_synthesizer
from llama_index.core.llms import LLM
from llama_index.core.response_synthesizers import BaseSynthesizer, ResponseMode
from llama_index.core.schema import NodeWithScore, TextNode

from mindcare.config import Settings, get_settings, load_yaml_config
from mindcare.exceptions import ConfigError, LLMUnavailableError, MindcareError
from mindcare.indexing.vector_store import load_index, verify_processed_file
from mindcare.ingestion.pipeline import (
    IngestionConfig,
    get_processed_nodes_path,
    load_processed_nodes,
)
from mindcare.llm.factory import build_llm
from mindcare.prompts.loader import load_prompt
from mindcare.retrieval.base import AnswerWithSources, RetrievalConfig, RetrievedChunk, Retriever
from mindcare.retrieval.citations import format_citation
from mindcare.retrieval.dense import DenseRetriever
from mindcare.retrieval.hybrid import HybridRetriever
from mindcare.retrieval.rerankers import CrossEncoderReranker, RerankingRetriever
from mindcare.retrieval.sparse import BM25Retriever

logger = logging.getLogger(__name__)

DEFAULT_RETRIEVAL_CONFIG = Path("configs/retrieval/rag_v02_dense.yaml")
# Khóa metadata duy nhất LLM thấy trước mỗi chunk; `qa_answer.v2` dặn chép đúng dòng này.
_SOURCE_LABEL_KEY = "Nguồn"
# Chuỗi LlamaIndex trả về thay cho câu trả lời khi model không sinh nội dung nào.
_EMPTY_RESPONSE_PLACEHOLDER = "Empty Response"


def _chunk_to_node_with_score(chunk: RetrievedChunk) -> NodeWithScore:
    """Chuyển `RetrievedChunk` về `NodeWithScore` để đưa vào ResponseSynthesizer.

    LLM thấy một dòng `Nguồn: <nhãn>` trước nội dung mỗi chunk, cùng nhãn với phần trích dẫn
    in cho người dùng (`format_citation`), thay cho `page`, `disorder`, `section_type` thô.
    """
    node = TextNode(
        id_=chunk.chunk_id,
        text=chunk.text,
        metadata={_SOURCE_LABEL_KEY: format_citation(chunk)},
    )
    return NodeWithScore(node=node, score=chunk.score)


class RagEngine:
    """Bộ máy hỏi đáp RAG: truy xuất trước, từ chối nếu không đủ nguồn, sau đó mới gọi LLM."""

    def __init__(
        self,
        retriever: Retriever,
        synthesizer: BaseSynthesizer,
        cfg: RetrievalConfig,
        model_name: str,
    ) -> None:
        self.retriever = retriever
        self.synthesizer = synthesizer
        self.cfg = cfg
        self.model_name = model_name

    async def aanswer(self, question: str) -> AnswerWithSources:
        """Trả lời câu hỏi bất đồng bộ, kèm danh sách đoạn nguồn và độ trễ (ms)."""
        start = time.perf_counter()
        chunks = await self.retriever.aretrieve(question)

        if not chunks:
            latency_ms = (time.perf_counter() - start) * 1000.0
            logger.info(
                "Không đủ nguồn cho câu hỏi (%.1f ms) -> trả câu từ chối cố định, không gọi LLM.",
                latency_ms,
            )
            return AnswerWithSources(
                question=question,
                answer=self.cfg.refusal_text,
                chunks=[],
                refused=True,
                model=self.model_name,
                latency_ms=latency_ms,
            )

        nodes = [_chunk_to_node_with_score(chunk) for chunk in chunks]
        try:
            response = await self.synthesizer.asynthesize(question, nodes)
        except MindcareError:
            raise
        except Exception as exc:
            raise LLMUnavailableError(
                f"Không thể gọi mô hình LLM '{self.model_name}' để tổng hợp câu trả lời: {exc}"
            ) from exc

        raw_answer = getattr(response, "response", None)
        answer_text = raw_answer.strip() if isinstance(raw_answer, str) else ""
        if not answer_text or answer_text == _EMPTY_RESPONSE_PLACEHOLDER:
            raise LLMUnavailableError(f"Mô hình LLM '{self.model_name}' trả về phản hồi rỗng.")

        latency_ms = (time.perf_counter() - start) * 1000.0
        return AnswerWithSources(
            question=question,
            answer=answer_text,
            chunks=chunks,
            refused=False,
            model=self.model_name,
            latency_ms=latency_ms,
        )

    def answer(self, question: str) -> AnswerWithSources:
        """Bản đồng bộ tiện dùng cho CLI (`scripts/ask.py`)."""
        return asyncio.run(self.aanswer(question))


def needs_dense_index(cfg: RetrievalConfig) -> bool:
    """Chế độ truy xuất có cần nạp index dense (Qdrant/lưu đĩa và model embedding) không."""
    return cfg.retrieval.mode in {"dense", "hybrid"}


def load_index_for_config(cfg: RetrievalConfig, settings: Settings) -> VectorStoreIndex | None:
    """Nạp index dense của cấu hình; trả `None` khi chế độ không cần (ví dụ `bm25`)."""
    if not needs_dense_index(cfg):
        return None
    return load_index(
        cfg.index_name,
        cfg.embedding_model,
        vector_store=cfg.vector_store,
        expected_ingestion_config=Path(cfg.ingestion_config).stem,
        settings=settings,
    )


def load_chunks_for_config(cfg: RetrievalConfig, settings: Settings) -> list[TextNode]:
    """Đọc file chunk của cấu hình, sau khi đối chiếu `processed_sha256` với index đã dựng."""
    ingestion_cfg = load_yaml_config(cfg.ingestion_config, IngestionConfig)
    processed_path = get_processed_nodes_path(ingestion_cfg.name, settings=settings)
    verify_processed_file(cfg.index_name, processed_path, settings=settings)
    return load_processed_nodes(processed_path)


def _build_base_retriever(
    cfg: RetrievalConfig,
    index: VectorStoreIndex | None,
    top_k: int,
    cutoff: float | None,
    settings: Settings,
) -> Retriever:
    """Bộ truy xuất theo `cfg.retrieval.mode` (dense, bm25 hoặc hybrid), chưa có reranker."""
    params = cfg.retrieval

    if params.mode == "bm25":
        if cutoff is not None:
            raise ConfigError(
                f"Cấu hình '{cfg.name}': `similarity_cutoff` là ngưỡng cosine của dense, "
                "không dùng được với điểm BM25."
            )
        return BM25Retriever(
            load_chunks_for_config(cfg, settings),
            tokenizer=params.bm25_tokenizer,
            top_k=top_k,
        )

    if index is None:
        raise ConfigError(f"Cấu hình '{cfg.name}' dùng chế độ {params.mode} nhưng chưa nạp index.")

    if params.mode == "dense":
        return DenseRetriever(index=index, top_k=top_k, cutoff=cutoff)

    if params.mode == "hybrid":
        if top_k > params.candidate_top_k:
            raise ConfigError(
                f"Cấu hình '{cfg.name}': cần {top_k} chunk nhưng mỗi nhánh chỉ lấy "
                f"{params.candidate_top_k} ứng viên (`candidate_top_k`)."
            )
        # Hai nhánh luôn lấy đủ `candidate_top_k`, để top-k sau khi trộn không phụ thuộc `top_k`.
        return HybridRetriever(
            dense=DenseRetriever(index=index, top_k=params.candidate_top_k),
            sparse=BM25Retriever(
                load_chunks_for_config(cfg, settings),
                tokenizer=params.bm25_tokenizer,
                top_k=params.candidate_top_k,
            ),
            top_k=top_k,
            rrf_k=params.rrf_k,
            cutoff=cutoff,
        )

    raise ConfigError(f"Chưa hỗ trợ chế độ truy xuất '{params.mode}'.")


def build_retriever(
    cfg: RetrievalConfig,
    index: VectorStoreIndex | None,
    top_k: int | None = None,
    use_cutoff: bool = True,
    settings: Settings | None = None,
) -> Retriever:
    """Tạo bộ truy xuất theo cấu hình, bọc thêm reranker nếu có `reranker`.

    Eval ghi đè `top_k=10, use_cutoff=False`.
    """
    active_settings = settings or get_settings()
    resolved_top_k = top_k if top_k is not None else cfg.retrieval.similarity_top_k
    cutoff = cfg.retrieval.similarity_cutoff if use_cutoff else None
    if cfg.reranker is None:
        return _build_base_retriever(cfg, index, resolved_top_k, cutoff, active_settings)

    pool_size = cfg.reranker.pool_size
    if resolved_top_k > pool_size:
        raise ConfigError(
            f"Cấu hình '{cfg.name}': cần {resolved_top_k} chunk nhưng reranker chỉ chấm "
            f"{pool_size} ứng viên (`reranker.pool_size`)."
        )
    # Bộ truy xuất gốc luôn trả đủ `pool_size` ứng viên, để thứ tự sau khi chấm lại không
    # phụ thuộc `top_k`.
    base = _build_base_retriever(cfg, index, pool_size, cutoff, active_settings)
    reranker = CrossEncoderReranker(cfg.reranker, settings=active_settings)
    return RerankingRetriever(base, reranker, top_k=resolved_top_k)


def build_engine(
    config_path: str | Path = DEFAULT_RETRIEVAL_CONFIG,
    settings: Settings | None = None,
    llm: LLM | None = None,
    index: VectorStoreIndex | None = None,
) -> RagEngine:
    """Khởi tạo trọn bộ `RagEngine` từ file cấu hình `configs/retrieval/*.yaml`."""
    active_settings = settings or get_settings()
    cfg = load_yaml_config(config_path, RetrievalConfig)

    active_index = index or load_index_for_config(cfg, active_settings)
    active_llm = llm or build_llm(settings=active_settings)
    prompt = load_prompt(cfg.prompt)

    retriever = build_retriever(cfg, active_index, settings=active_settings)
    synthesizer = get_response_synthesizer(
        llm=active_llm,
        response_mode=ResponseMode(cfg.response_mode),
        text_qa_template=PromptTemplate(prompt.template),
    )

    model_name = getattr(active_llm, "model", None) or active_llm.metadata.model_name
    logger.info(
        "Đã khởi tạo RagEngine '%s' (mode='%s', reranker=%s, store='%s', index='%s', top_k=%d, cutoff=%s, prompt='%s', model='%s').",
        cfg.name,
        cfg.retrieval.mode,
        cfg.reranker.model if cfg.reranker else None,
        cfg.vector_store,
        cfg.index_name,
        cfg.retrieval.similarity_top_k,
        cfg.retrieval.similarity_cutoff,
        cfg.prompt,
        model_name,
    )
    return RagEngine(
        retriever=retriever,
        synthesizer=synthesizer,
        cfg=cfg,
        model_name=str(model_name),
    )
