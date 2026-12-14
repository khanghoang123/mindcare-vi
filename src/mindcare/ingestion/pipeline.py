"""Ingestion Pipeline: nạp trang sạch, tách chunk (token B0 hoặc cấu trúc E1) và xuất JSONL."""

import json
import logging
from pathlib import Path
from typing import Literal

from llama_index.core.extractors import SummaryExtractor
from llama_index.core.ingestion import IngestionCache, IngestionPipeline
from llama_index.core.schema import Document, MetadataMode, TextNode
from llama_index.core.utils import get_tokenizer
from pydantic import BaseModel, Field

from mindcare.config import Settings, get_settings, load_yaml_config
from mindcare.exceptions import ConfigError
from mindcare.ingestion.chunkers import structural_chunker, token_chunker
from mindcare.ingestion.loaders import Page
from mindcare.ingestion.structure_parser import ParseReport, parse_sections_with_report
from mindcare.llm import build_llm

logger = logging.getLogger(__name__)

DEFAULT_INGESTION_CONFIG = Path("configs/ingestion/b0_token512.yaml")

SUMMARY_EXTRACT_TEMPLATE = (
    "Dưới đây là nội dung của phần:\n"
    "{context_str}\n\n"
    "Hãy tóm tắt các chủ đề và thực thể chính của phần này.\n\n"
    "Tóm tắt: "
)


class IngestionConfig(BaseModel):
    """Cấu hình thí nghiệm tách đoạn văn bản (`configs/ingestion/*.yaml`)."""

    name: str = Field(..., min_length=1)
    chunk_strategy: Literal["token", "structural"] = "token"
    chunk_size: int = Field(default=512, gt=0)
    chunk_overlap: int = Field(default=20, ge=0)
    separator: str = Field(default=" ")
    max_tokens: int = Field(default=512, gt=0)
    min_tokens: int = Field(default=64, ge=0)
    overlap_line_max_tokens: int = Field(default=0, ge=0)
    use_summary_extractor: bool = Field(default=False)


def get_processed_nodes_path(
    config_name: str,
    settings: Settings | None = None,
) -> Path:
    """Trả về đường dẫn file JSONL chứa TextNode đã tách (`data/processed/<config_name>.jsonl`)."""
    active_settings = settings or get_settings()
    return active_settings.processed_dir / f"{config_name}.jsonl"


def load_cleaned_pages(settings: Settings | None = None) -> list[Page]:
    """Đọc các trang đã làm sạch từ `data/interim/dsm5_cleaned.jsonl`."""
    active_settings = settings or get_settings()
    jsonl_path = active_settings.interim_dir / "dsm5_cleaned.jsonl"

    if not jsonl_path.exists():
        raise ConfigError(
            f"Không tìm thấy dữ liệu đã làm sạch tại '{jsonl_path}'. "
            "Hãy chạy 'uv run python scripts/clean_data.py' trước."
        )

    pages: list[Page] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw_line = line.strip()
            if raw_line:
                pages.append(Page.model_validate_json(raw_line))
    logger.info("Đã nạp %d trang sạch từ '%s'.", len(pages), jsonl_path)
    return pages


def load_cleaned_documents(settings: Settings | None = None) -> list[Document]:
    """Chuyển các trang đã làm sạch thành danh sách `Document`, mỗi trang một `Document`."""
    return [
        Document(
            text=page.text,
            doc_id=f"dsm5_page_{page.page_number}",
            metadata={"page": page.page_number},
        )
        for page in load_cleaned_pages(settings)
    ]


def _load_or_create_cache(cache_path: Path) -> IngestionCache:
    """Nạp `IngestionCache` nếu đã tồn tại trên đĩa, ngược lại tạo mới."""
    if not cache_path.exists():
        logger.info("Chưa có file cache tại '%s', khởi tạo cache mới.", cache_path)
        return IngestionCache()

    try:
        cache = IngestionCache.from_persist_path(str(cache_path))
        logger.info("Đã nạp IngestionCache từ '%s'.", cache_path)
        return cache
    except FileNotFoundError:
        logger.info("Không tìm thấy cache tại '%s', khởi tạo cache mới.", cache_path)
        return IngestionCache()


def _percentile(sorted_vals: list[int], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_vals) - 1)
    weight = rank - low
    return sorted_vals[low] * (1.0 - weight) + sorted_vals[high] * weight


def _log_structural_stats(cfg: IngestionConfig, report: ParseReport, nodes: list[TextNode]) -> None:
    """In thống kê parser cấu trúc, đối chiếu mục lục và phân bố token của chunk E1."""
    tokenizer = get_tokenizer()
    texts = [node.get_content(metadata_mode=MetadataMode.NONE) for node in nodes]
    token_counts = sorted(len(tokenizer(text)) for text in texts)
    median_tok = _percentile(token_counts, 50.0)
    p90_tok = _percentile(token_counts, 90.0)
    max_tok = token_counts[-1] if token_counts else 0
    total_tok = sum(token_counts)
    # Phần nội dung: bỏ dòng tiêu đề đầu chunk, cùng cách đếm với quy tắc gộp `min_tokens`.
    small_body = sum(
        1 for text in texts if len(tokenizer(text.partition("\n")[2])) < cfg.min_tokens
    )

    logger.info(
        "Parser '%s': bỏ %d trang mục lục %s | mục lục=%d, nội dung=%d rối loạn "
        "(thiếu=%s, thừa=%s) | %d khối %s.",
        cfg.name,
        len(report.skipped_pages),
        report.skipped_pages,
        report.toc_heading_count,
        report.num_disorders,
        report.missing_heading_nos,
        report.extra_heading_nos,
        report.num_sections,
        report.sections_by_type,
    )
    logger.info(
        "Chunk '%s': %d chunk (tổng %d token) | trung vị=%.1f, p90=%.1f, max=%d | "
        "chunk có phần nội dung < %d token: %d.",
        cfg.name,
        len(nodes),
        total_tok,
        median_tok,
        p90_tok,
        max_tok,
        cfg.min_tokens,
        small_body,
    )


def _run_structural_ingestion(
    cfg: IngestionConfig,
    settings: Settings,
) -> list[TextNode]:
    """Nhánh E1: tách cấu trúc trực tiếp (không qua IngestionCache để sửa parser ăn ngay)."""
    pages = load_cleaned_pages(settings=settings)
    sections, report = parse_sections_with_report(pages)
    raw_nodes = structural_chunker(
        sections,
        max_tokens=cfg.max_tokens,
        min_tokens=cfg.min_tokens,
        overlap_line_max_tokens=cfg.overlap_line_max_tokens,
    )

    if cfg.use_summary_extractor:
        settings.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = settings.cache_dir / f"{cfg.name}_summary_cache.json"
        cache = _load_or_create_cache(cache_path)
        llm = build_llm(settings=settings)
        pipeline = IngestionPipeline(
            transformations=[
                SummaryExtractor(
                    summaries=["self"],
                    llm=llm,
                    prompt_template=SUMMARY_EXTRACT_TEMPLATE,
                )
            ],
            cache=cache,
        )
        raw_nodes = list(pipeline.run(nodes=raw_nodes))
        if pipeline.cache is not None:
            pipeline.cache.persist(str(cache_path))

    nodes: list[TextNode] = []
    for idx, raw_node in enumerate(raw_nodes, start=1):
        node = (
            raw_node
            if isinstance(raw_node, TextNode)
            else TextNode(text=raw_node.get_content(), metadata=dict(raw_node.metadata))
        )
        chunk_id = f"{cfg.name}_{idx:04d}"
        node.id_ = chunk_id
        node.metadata["config"] = cfg.name
        node.metadata["chunk_id"] = chunk_id
        # Dòng tiêu đề đã nằm trong văn bản; chỉ để lại section_summary (nếu bật) cho embedding.
        node.excluded_embed_metadata_keys = [
            key for key in node.metadata if key != "section_summary"
        ]
        node.excluded_llm_metadata_keys = ["config", "chunk_id"]
        nodes.append(node)

    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    output_path = get_processed_nodes_path(cfg.name, settings=settings)
    with output_path.open("w", encoding="utf-8") as f:
        for node in nodes:
            f.write(json.dumps(node.to_dict(), ensure_ascii=False) + "\n")

    _log_structural_stats(cfg, report, nodes)
    logger.info("Đã ghi %d TextNode cấu trúc -> '%s'.", len(nodes), output_path)
    return nodes


def run_ingestion(
    config_path: str | Path = DEFAULT_INGESTION_CONFIG,
    settings: Settings | None = None,
) -> list[TextNode]:
    """Chạy tách đoạn theo chiến lược `token` (B0) hoặc `structural` (E1) và ghi file JSONL."""
    active_settings = settings or get_settings()
    cfg = load_yaml_config(config_path, IngestionConfig)

    if cfg.chunk_strategy == "structural":
        return _run_structural_ingestion(cfg, active_settings)

    documents = load_cleaned_documents(settings=active_settings)

    transformations = [
        token_chunker(
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            separator=cfg.separator,
        )
    ]
    if cfg.use_summary_extractor:
        llm = build_llm(settings=active_settings)
        transformations.append(
            SummaryExtractor(
                summaries=["self"],
                llm=llm,
                prompt_template=SUMMARY_EXTRACT_TEMPLATE,
            )
        )

    active_settings.cache_dir.mkdir(parents=True, exist_ok=True)
    active_settings.processed_dir.mkdir(parents=True, exist_ok=True)

    cache_path = active_settings.cache_dir / f"{cfg.name}_cache.json"
    cache = _load_or_create_cache(cache_path)

    pipeline = IngestionPipeline(
        transformations=transformations,
        cache=cache,
    )
    raw_nodes = pipeline.run(documents=documents)

    if pipeline.cache is not None:
        pipeline.cache.persist(str(cache_path))
        logger.info("Đã lưu IngestionCache tại '%s'.", cache_path)

    nodes: list[TextNode] = []
    for idx, raw_node in enumerate(raw_nodes, start=1):
        node = (
            raw_node
            if isinstance(raw_node, TextNode)
            else TextNode(text=raw_node.get_content(), metadata=dict(raw_node.metadata))
        )
        chunk_id = f"{cfg.name}_{idx:04d}"
        node.id_ = chunk_id
        node.metadata["config"] = cfg.name
        node.metadata["chunk_id"] = chunk_id
        node.excluded_embed_metadata_keys = ["page", "config", "chunk_id"]
        node.excluded_llm_metadata_keys = ["config", "chunk_id"]
        nodes.append(node)

    output_path = get_processed_nodes_path(cfg.name, settings=active_settings)
    with output_path.open("w", encoding="utf-8") as f:
        for node in nodes:
            f.write(json.dumps(node.to_dict(), ensure_ascii=False) + "\n")

    logger.info(
        "Hoàn tất Ingestion '%s': tạo %d TextNode từ %d trang -> '%s'.",
        cfg.name,
        len(nodes),
        len(documents),
        output_path,
    )
    return nodes


def load_processed_nodes(processed_path: str | Path) -> list[TextNode]:
    """Đọc danh sách `TextNode` đã tách sẵn từ file `data/processed/<config>.jsonl`."""
    path = Path(processed_path)
    if not path.exists():
        raise ConfigError(f"Không tìm thấy file TextNode đã xử lý: {path}")

    nodes: list[TextNode] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw_line = line.strip()
            if raw_line:
                nodes.append(TextNode.from_dict(json.loads(raw_line)))

    logger.info("Đã nạp %d TextNode từ '%s'.", len(nodes), path)
    return nodes
