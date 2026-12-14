"""Pipeline nạp và tiền xử lý dữ liệu tài liệu nguồn (Offline Ingestion)."""

from mindcare.ingestion.chunkers import structural_chunker, token_chunker
from mindcare.ingestion.cleaning import WATERMARK_PATTERNS, clean_document, clean_page
from mindcare.ingestion.loaders import Page, find_raw_dsm_file, load_pages
from mindcare.ingestion.pipeline import (
    DEFAULT_INGESTION_CONFIG,
    IngestionConfig,
    get_processed_nodes_path,
    load_cleaned_documents,
    load_cleaned_pages,
    load_processed_nodes,
    run_ingestion,
)
from mindcare.ingestion.structure_parser import (
    ParseReport,
    Section,
    is_toc_page,
    parse_sections,
    parse_sections_with_report,
)
from mindcare.sections import SECTION_TITLES, SectionType

__all__ = [
    "DEFAULT_INGESTION_CONFIG",
    "SECTION_TITLES",
    "WATERMARK_PATTERNS",
    "IngestionConfig",
    "Page",
    "ParseReport",
    "Section",
    "SectionType",
    "clean_document",
    "clean_page",
    "find_raw_dsm_file",
    "get_processed_nodes_path",
    "is_toc_page",
    "load_cleaned_documents",
    "load_cleaned_pages",
    "load_pages",
    "load_processed_nodes",
    "parse_sections",
    "parse_sections_with_report",
    "run_ingestion",
    "structural_chunker",
    "token_chunker",
]
