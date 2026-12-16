"""Script chạy tách đoạn Ingestion và dựng VectorStoreIndex (lưu đĩa hoặc Qdrant)."""

import argparse
import logging
import sys
import time
from pathlib import Path

from mindcare.config import get_settings, load_yaml_config
from mindcare.exceptions import MindcareError
from mindcare.indexing.build import build_index
from mindcare.indexing.vector_store import get_index_persist_dir, read_index_meta
from mindcare.ingestion.pipeline import IngestionConfig, get_processed_nodes_path
from mindcare.logging_setup import setup_logging
from mindcare.retrieval import DEFAULT_RETRIEVAL_CONFIG, RetrievalConfig

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tách đoạn văn bản và dựng VectorStoreIndex theo file cấu hình retrieval."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_RETRIEVAL_CONFIG,
        help=f"File cấu hình retrieval YAML (mặc định: {DEFAULT_RETRIEVAL_CONFIG.as_posix()}).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Chạy lại toàn bộ bước tách đoạn và tính lại embedding từ đầu.",
    )
    parser.add_argument(
        "--ingest-only",
        action="store_true",
        help="Chỉ chạy lại bước tách chunk (ghi đè file JSONL), không đụng tới kho vector.",
    )
    return parser.parse_args()


def _count_jsonl_lines(path: Path) -> int:
    """Đếm số dòng không rỗng trong file chunk JSONL."""
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    settings = get_settings()
    setup_logging(settings.log_level)
    args = parse_args()

    try:
        cfg = load_yaml_config(args.config, RetrievalConfig)
        ingestion_cfg = load_yaml_config(cfg.ingestion_config, IngestionConfig)

        started_at = time.perf_counter()
        build_index(
            ingestion_config_path=cfg.ingestion_config,
            index_name=cfg.index_name,
            embed_model_name=cfg.embedding_model,
            vector_store=cfg.vector_store,
            rebuild=args.rebuild,
            ingest_only=args.ingest_only,
            settings=settings,
        )
        elapsed = time.perf_counter() - started_at
    except MindcareError as exc:
        print(f"Lỗi dựng index: {exc}", file=sys.stderr)
        sys.exit(1)

    processed_path = get_processed_nodes_path(ingestion_cfg.name, settings=settings)
    n_chunks = _count_jsonl_lines(processed_path)

    if args.ingest_only:
        logger.info(
            "HOÀN TẤT INGESTION '%s' | Số chunk: %d | Thời gian: %.2fs | File: '%s'",
            ingestion_cfg.name,
            n_chunks,
            elapsed,
            processed_path,
        )
        return

    persist_dir = get_index_persist_dir(cfg.index_name, settings=settings)
    meta = read_index_meta(persist_dir)
    n_points = meta.num_nodes if meta is not None else 0
    dim = meta.embedding_dim if meta is not None else 0
    logger.info(
        "HOÀN TẤT '%s' | Kho: %s (%s) | Chunk: %d | Điểm: %d (dim=%d) | Tổng thời gian: %.2fs",
        cfg.name,
        cfg.vector_store,
        cfg.index_name,
        n_chunks,
        n_points,
        dim,
        elapsed,
    )


if __name__ == "__main__":
    main()
