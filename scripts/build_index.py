"""Script chạy trọn gói từ tách đoạn Ingestion đến tính Embedding và lưu VectorStoreIndex."""

import argparse
import logging
import time
from pathlib import Path

from mindcare.config import get_settings, load_yaml_config
from mindcare.indexing.build import build_index
from mindcare.indexing.vector_store import get_index_persist_dir
from mindcare.ingestion.pipeline import (
    IngestionConfig,
    load_cleaned_documents,
    load_processed_nodes,
    run_ingestion,
)
from mindcare.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tách đoạn văn bản và dựng VectorStoreIndex cho tài liệu DSM-5."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/ingestion/b0_token512.yaml"),
        help="Đường dẫn file cấu hình YAML (mặc định: configs/ingestion/b0_token512.yaml).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Chạy lại toàn bộ bước tách đoạn và tính lại embedding từ đầu.",
    )
    return parser.parse_args()


def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)
    args = parse_args()

    cfg = load_yaml_config(args.config, IngestionConfig)
    documents = load_cleaned_documents(settings=settings)

    ingest_start = time.perf_counter()
    processed_path = settings.processed_dir / f"{cfg.name}.jsonl"
    if args.rebuild or not processed_path.exists():
        nodes = run_ingestion(config_path=args.config, settings=settings)
    else:
        nodes = load_processed_nodes(processed_path)
    ingest_elapsed = time.perf_counter() - ingest_start

    index_start = time.perf_counter()
    build_index(
        config_path=args.config,
        rebuild=args.rebuild,
        settings=settings,
        nodes=nodes,
    )
    index_elapsed = time.perf_counter() - index_start

    persist_dir = get_index_persist_dir(cfg.name, settings=settings)
    logger.info(
        "BÁO CÁO HOÀN TẤT '%s' | Số trang sạch: %d | Số chunk (TextNode): %d | "
        "Thời gian Ingestion: %.2fs | Thời gian Embedding & Indexing: %.2fs | "
        "Lưu tại: '%s'",
        cfg.name,
        len(documents),
        len(nodes),
        ingest_elapsed,
        index_elapsed,
        persist_dir,
    )


if __name__ == "__main__":
    main()
