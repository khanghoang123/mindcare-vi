"""Script chạy trọn gói từ tách đoạn Ingestion đến tính Embedding và lưu VectorStoreIndex."""

import argparse
import logging
import time
from pathlib import Path

from mindcare.config import get_settings, load_yaml_config
from mindcare.indexing.build import build_index
from mindcare.indexing.vector_store import get_index_persist_dir, read_index_meta
from mindcare.ingestion.pipeline import DEFAULT_INGESTION_CONFIG, IngestionConfig
from mindcare.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tách đoạn văn bản và dựng VectorStoreIndex cho tài liệu DSM-5."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_INGESTION_CONFIG,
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
    started_at = time.perf_counter()
    build_index(
        config_path=args.config,
        rebuild=args.rebuild,
        settings=settings,
    )
    elapsed = time.perf_counter() - started_at

    persist_dir = get_index_persist_dir(cfg.name, settings=settings)
    meta = read_index_meta(persist_dir)
    num_nodes = meta.num_nodes if meta is not None else 0
    logger.info(
        "BÁO CÁO HOÀN TẤT '%s' | Số chunk (TextNode): %d | Tổng thời gian: %.2fs | Lưu tại: '%s'",
        cfg.name,
        num_nodes,
        elapsed,
        persist_dir,
    )


if __name__ == "__main__":
    main()
