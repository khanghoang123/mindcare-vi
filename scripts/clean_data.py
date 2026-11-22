"""Script làm sạch dữ liệu DSM-5 thô từ `data/raw/` và lưu vào `data/interim/`."""

import argparse
import json
import logging
import time
from pathlib import Path

from mindcare.config import get_settings
from mindcare.ingestion.cleaning import clean_document
from mindcare.ingestion.loaders import find_raw_dsm_file, load_pages
from mindcare.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Làm sạch dữ liệu DSM-5 thô.")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Đường dẫn file PDF/TXT đầu vào (mặc định tự tìm trong data/raw/).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Đường dẫn file JSONL đầu ra (mặc định data/interim/dsm5_cleaned.jsonl).",
    )
    return parser.parse_args()


def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)
    args = parse_args()

    start_time = time.perf_counter()
    input_path = args.input or find_raw_dsm_file(settings.raw_dir)
    output_jsonl = args.output or (settings.interim_dir / "dsm5_cleaned.jsonl")
    output_txt = output_jsonl.with_suffix(".txt")

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    raw_pages = load_pages(input_path)
    cleaned_pages = clean_document(raw_pages)

    with output_jsonl.open("w", encoding="utf-8") as f_jsonl:
        for page in cleaned_pages:
            f_jsonl.write(json.dumps(page.model_dump(), ensure_ascii=False) + "\n")

    with output_txt.open("w", encoding="utf-8") as f_txt:
        for page in cleaned_pages:
            f_txt.write(f"--- [TRANG {page.page_number}] ---\n{page.text}\n\n")

    elapsed = time.perf_counter() - start_time
    logger.info(
        "Đã ghi %d trang sạch ra '%s' và '%s' trong %.2f giây.",
        len(cleaned_pages),
        output_jsonl,
        output_txt,
        elapsed,
    )


if __name__ == "__main__":
    main()
