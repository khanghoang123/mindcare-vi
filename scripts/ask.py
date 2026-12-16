"""CLI hỏi đáp trực tiếp trên chỉ mục DSM-5 kèm bảng đoạn nguồn và độ trễ."""

import argparse
import sys
from pathlib import Path

from mindcare.config import get_settings
from mindcare.exceptions import MindcareError
from mindcare.llm import build_llm
from mindcare.logging_setup import setup_logging
from mindcare.retrieval import (
    DEFAULT_RETRIEVAL_CONFIG,
    AnswerWithSources,
    build_engine,
    format_citation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hỏi đáp trên tài liệu DSM-5 tiếng Việt bằng RAG Engine."
    )
    parser.add_argument(
        "question",
        type=str,
        help="Câu hỏi tiếng Việt cần tra cứu.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_RETRIEVAL_CONFIG,
        help=f"File cấu hình retrieval YAML (mặc định: {DEFAULT_RETRIEVAL_CONFIG.as_posix()}).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Tên profile LLM trong configs/llm/ (vd: groq, gemini). Mặc định đọc từ .env.",
    )
    return parser.parse_args()


def _preview_text(text: str, limit: int = 80) -> str:
    """Thu gọn đoạn văn về một dòng và cắt tối đa `limit` ký tự để in bảng."""
    single_line = " ".join(text.split())
    if len(single_line) <= limit:
        return single_line
    return f"{single_line[: limit - 3]}..."


def _print_result(result: AnswerWithSources, config_path: Path) -> None:
    """In câu trả lời, bảng các đoạn nguồn và thông tin thời gian ra terminal."""
    print("=" * 96)
    print(f"CÂU HỎI : {result.question}")
    print("=" * 96)

    if result.refused:
        print("\n[KHÔNG ĐỦ NGUỒN — KHÔNG GỌI LLM]")
    print("\nTRẢ LỜI:")
    print(result.answer)

    print("\nNGUỒN TRUY XUẤT:")
    if not result.chunks:
        print("  (Không có đoạn nguồn nào đạt ngưỡng)")
    else:
        header = f"  {'#':<2} {'Mã chunk':<18} {'Trang':>5} {'Điểm':>7}  80 ký tự đầu"
        print(header)
        print("  " + "-" * 92)
        for idx, chunk in enumerate(result.chunks, start=1):
            page_str = str(chunk.page) if chunk.page is not None else "-"
            preview = _preview_text(chunk.text, limit=80)
            print(f"  {idx:<2} {chunk.chunk_id:<18} {page_str:>5} {chunk.score:>7.4f}  {preview}")

        print("\nTRÍCH DẪN:")
        for idx, chunk in enumerate(result.chunks, start=1):
            print(f"  [{idx}] {format_citation(chunk)}")

    print("\n" + "-" * 96)
    print(
        f"Config: {config_path} | Model: {result.model} | "
        f"Số nguồn: {len(result.chunks)} | Độ trễ: {result.latency_ms:.1f} ms "
        f"({result.latency_ms / 1000.0:.2f}s)"
    )
    print("-" * 96)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    settings = get_settings()
    setup_logging(settings.log_level)
    args = parse_args()

    try:
        llm = build_llm(profile=args.profile, settings=settings) if args.profile else None
        engine = build_engine(config_path=args.config, settings=settings, llm=llm)
        result = engine.answer(args.question)
    except MindcareError as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        sys.exit(1)

    _print_result(result, args.config)


if __name__ == "__main__":
    main()
