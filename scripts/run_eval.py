"""Script chạy đánh giá baseline RAG (Correctness, Faithfulness, Relevancy)."""

import argparse
import asyncio
import json
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mindcare.config import get_settings, load_yaml_config
from mindcare.evaluation import (
    EvalItem,
    agenerate_questions,
    evaluate_answers,
    load_items,
    save_items,
    write_report,
)
from mindcare.exceptions import MindcareError
from mindcare.ingestion.pipeline import (
    IngestionConfig,
    get_processed_nodes_path,
    load_processed_nodes,
)
from mindcare.llm import build_judge_llm
from mindcare.logging_setup import setup_logging
from mindcare.retrieval import DEFAULT_RETRIEVAL_CONFIG, AnswerWithSources, build_engine

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chạy đánh giá baseline RAG với 3 chỉ số và model giám khảo tách biệt."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_RETRIEVAL_CONFIG,
        help="File cấu hình retrieval YAML (mặc định: configs/retrieval/b0_dense_top3.yaml).",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=40,
        help="Số chunk lấy mẫu để sinh câu hỏi nếu chưa có --questions (mặc định: 40).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed ngẫu nhiên khi lấy mẫu chunk (mặc định: 42).",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="File JSONL câu hỏi đã sinh sẵn (nếu truyền sẽ bỏ qua bước sinh câu hỏi).",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Thư mục xuất kết quả (mặc định: eval/reports/<config>_<timestamp>).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Số worker chạy song song khi chấm điểm (mặc định: 1 để tránh lỗi 429).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Độ trễ (giây) giữa các lần gọi API để tránh vượt giới hạn phút (mặc định: 0).",
    )
    return parser.parse_args()


def _load_existing_answers(answers_path: Path) -> dict[str, AnswerWithSources]:
    """Đọc các câu trả lời đã lưu từ lần chạy trước (nếu có) để chạy tiếp không mất dữ liệu."""
    if not answers_path.exists():
        return {}

    existing: dict[str, AnswerWithSources] = {}
    with answers_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw_line = line.strip()
            if not raw_line:
                continue
            record = json.loads(raw_line)
            item_id = record.get("id")
            answer_data = record.get("answer")
            if isinstance(item_id, str) and isinstance(answer_data, dict):
                existing[item_id] = AnswerWithSources.model_validate(answer_data)
    logger.info("Đã nạp lại %d câu trả lời sẵn có từ '%s'.", len(existing), answers_path)
    return existing


def _append_answer(answers_path: Path, item_id: str, answer: AnswerWithSources) -> None:
    """Ghi nối 1 câu trả lời ngay xuống `answers.jsonl` để chống mất tiến độ nếu gặp lỗi 429."""
    answers_path.parent.mkdir(parents=True, exist_ok=True)
    record = {"id": item_id, "answer": answer.model_dump()}
    with answers_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _print_summary(summary: dict[str, Any], run_dir: Path) -> None:
    """In bảng tóm tắt điểm đánh giá và độ trễ ra terminal."""
    metrics = summary["metrics"]
    counts = summary["counts"]
    latency = summary["latency_ms"]

    corr = metrics["correctness"]
    faith = metrics["faithfulness"]
    rel = metrics["relevancy"]

    print("\n" + "=" * 88)
    print(f"KẾT QUẢ ĐÁNH GIÁ BASELINE — Config: {summary['config_name']}")
    print("=" * 88)
    print(f"  Model sinh   : {summary['gen_model']}")
    print(f"  Model chấm   : {summary['judge_model']}")
    print(f"  Git commit   : {summary['git_commit']}")
    print(
        f"  Tổng câu     : {counts['total_items']} "
        f"(từ chối: {counts['refused']}, thiếu điểm score=None: {counts['invalid_score_rows']})"
    )
    print("-" * 88)
    print(
        f"  Correctness  : {corr['mean']} / 5.0 "
        f"(tính trên {corr['scored_count']} câu, loại {corr['invalid_count']})"
    )
    print(
        f"  Faithfulness : {faith['mean']} / 1.0 "
        f"(tính trên {faith['scored_count']} câu, loại {faith['invalid_count']})"
    )
    print(
        f"  Relevancy    : {rel['mean']} / 1.0 "
        f"(tính trên {rel['scored_count']} câu, loại {rel['invalid_count']})"
    )
    print("-" * 88)
    print(
        f"  Độ trễ trả lời: p50 = {latency['p50']} ms | "
        f"p95 = {latency['p95']} ms | mean = {latency['mean']} ms"
    )
    print(f"  Tổng thời gian: {summary['total_runtime_s']}s")
    print(f"  Thư mục xuất  : {run_dir}")
    print("=" * 88)


async def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    settings = get_settings()
    setup_logging(settings.log_level)
    args = parse_args()
    total_start = time.perf_counter()

    try:
        engine = build_engine(config_path=args.config, settings=settings)
        judge_llm = build_judge_llm(settings=settings)
    except MindcareError as exc:
        print(f"Lỗi khởi tạo: {exc}", file=sys.stderr)
        sys.exit(1)

    judge_model_name = str(getattr(judge_llm, "model", None) or judge_llm.metadata.model_name)
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    run_dir = args.run_dir or (
        settings.project_root / "eval" / "reports" / f"{engine.cfg.name}_{timestamp}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    skipped_gen = 0
    questions_path = args.questions or (run_dir / "questions.jsonl")
    try:
        if args.questions is not None:
            items: list[EvalItem] = load_items(args.questions)
        else:
            ingestion_cfg = load_yaml_config(engine.cfg.ingestion_config, IngestionConfig)
            processed_path = get_processed_nodes_path(ingestion_cfg.name, settings=settings)
            nodes = load_processed_nodes(processed_path)
            items, skipped_gen = await agenerate_questions(
                nodes=nodes,
                llm=judge_llm,
                n=args.sample,
                seed=args.seed,
                delay_s=args.delay,
            )
            save_items(items, questions_path)
    except MindcareError as exc:
        print(f"Lỗi chuẩn bị câu hỏi: {exc}", file=sys.stderr)
        sys.exit(1)

    if not items:
        print("Không có câu hỏi nào để đánh giá.", file=sys.stderr)
        sys.exit(1)

    answers_path = run_dir / "answers.jsonl"
    cached_answers = _load_existing_answers(answers_path)
    answers: list[AnswerWithSources] = []

    for idx, item in enumerate(items, start=1):
        if item.id in cached_answers:
            answers.append(cached_answers[item.id])
            continue

        logger.info("Đang trả lời câu %d/%d (%s)...", idx, len(items), item.id)
        try:
            answer = await engine.aanswer(item.question)
        except MindcareError as exc:
            logger.error("Dừng tại câu %s do lỗi: %s", item.id, exc)
            print(
                f"Lỗi ở câu {item.id}: {exc}\n"
                f"Tiến độ đã được lưu tại '{answers_path}'. "
                f"Chạy lại với --run-dir '{run_dir}' --questions '{questions_path}' "
                "để tiếp tục.",
                file=sys.stderr,
            )
            sys.exit(1)

        _append_answer(answers_path, item.id, answer)
        answers.append(answer)
        if args.delay > 0 and idx < len(items):
            await asyncio.sleep(args.delay)

    try:
        rows = await evaluate_answers(
            items=items,
            answers=answers,
            judge_llm=judge_llm,
            workers=args.workers,
        )
    except Exception as exc:
        logger.exception("Lỗi trong bước chấm điểm.")
        print(f"Lỗi khi chấm điểm: {exc}", file=sys.stderr)
        sys.exit(1)

    total_runtime_s = round(time.perf_counter() - total_start, 2)
    meta = {
        "config_name": engine.cfg.name,
        "config_path": str(args.config),
        "gen_model": engine.model_name,
        "judge_model": judge_model_name,
        "seed": args.seed,
        "sample_requested": args.sample,
        "skipped_generation_count": skipped_gen,
        "workers": args.workers,
        "total_runtime_s": total_runtime_s,
    }
    summary = write_report(run_dir=run_dir, rows=rows, meta=meta)
    _print_summary(summary, run_dir)


if __name__ == "__main__":
    asyncio.run(main())
