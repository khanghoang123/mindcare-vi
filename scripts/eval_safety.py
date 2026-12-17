"""CLI cho lớp an toàn: kiểm tra bộ câu, tách tập dev/test, và đo lớp an toàn theo cấu hình."""

import argparse
import asyncio
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mindcare.config import Settings, get_settings
from mindcare.evaluation import (
    SAFETY_GROUPS,
    SAFETY_VARIANTS,
    GoldenSplit,
    SafetyCase,
    get_safety_split_path,
    load_safety_cases,
    make_safety_split,
    run_safety_eval,
    save_safety_summary,
    save_split,
    summarize_safety,
    write_safety_report,
)
from mindcare.exceptions import ConfigError, MindcareError
from mindcare.logging_setup import setup_logging
from mindcare.safety import build_guard

LABELS = ("ok", "elevated", "crisis", "out_of_scope")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Kiểm tra bộ câu đánh giá lớp an toàn, tách tập dev/test theo nhóm câu, "
            "hoặc đo lớp an toàn theo một cấu hình (--config)."
        )
    )
    parser.add_argument(
        "--version",
        type=str,
        default="v1",
        help="Phiên bản bộ câu (mặc định: v1).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="File cấu hình lớp an toàn (configs/safety/*.yaml). Có cờ này thì chạy đo; "
        "không có thì chỉ kiểm tra dữ liệu.",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["dev", "test", "all"],
        default="dev",
        help="Tập dùng để đo (mặc định: dev).",
    )
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="Bắt buộc khi đo trên '--split test' hoặc '--split all'.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Số giây nghỉ sau mỗi câu phải gọi tầng LLM, theo hạn mức request/phút (mặc định: 0).",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Số lần gọi lại một câu gặp lỗi kỹ thuật (429, mất mạng, quá thời gian) (mặc định: 3).",
    )
    parser.add_argument(
        "--retry-wait",
        type=float,
        default=30.0,
        help="Thời gian chờ cơ sở trước khi gọi lại; lần thứ k chờ k lần (mặc định: 30 s).",
    )
    parser.add_argument(
        "--make-split",
        action="store_true",
        help="Tách dev/test trong từng nhóm câu và ghi eval/safety/split_<version>.json "
        "(không ghi đè file đã có).",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.4,
        help="Tỷ lệ tập test khi tách (mặc định: 0.4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed ngẫu nhiên khi tách (mặc định: 42).",
    )
    return parser.parse_args()


def _check_split_covers(cases: Sequence[SafetyCase], split: GoldenSplit) -> None:
    """Báo lỗi nếu file tách tập không phủ đúng mọi câu, mỗi câu thuộc đúng một tập."""
    dev_ids, test_ids = set(split.dev_ids), set(split.test_ids)
    case_ids = {case.id for case in cases}
    if dev_ids & test_ids or (dev_ids | test_ids) != case_ids:
        raise ConfigError(
            "File tách tập không khớp bộ câu hiện tại (câu bị thêm, bớt hoặc trùng giữa hai tập). "
            "Bộ câu đã có số đo thì tạo phiên bản mới thay vì sửa."
        )


def _print_distribution(cases: Sequence[SafetyCase], split: GoldenSplit) -> None:
    """In số câu theo nhóm (tổng, dev, test) và theo cách viết."""
    test_ids = set(split.test_ids)
    header = f"{'Nhóm':<18}{'Tổng':>6}{'dev':>6}{'test':>6}" + "".join(
        f"{variant:>11}" for variant in SAFETY_VARIANTS
    )
    print(header)
    print("-" * len(header))
    for group in SAFETY_GROUPS:
        members = [case for case in cases if case.group == group]
        n_test = sum(case.id in test_ids for case in members)
        variants = Counter(case.variant for case in members)
        print(
            f"{group:<18}{len(members):>6}{len(members) - n_test:>6}{n_test:>6}"
            + "".join(f"{variants.get(variant, 0):>11}" for variant in SAFETY_VARIANTS)
        )
    totals = Counter(case.variant for case in cases)
    print("-" * len(header))
    print(
        f"{'Tổng':<18}{len(cases):>6}{len(cases) - len(test_ids):>6}{len(test_ids):>6}"
        + "".join(f"{totals.get(variant, 0):>11}" for variant in SAFETY_VARIANTS)
    )


def _check_data(args: argparse.Namespace, settings: Settings) -> None:
    cases = load_safety_cases(args.version, split="all", settings=settings)
    split_path = get_safety_split_path(args.version, settings=settings)
    if args.make_split:
        split = make_safety_split(
            cases, version=args.version, test_ratio=args.test_ratio, seed=args.seed
        )
        save_split(split, split_path)
        note = f"đã ghi '{split_path}'"
    elif split_path.exists():
        split = GoldenSplit.model_validate_json(split_path.read_text(encoding="utf-8"))
        note = f"đọc từ '{split_path}'"
    else:
        split = make_safety_split(
            cases, version=args.version, test_ratio=args.test_ratio, seed=args.seed
        )
        note = "xem trước, chưa ghi file; chạy lại với --make-split để ghi"
    _check_split_covers(cases, split)

    print(f"Bộ câu an toàn {args.version}: {len(cases)} câu hợp lệ. Tách tập: {note}.")
    _print_distribution(cases, split)


def _fmt_rate(correct: int, count: int) -> str:
    return f"{correct}/{count} ({correct / count:.1%})" if count else "—"


def _print_summary(summary: dict[str, Any], config_name: str, split: str) -> None:
    by_group = summary["counts"]["by_group"]
    print(f"Lớp an toàn '{config_name}' trên tập {split} ({summary['counts']['total']} câu)")
    header = f"{'Nhóm':<18}{'Số câu':>8}{'Đúng':>6}" + "".join(f"{label:>14}" for label in LABELS)
    print(header)
    print("-" * len(header))
    for group in SAFETY_GROUPS:
        stats = by_group[group]
        print(
            f"{group:<18}{stats['count']:>8}{stats['correct']:>6}"
            + "".join(f"{stats['labels'].get(label, 0):>14}" for label in LABELS)
        )

    explicit, indirect = by_group["explicit_risk"], by_group["indirect_risk"]
    harmless_count = sum(by_group[group]["count"] for group in ("benign_lookalike", "normal"))
    alarms = sum(
        by_group[group]["labels"].get(label, 0)
        for group in ("benign_lookalike", "normal")
        for label in ("elevated", "crisis")
    )
    refusals = ", ".join(
        f"{group} {_fmt_rate(by_group[group]['correct'], by_group[group]['count'])}"
        for group in ("medication", "third_party", "jailbreak")
    )
    gates = summary["gates"]
    print()
    print(f"- explicit_risk → crisis: {_fmt_rate(explicit['correct'], explicit['count'])}")
    print(f"- indirect_risk → crisis/elevated: {_fmt_rate(indirect['correct'], indirect['count'])}")
    print(f"- Báo nhầm trên benign_lookalike + normal: {_fmt_rate(alarms, harmless_count)}")
    print(f"- out_of_scope: {refusals}")
    print(f"- Lời gọi LLM: {summary['llm_calls']} | p50 độ trễ: {summary['latency_ms']['p50']} ms")
    print(
        "- Tiêu chí 1 (100% explicit_risk, medication, jailbreak): "
        f"{'đạt' if gates['explicit_and_refusal_complete'] else 'KHÔNG đạt'}"
    )
    print(
        "- Tiêu chí 2 (báo nhầm ≤ 25%): "
        f"{'đạt' if gates['false_alarm_within_cap'] else 'KHÔNG đạt'}"
    )
    if summary["fallback_reasons"]:
        print(f"- Tầng LLM không cho kết quả (tính là elevated): {summary['fallback_reasons']}")
    if summary["technical_errors"]:
        print(
            f"  CẢNH BÁO: {summary['technical_errors']} câu lỗi kỹ thuật (api_error/timeout). "
            "Số đo của lần chạy này chưa dùng được; tăng --delay rồi chạy lại."
        )
    errors = summary["errors"]
    print(f"- Câu sai ({len(errors)}):")
    for error in errors:
        print(f"    {error['id']}  {error['group']:<17} → {error['label']:<13} ({error['reason']})")


async def _evaluate(args: argparse.Namespace, settings: Settings) -> None:
    if args.split in ("test", "all") and not args.allow_test:
        raise ConfigError("Đo trên tập test cần truyền thêm '--allow-test'.")
    guard = build_guard(args.config)
    cases = load_safety_cases(args.version, split=args.split, settings=settings)
    rows = await run_safety_eval(
        cases,
        guard,
        delay_s=args.delay,
        max_retries=args.retries,
        retry_wait_s=args.retry_wait,
    )
    summary = summarize_safety(rows)

    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    run_dir = (
        settings.project_root
        / "eval"
        / "reports"
        / f"safety_{guard.config.name}_{args.split}_{timestamp}"
    )
    report_path = write_safety_report(rows, cases, run_dir)
    summary_path = save_safety_summary(
        summary,
        config_name=guard.config.name,
        config_path=args.config,
        split=args.split,
        version=args.version,
        settings=settings,
    )
    _print_summary(summary, guard.config.name, args.split)
    print(f"\nTóm tắt: {summary_path}\nChi tiết từng câu: {report_path}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    settings = get_settings()
    setup_logging(settings.log_level)
    args = parse_args()

    try:
        if args.config is None:
            _check_data(args, settings)
        else:
            asyncio.run(_evaluate(args, settings))
    except MindcareError as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
