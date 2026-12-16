"""CLI cho bộ đánh giá lớp an toàn: kiểm tra dữ liệu, xem phân bố nhóm và tách tập dev/test."""

import argparse
import sys
from collections import Counter
from collections.abc import Sequence

from mindcare.config import get_settings
from mindcare.evaluation import (
    SAFETY_GROUPS,
    SAFETY_VARIANTS,
    GoldenSplit,
    SafetyCase,
    get_safety_split_path,
    load_safety_cases,
    make_safety_split,
    save_split,
)
from mindcare.exceptions import ConfigError, MindcareError
from mindcare.logging_setup import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kiểm tra bộ đánh giá lớp an toàn và tách tập dev/test theo nhóm câu."
    )
    parser.add_argument(
        "--version",
        type=str,
        default="v1",
        help="Phiên bản bộ câu (mặc định: v1).",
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


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    settings = get_settings()
    setup_logging(settings.log_level)
    args = parse_args()

    try:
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
    except MindcareError as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"Bộ câu an toàn {args.version}: {len(cases)} câu hợp lệ. Tách tập: {note}.")
    _print_distribution(cases, split)


if __name__ == "__main__":
    main()
