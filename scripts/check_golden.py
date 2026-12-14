"""CLI kiểm tra Golden Set, tra cứu trích dẫn bằng chứng và tách tập dev/test."""

import argparse
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mindcare.config import get_settings, load_yaml_config
from mindcare.evaluation import (
    GoldenItem,
    LabelsSchema,
    check_chunk_metadata,
    check_evidence_in_nodes,
    find_evidence_matches,
    get_split_path,
    load_golden,
    load_labels,
    make_split,
    save_split,
    tokenize_syllables,
    validate_golden,
)
from mindcare.exceptions import MindcareError
from mindcare.ingestion.loaders import Page
from mindcare.ingestion.pipeline import (
    IngestionConfig,
    get_processed_nodes_path,
    load_cleaned_pages,
    load_processed_nodes,
)
from mindcare.logging_setup import setup_logging
from mindcare.retrieval.base import RetrievalConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kiểm tra tính hợp lệ của Golden Set, tra cứu trích dẫn và tách tập dev/test."
    )
    parser.add_argument(
        "--version",
        type=str,
        default="v1",
        help="Phiên bản Golden Set (mặc định: v1).",
    )
    parser.add_argument(
        "--find",
        type=str,
        default=None,
        help="Tìm cụm từ trong văn bản sạch kèm số trang và ngữ cảnh 60 ký tự hai bên.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="File cấu hình retrieval YAML để kiểm tra trích dẫn có nằm trọn trong ít nhất 1 chunk.",
    )
    parser.add_argument(
        "--check-metadata",
        action="store_true",
        help="Đo độ khớp metadata (`disorder`, `section_type`) của chunk so với nhãn golden.",
    )
    parser.add_argument(
        "--split",
        choices=("dev", "test", "all"),
        default="dev",
        help=(
            "Tập dùng cho `--check-metadata` (mặc định: dev). Chỉnh parser chỉ theo dev; "
            "`all` chỉ chạy một lần cuối Chặng 2 để ghi số vào weekly_log."
        ),
    )
    parser.add_argument(
        "--make-split",
        action="store_true",
        help="Tạo file tách tập dev/test theo rối loạn (chỉ chạy 1 lần, không ghi đè).",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.4,
        help="Tỷ lệ tập test khi chạy --make-split (mặc định: 0.4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed ngẫu nhiên khi chạy --make-split (mặc định: 42).",
    )
    return parser.parse_args()


def _print_stats(
    items: Sequence[GoldenItem],
    labels: LabelsSchema,
    pages: Sequence[Page],
) -> None:
    """In thống kê cơ cấu câu hỏi theo loại, nhóm chương, loại ngoài phạm vi và mức trùng từ."""
    total = len(items)
    type_counts = Counter(item.type for item in items)
    oos_counts = Counter(item.oos_kind for item in items if item.oos_kind is not None)
    disorders = labels.disorder_map()
    groups = labels.group_map()

    group_counts: Counter[str] = Counter()
    for item in items:
        if item.gold_sources:
            disorder = disorders.get(item.gold_sources[0].disorder)
            if disorder is not None:
                group_counts[disorder.group] += 1

    page_token_sets = {page.page_number: set(tokenize_syllables(page.text)) for page in pages}
    overlap_by_type: dict[str, list[float]] = defaultdict(list)
    for item in items:
        if not item.gold_sources:
            continue
        source_tokens: set[str] = set()
        for src in item.gold_sources:
            disorder = disorders.get(src.disorder)
            if disorder is None:
                continue
            for p_num in disorder.pages:
                source_tokens.update(page_token_sets.get(p_num, set()))
        q_tokens = set(tokenize_syllables(item.question))
        if q_tokens and source_tokens:
            overlap_by_type[item.type].append(len(q_tokens & source_tokens) / len(q_tokens))

    print("\n" + "=" * 80)
    print(f"THỐNG KÊ GOLDEN SET (tổng: {total} câu)")
    print("=" * 80)
    print("  Theo loại câu hỏi:")
    for q_type in ("lookup", "lay_symptom", "differential", "out_of_scope"):
        cnt = type_counts.get(q_type, 0)
        pct = (cnt / total * 100.0) if total else 0.0
        overlap_vals = overlap_by_type.get(q_type, [])
        overlap_str = (
            f" | trùng âm tiết TB với trang nguồn: {sum(overlap_vals) / len(overlap_vals):.1%}"
            if overlap_vals
            else ""
        )
        print(f"    - {q_type:<14}: {cnt:>3} ({pct:5.1f}%){overlap_str}")

    if oos_counts:
        print("  Chi tiết out_of_scope:")
        for kind in ("near_domain", "off_domain"):
            print(f"    - {kind:<14}: {oos_counts.get(kind, 0):>3}")

    if group_counts:
        print("  Theo nhóm chương rối loạn:")
        for grp_id, cnt in sorted(group_counts.items()):
            grp_name = groups[grp_id].name if grp_id in groups else "Không rõ"
            print(f"    - Chương {grp_id} ({grp_name}): {cnt}")
    print("=" * 80)


def _print_metadata_report(report: dict[str, Any], split: str) -> None:
    """In tỷ lệ khớp metadata (`disorder`, `section_type`) và danh sách trích dẫn lệch."""
    found = report["found_quotes"]
    total = report["total_quotes"]
    missing = report["missing_quotes"]
    dis_ok = report["disorder_matched"]
    sec_ok = report["section_matched"]

    print("\n" + "=" * 80)
    print(f"ĐỘ KHỚP METADATA CHUNK (split={split})")
    print("=" * 80)
    print(f"  Trích dẫn tìm thấy : {found}/{total} (bị cắt: {missing})")
    print(
        f"  Khớp rối loạn      : {dis_ok}/{found} ({report['disorder_rate']:.1%})  "
        "[mục tiêu >= 98%]"
    )
    print(
        f"  Khớp loại mục      : {sec_ok}/{found} ({report['section_rate']:.1%})  [mục tiêu >= 90%]"
    )

    dis_miss = report["disorder_mismatches"]
    if dis_miss:
        print(f"\n  Lệch rối loạn ({len(dis_miss)}):")
        for row in dis_miss:
            print(
                f"    - [{row['id']}] nhãn={row['expected']} | parser={row['predicted']} "
                f"| chunk={row['chunk_id']} (disorder='{row['disorder']}', sub='{row['subsection']}')"
            )

    sec_miss = report["section_mismatches"]
    if sec_miss:
        print(f"\n  Lệch loại mục ({len(sec_miss)}):")
        for row in sec_miss:
            print(
                f"    - [{row['id']}] nhãn={row['expected']} | parser={row['predicted']} "
                f"| chunk={row['chunk_id']} | '{row['quote']}'"
            )
    print("=" * 80)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    settings = get_settings()
    setup_logging(settings.log_level)
    args = parse_args()

    try:
        pages = load_cleaned_pages(settings=settings)
    except MindcareError as exc:
        print(f"Lỗi nạp dữ liệu sạch: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.find is not None:
        matches = find_evidence_matches(args.find, pages, window=60)
        print(f"Tìm thấy {len(matches)} vị trí khớp cho '{args.find}':")
        for page_num, snippet in matches:
            print(f"  [Trang {page_num}] {snippet}")
        sys.exit(0)

    try:
        labels = load_labels(version=args.version, settings=settings)
        items = load_golden(version=args.version, split="all", settings=settings)
    except MindcareError as exc:
        print(f"Lỗi nạp Golden Set: {exc}", file=sys.stderr)
        sys.exit(1)

    warnings: list[str] = []
    errors = validate_golden(items, labels, pages, warnings=warnings)

    nodes = None
    if args.check_metadata and args.config is None:
        print(
            "Lỗi: cần truyền '--config <file retrieval YAML>' khi bật '--check-metadata'.",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.config is not None:
        try:
            retrieval_cfg = load_yaml_config(args.config, RetrievalConfig)
            ingestion_cfg = load_yaml_config(retrieval_cfg.ingestion_config, IngestionConfig)
            processed_path = get_processed_nodes_path(ingestion_cfg.name, settings=settings)
            nodes = load_processed_nodes(processed_path)
            errors.extend(check_evidence_in_nodes(items, nodes))
        except MindcareError as exc:
            print(f"Lỗi kiểm tra chunk theo config '{args.config}': {exc}", file=sys.stderr)
            sys.exit(1)

    _print_stats(items, labels, pages)

    if args.check_metadata and nodes is not None:
        try:
            meta_items = (
                items
                if args.split == "all"
                else load_golden(version=args.version, split=args.split, settings=settings)
            )
        except MindcareError as exc:
            print(f"Lỗi nạp tập '{args.split}': {exc}", file=sys.stderr)
            sys.exit(1)
        meta_report = check_chunk_metadata(meta_items, nodes, labels)
        _print_metadata_report(meta_report, split=args.split)

    if warnings:
        print(f"\nCẢNH BÁO ({len(warnings)}):")
        for msg in warnings:
            print(f"  [WARN] {msg}")

    if errors:
        print(f"\nLỖI ({len(errors)}):", file=sys.stderr)
        for msg in errors:
            print(f"  [ERROR] {msg}", file=sys.stderr)
        sys.exit(1)

    print("\n[OK] Golden Set hợp lệ (0 lỗi).")

    if args.make_split:
        split_path = get_split_path(args.version, settings=settings)
        try:
            split = make_split(
                items,
                version=args.version,
                test_ratio=args.test_ratio,
                seed=args.seed,
            )
            save_split(split, split_path)
        except MindcareError as exc:
            print(f"Lỗi tách tập dev/test: {exc}", file=sys.stderr)
            sys.exit(1)

        test_set = set(split.test_ids)
        print(
            f"[OK] Đã lưu tách tập tại '{split_path}' "
            f"(dev={len(split.dev_ids)}, test={len(split.test_ids)}, seed={split.seed})."
        )
        print("  Tỷ lệ test theo từng loại câu:")
        for q_type in ("lookup", "lay_symptom", "differential", "out_of_scope"):
            type_items = [item for item in items if item.type == q_type]
            if not type_items:
                continue
            in_test = sum(1 for item in type_items if item.id in test_set)
            ratio = in_test / len(type_items)
            print(f"    - {q_type:<14}: {in_test}/{len(type_items)} ({ratio:.1%})")


if __name__ == "__main__":
    main()
