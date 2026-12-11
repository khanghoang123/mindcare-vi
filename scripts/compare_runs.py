"""CLI so sánh theo cặp hai lần chạy retrieval trên tập dev (bootstrap CI 95%)."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from mindcare.evaluation import compare_retrieval_runs, load_retrieval_rows
from mindcare.exceptions import ConfigError, MindcareError

_PCT_METRICS = frozenset({"hit@1", "hit@3", "hit@5", "hit@10", "evidence_recall@5"})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="So sánh theo cặp hai thư mục báo cáo retrieval trên tập dev."
    )
    parser.add_argument(
        "--base",
        type=Path,
        required=True,
        help="Thư mục báo cáo mốc so sánh (chứa summary.json và retrieval.csv).",
    )
    parser.add_argument(
        "--new",
        type=Path,
        required=True,
        help="Thư mục báo cáo cấu hình mới (chứa summary.json và retrieval.csv).",
    )
    parser.add_argument(
        "--bootstrap-n",
        type=int,
        default=1000,
        help="Số lần lấy mẫu bootstrap theo cặp (mặc định: 1000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed ngẫu nhiên cho bootstrap (mặc định: 42).",
    )
    return parser.parse_args()


def _load_run_files(run_dir: Path, label: str) -> tuple[dict[str, Any], list[Any]]:
    """Đọc `summary.json` và `retrieval.csv` từ một thư mục báo cáo."""
    summary_path = run_dir / "summary.json"
    csv_path = run_dir / "retrieval.csv"
    if not summary_path.exists():
        raise ConfigError(f"Không tìm thấy '{summary_path}' cho lần chạy {label}.")
    if not csv_path.exists():
        raise ConfigError(f"Không tìm thấy '{csv_path}' cho lần chạy {label}.")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ConfigError(f"File '{summary_path}' không đúng định dạng JSON object.")
    rows = load_retrieval_rows(csv_path)
    return summary, rows


def _fmt_val(metric: str, value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return "N/A"
    if metric in _PCT_METRICS:
        return f"{value:+.1%}" if signed else f"{value:.1%}"
    if metric == "ctx_tokens@5":
        return f"{value:+.1f}" if signed else f"{value:.1f}"
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def _fmt_ci(metric: str, bounds: list[float] | None) -> str:
    if not bounds or len(bounds) != 2:
        return "N/A"
    lo = _fmt_val(metric, bounds[0], signed=True)
    hi = _fmt_val(metric, bounds[1], signed=True)
    return f"[{lo}, {hi}]"


def _print_comparison(
    base_summary: dict[str, Any],
    new_summary: dict[str, Any],
    result: dict[str, Any],
) -> None:
    counts = result["counts"]
    print("\n" + "=" * 92)
    print("SO SÁNH THEO CẶP (RETRIEVAL — NEW vs BASE)")
    print("=" * 92)
    print(
        f"  Base : {base_summary.get('config_name', '?')} "
        f"(store={base_summary.get('vector_store', 'simple')}, split={base_summary.get('split', '?')})"
    )
    print(
        f"  New  : {new_summary.get('config_name', '?')} "
        f"(store={new_summary.get('vector_store', 'simple')}, split={new_summary.get('split', '?')})"
    )
    print(
        f"  Số câu hỏi : {counts['total']} "
        f"(trong phạm vi: {counts['in_scope']}, ngoài phạm vi: {counts['out_of_scope']})"
    )
    print("-" * 92)
    print(f"  {'Độ đo':<20} {'Base':>10} {'New':>10} {'Δ (New-Base)':>14}  {'95% CI theo cặp':<24}")
    print("  " + "-" * 84)
    for metric_name, stat in result["metrics"].items():
        print(
            f"  {metric_name:<20} "
            f"{_fmt_val(metric_name, stat['base']):>10} "
            f"{_fmt_val(metric_name, stat['new']):>10} "
            f"{_fmt_val(metric_name, stat['delta'], signed=True):>14}  "
            f"{_fmt_ci(metric_name, stat['ci_95']):<24}"
        )

    by_type = result["by_type_hit5"]
    if by_type:
        print("\n  Hit@5 theo loại câu trong phạm vi:")
        print(
            f"    {'Loại câu':<14} {'N':>3}  {'Base':>8}  {'New':>8}  "
            f"{'Δ':>9}  {'95% CI theo cặp':<22}"
        )
        for q_type in ("lookup", "lay_symptom", "differential"):
            stat = by_type.get(q_type)
            if not stat:
                continue
            print(
                f"    {q_type:<14} {stat['count']:>3}  "
                f"{_fmt_val('hit@5', stat['base']):>8}  "
                f"{_fmt_val('hit@5', stat['new']):>8}  "
                f"{_fmt_val('hit@5', stat['delta'], signed=True):>9}  "
                f"{_fmt_ci('hit@5', stat['ci_95']):<22}"
            )

    diff_count = result["diff_top10_count"]
    diff_ids = result["diff_top10_ids"]
    changed = result["hit5_changed"]
    print("\n  Thay đổi từng câu:")
    print(f"    - Khác danh sách top-10 : {diff_count}/{counts['total']} câu")
    if diff_ids:
        print(f"      IDs: {', '.join(diff_ids)}")
    print(
        f"    - Hit@5 đổi 1 -> 0 (mất): {len(changed['lost'])} "
        f"{'(' + ', '.join(changed['lost']) + ')' if changed['lost'] else ''}".rstrip()
    )
    print(
        f"    - Hit@5 đổi 0 -> 1 (đạt): {len(changed['gained'])} "
        f"{'(' + ', '.join(changed['gained']) + ')' if changed['gained'] else ''}".rstrip()
    )
    print("=" * 92)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()

    try:
        base_summary, base_rows = _load_run_files(args.base, "base")
        new_summary, new_rows = _load_run_files(args.new, "new")

        if base_summary.get("split") == "test" or new_summary.get("split") == "test":
            raise ConfigError(
                "Từ chối so sánh trên tập 'test'. Mọi so sánh thí nghiệm chỉ được thực hiện trên tập 'dev'."
            )

        result = compare_retrieval_runs(
            base_rows,
            new_rows,
            bootstrap_n=args.bootstrap_n,
            seed=args.seed,
        )
    except (MindcareError, ValueError) as exc:
        print(f"Lỗi so sánh: {exc}", file=sys.stderr)
        sys.exit(1)

    _print_comparison(base_summary, new_summary, result)


if __name__ == "__main__":
    main()
