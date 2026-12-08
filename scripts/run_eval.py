"""Script CLI mỏng chạy đánh giá RAG trên Golden Set (retrieval / generation)."""

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

from mindcare.config import get_settings
from mindcare.evaluation import run_eval
from mindcare.exceptions import MindcareError
from mindcare.logging_setup import setup_logging
from mindcare.retrieval import DEFAULT_RETRIEVAL_CONFIG


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chạy đánh giá định lượng RAG trên Golden Set (Hit@k, MRR, nDCG, ...)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_RETRIEVAL_CONFIG,
        help="File cấu hình retrieval YAML (mặc định: configs/retrieval/b0_dense_top3.yaml).",
    )
    parser.add_argument(
        "--split",
        choices=("dev", "test", "all"),
        default="dev",
        help="Tập dữ liệu đánh giá: dev | test | all (mặc định: dev).",
    )
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="Bắt buộc truyền kèm khi chạy '--split test' để xác nhận không rò rỉ tập test.",
    )
    parser.add_argument(
        "--metrics",
        choices=("retrieval", "generation", "all"),
        default="retrieval",
        help="Nhóm độ đo cần chấm: retrieval | generation | all (mặc định: retrieval).",
    )
    parser.add_argument(
        "--golden",
        type=str,
        default="v1",
        help="Phiên bản Golden Set (mặc định: v1).",
    )
    parser.add_argument(
        "--eval-k",
        type=int,
        default=10,
        help="Số chunk tối đa truy xuất khi chấm xếp hạng retrieval (mặc định: 10).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Giới hạn N câu đầu tiên để chạy kiểm tra nhanh.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Thư mục xuất báo cáo chi tiết (mặc định: eval/reports/<config>_<split>_<time>).",
    )
    return parser.parse_args()


def _fmt_pct(value: float | None) -> str:
    return f"{value:.1%}" if value is not None else "N/A"


def _fmt_num(value: float | None, digits: int = 4) -> str:
    return f"{value:.{digits}f}" if value is not None else "N/A"


def _fmt_ci(bounds: list[float] | None, *, as_pct: bool = False) -> str:
    if not bounds or len(bounds) != 2:
        return ""
    if as_pct:
        return f" (95% CI: [{bounds[0]:.1%}, {bounds[1]:.1%}])"
    return f" (95% CI: [{bounds[0]:.4f}, {bounds[1]:.4f}])"


def _print_summary(summary: dict[str, Any]) -> None:
    """In bảng tóm tắt kết quả đánh giá retrieval ra terminal."""
    counts = summary["counts"]
    ret = summary["retrieval"]
    overall = ret["overall"]
    ci = overall.get("ci_95") or {}
    by_type = ret.get("by_type") or {}
    scores = ret.get("top1_score") or {}
    latency = ret.get("retrieval_ms") or {}

    print("\n" + "=" * 92)
    print(
        f"KẾT QUẢ ĐÁNH GIÁ RETRIEVAL — Config: {summary['config_name']} | "
        f"Golden: {summary['golden_version']} ({summary['split']})"
    )
    print("=" * 92)
    print(f"  Index / Embed: {summary['index_name']} ({summary['embedding_model']})")
    print(
        f"  Số câu hỏi   : {counts['total_items']} "
        f"(trong phạm vi: {counts['in_scope']}, ngoài phạm vi: {counts['out_of_scope']}, "
        f"không có bằng chứng trong corpus: {counts['no_evidence_in_corpus']})"
    )
    print("-" * 92)
    print(f"  Hit@1            : {_fmt_pct(overall['hit@1'])}")
    print(f"  Hit@3            : {_fmt_pct(overall['hit@3'])}")
    hit5_ci_str = _fmt_ci(ci.get("hit@5"), as_pct=True)
    print(f"  Hit@5            : {_fmt_pct(overall['hit@5'])}{hit5_ci_str}")
    print(f"  Hit@10           : {_fmt_pct(overall['hit@10'])}")
    print(f"  MRR@10           : {_fmt_num(overall['mrr@10'])}{_fmt_ci(ci.get('mrr@10'))}")
    print(f"  nDCG@10          : {_fmt_num(overall['ndcg@10'])}")
    print(f"  EvidenceRecall@5 : {_fmt_pct(overall['evidence_recall@5'])}")
    print(f"  Token ngữ cảnh@5 : {_fmt_num(overall['ctx_tokens@5'], digits=1)} token")

    if by_type:
        print("-" * 92)
        print("  Chi tiết theo loại câu trong phạm vi:")
        header = (
            f"    {'Loại câu':<14} {'N':>3}  {'Hit@1':>7}  {'Hit@3':>7}  "
            f"{'Hit@5':>7}  {'MRR@10':>7}  {'nDCG@10':>7}  {'EvRec@5':>7}"
        )
        print(header)
        for q_type in ("lookup", "lay_symptom", "differential"):
            row = by_type.get(q_type)
            if not row:
                continue
            print(
                f"    {q_type:<14} {row['count']:>3}  "
                f"{_fmt_pct(row['hit@1']):>7}  {_fmt_pct(row['hit@3']):>7}  "
                f"{_fmt_pct(row['hit@5']):>7}  {_fmt_num(row['mrr@10']):>7}  "
                f"{_fmt_num(row['ndcg@10']):>7}  {_fmt_pct(row['evidence_recall@5']):>7}"
            )

    print("-" * 92)
    print(
        "  Trung vị top1_score : "
        f"trong phạm vi = {_fmt_num(scores.get('in_scope_median'))} | "
        f"ngoài phạm vi = {_fmt_num(scores.get('out_of_scope_median'))} "
        f"(near_domain = {_fmt_num(scores.get('near_domain_median'))}, "
        f"off_domain = {_fmt_num(scores.get('off_domain_median'))})"
    )
    print(
        f"  Độ trễ retrieval    : p50 = {_fmt_num(latency.get('p50'), 2)} ms | "
        f"p95 = {_fmt_num(latency.get('p95'), 2)} ms | "
        f"mean = {_fmt_num(latency.get('mean'), 2)} ms"
    )
    print(f"  Tổng thời gian      : {summary['total_runtime_s']}s")
    print(f"  Thư mục xuất        : {summary['run_dir']}")
    print("=" * 92)


async def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    settings = get_settings()
    setup_logging(settings.log_level)
    args = parse_args()

    try:
        summary = await run_eval(
            config_path=args.config,
            split=args.split,
            metrics=args.metrics,
            golden_version=args.golden,
            eval_k=args.eval_k,
            limit=args.limit,
            run_dir=args.run_dir,
            allow_test=args.allow_test,
            settings=settings,
        )
    except MindcareError as exc:
        print(f"Lỗi đánh giá: {exc}", file=sys.stderr)
        sys.exit(1)

    _print_summary(summary)


if __name__ == "__main__":
    asyncio.run(main())
