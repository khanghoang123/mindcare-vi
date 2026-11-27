"""Xuất báo cáo kết quả đánh giá RAG ra `results.csv` và `summary.json`."""

import csv
import json
import logging
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CSV_FIELDNAMES = [
    "id",
    "status",
    "refused",
    "source_chunk_id",
    "source_page",
    "top1_score",
    "latency_ms",
    "correctness_score",
    "correctness_passing",
    "faithfulness_score",
    "faithfulness_passing",
    "relevancy_score",
    "relevancy_passing",
    "question",
    "reference_answer",
    "generated_answer",
    "retrieved_chunk_ids",
    "correctness_feedback",
    "faithfulness_feedback",
    "relevancy_feedback",
]


def _get_git_commit() -> str:
    """Lấy mã commit Git ngắn hiện tại (trả `'unknown'` nếu không chạy được git)."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return completed.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _percentile(values: Sequence[float], pct: float) -> float | None:
    """Tính phân vị tuyến tính (`pct` từ 0 đến 100) cho một dãy số thực."""
    if not values:
        return None
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)

    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    low_idx = int(rank)
    high_idx = min(low_idx + 1, len(sorted_vals) - 1)
    weight = rank - low_idx
    interpolated = sorted_vals[low_idx] * (1.0 - weight) + sorted_vals[high_idx] * weight
    return round(interpolated, 2)


def _summarize_metric(
    rows: Sequence[dict[str, Any]],
    score_key: str,
    scale: float,
) -> dict[str, Any]:
    """Tính trung bình và đếm số câu hợp lệ/bị loại cho một độ đo."""
    non_refused = [row for row in rows if not row.get("refused")]
    valid_scores = [float(row[score_key]) for row in non_refused if row.get(score_key) is not None]
    invalid_count = len(non_refused) - len(valid_scores)
    mean_val = round(sum(valid_scores) / len(valid_scores), 4) if valid_scores else None
    return {
        "mean": mean_val,
        "scale": scale,
        "scored_count": len(valid_scores),
        "invalid_count": invalid_count,
    }


def write_report(
    run_dir: str | Path,
    rows: Sequence[dict[str, Any]],
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Ghi `results.csv` (UTF-8 BOM cho Excel) và `summary.json` vào thư mục `run_dir`."""
    target_dir = Path(run_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    csv_path = target_dir / "results.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    latencies = [float(row["latency_ms"]) for row in rows if row.get("latency_ms") is not None]
    refused_count = sum(1 for row in rows if row.get("refused"))
    invalid_rows_count = sum(1 for row in rows if row.get("status") == "invalid_score")

    summary: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(),
        "git_commit": _get_git_commit(),
        **meta,
        "counts": {
            "total_items": len(rows),
            "refused": refused_count,
            "invalid_score_rows": invalid_rows_count,
        },
        "metrics": {
            "correctness": _summarize_metric(rows, "correctness_score", scale=5.0),
            "faithfulness": _summarize_metric(rows, "faithfulness_score", scale=1.0),
            "relevancy": _summarize_metric(rows, "relevancy_score", scale=1.0),
        },
        "latency_ms": {
            "mean": round(sum(latencies) / len(latencies), 2) if latencies else None,
            "p50": _percentile(latencies, 50.0),
            "p95": _percentile(latencies, 95.0),
        },
    }

    summary_path = target_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("Đã xuất báo cáo đánh giá tại '%s' và '%s'.", csv_path, summary_path)
    return summary
