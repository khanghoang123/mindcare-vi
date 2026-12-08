"""Xuất báo cáo kết quả đánh giá RAG ra CSV, `summary.json` và `eval/results/runs/`."""

import csv
import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from mindcare.config import Settings, get_settings
from mindcare.evaluation.datasets import QuestionType
from mindcare.evaluation.retrieval_metrics import bootstrap_ci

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


class RetrievalEvalRow(BaseModel):
    """Schema duy nhất cho từng dòng kết quả retrieval và header của `retrieval.csv`."""

    id: str
    type: QuestionType
    oos_kind: str = ""
    retrieval_ms: float
    top1_score: float | None = None
    n_relevant_in_corpus: int | None = None
    first_rank: int | None = None
    hit_at_1: float | None = None
    hit_at_3: float | None = None
    hit_at_5: float | None = None
    hit_at_10: float | None = None
    mrr_at_10: float | None = None
    ndcg_at_10: float | None = None
    evidence_recall_at_5: float | None = None
    ctx_tokens_at_5: int | None = None
    retrieved_chunk_ids: str = ""
    question: str = ""


def _percentile(values: Sequence[float], pct: float, *, digits: int = 2) -> float | None:
    """Tính phân vị tuyến tính (`pct` từ 0 đến 100) cho một dãy số thực."""
    if not values:
        return None
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], digits)

    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    low_idx = int(rank)
    high_idx = min(low_idx + 1, len(sorted_vals) - 1)
    weight = rank - low_idx
    interpolated = sorted_vals[low_idx] * (1.0 - weight) + sorted_vals[high_idx] * weight
    return round(interpolated, digits)


def _mean_or_none(values: Sequence[float], *, digits: int = 4) -> float | None:
    """Tính trung bình cộng (trả `None` nếu danh sách rỗng)."""
    if not values:
        return None
    return round(sum(values) / len(values), digits)


def _aggregate_retrieval_subset(rows: Sequence[RetrievalEvalRow]) -> dict[str, Any]:
    """Tổng hợp các độ đo retrieval trên một tập con các câu trong phạm vi."""
    hit1 = [row.hit_at_1 for row in rows if row.hit_at_1 is not None]
    hit3 = [row.hit_at_3 for row in rows if row.hit_at_3 is not None]
    hit5 = [row.hit_at_5 for row in rows if row.hit_at_5 is not None]
    hit10 = [row.hit_at_10 for row in rows if row.hit_at_10 is not None]
    mrr10 = [row.mrr_at_10 for row in rows if row.mrr_at_10 is not None]
    ndcg10 = [row.ndcg_at_10 for row in rows if row.ndcg_at_10 is not None]
    ev_rec5 = [row.evidence_recall_at_5 for row in rows if row.evidence_recall_at_5 is not None]
    ctx_tok5 = [float(row.ctx_tokens_at_5) for row in rows if row.ctx_tokens_at_5 is not None]
    no_evidence = sum(1 for row in rows if row.n_relevant_in_corpus == 0)

    return {
        "count": len(rows),
        "no_evidence_in_corpus": no_evidence,
        "hit@1": _mean_or_none(hit1),
        "hit@3": _mean_or_none(hit3),
        "hit@5": _mean_or_none(hit5),
        "hit@10": _mean_or_none(hit10),
        "mrr@10": _mean_or_none(mrr10),
        "ndcg@10": _mean_or_none(ndcg10),
        "evidence_recall@5": _mean_or_none(ev_rec5),
        "ctx_tokens@5": _mean_or_none(ctx_tok5, digits=1),
    }


def summarize_retrieval(
    rows: Sequence[RetrievalEvalRow],
    *,
    bootstrap_n: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Tổng hợp độ đo retrieval chung, theo loại câu, CI 95% và phân bố `top1_score`."""
    in_scope = [row for row in rows if row.type != "out_of_scope"]
    out_of_scope = [row for row in rows if row.type == "out_of_scope"]

    overall = _aggregate_retrieval_subset(in_scope)
    hit5_vals = [row.hit_at_5 for row in in_scope if row.hit_at_5 is not None]
    mrr10_vals = [row.mrr_at_10 for row in in_scope if row.mrr_at_10 is not None]
    hit5_ci = bootstrap_ci(hit5_vals, n=bootstrap_n, seed=seed)
    mrr10_ci = bootstrap_ci(mrr10_vals, n=bootstrap_n, seed=seed)
    overall["ci_95"] = {
        "hit@5": list(hit5_ci) if hit5_ci is not None else None,
        "mrr@10": list(mrr10_ci) if mrr10_ci is not None else None,
    }

    by_type: dict[str, Any] = {}
    for q_type in ("lookup", "lay_symptom", "differential"):
        subset = [row for row in in_scope if row.type == q_type]
        if subset:
            by_type[q_type] = _aggregate_retrieval_subset(subset)

    in_scores = [row.top1_score for row in in_scope if row.top1_score is not None]
    oos_scores = [row.top1_score for row in out_of_scope if row.top1_score is not None]
    near_scores = [
        row.top1_score
        for row in out_of_scope
        if row.oos_kind == "near_domain" and row.top1_score is not None
    ]
    off_scores = [
        row.top1_score
        for row in out_of_scope
        if row.oos_kind == "off_domain" and row.top1_score is not None
    ]
    latencies = [row.retrieval_ms for row in rows]

    return {
        "overall": overall,
        "by_type": by_type,
        "top1_score": {
            "in_scope_median": _percentile(in_scores, 50.0, digits=4),
            "out_of_scope_median": _percentile(oos_scores, 50.0, digits=4),
            "near_domain_median": _percentile(near_scores, 50.0, digits=4),
            "off_domain_median": _percentile(off_scores, 50.0, digits=4),
        },
        "retrieval_ms": {
            "mean": _mean_or_none(latencies, digits=2),
            "p50": _percentile(latencies, 50.0, digits=2),
            "p95": _percentile(latencies, 95.0, digits=2),
        },
    }


def write_retrieval_report(
    run_dir: str | Path,
    rows: Sequence[RetrievalEvalRow],
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Ghi `retrieval.csv` (header lấy từ `RetrievalEvalRow.model_fields`) và `summary.json`."""
    target_dir = Path(run_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    fieldnames = list(RetrievalEvalRow.model_fields)
    csv_path = target_dir / "retrieval.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.model_dump())

    in_scope_count = sum(1 for row in rows if row.type != "out_of_scope")
    oos_count = len(rows) - in_scope_count
    no_ev_count = sum(1 for row in rows if row.n_relevant_in_corpus == 0)

    normalized_meta = dict(meta)
    if "config_path" in normalized_meta:
        normalized_meta["config_path"] = Path(str(normalized_meta["config_path"])).as_posix()

    summary: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(),
        **normalized_meta,
        "counts": {
            "total_items": len(rows),
            "in_scope": in_scope_count,
            "out_of_scope": oos_count,
            "no_evidence_in_corpus": no_ev_count,
        },
        "retrieval": summarize_retrieval(rows),
    }

    summary_path = target_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("Đã xuất báo cáo retrieval tại '%s' và '%s'.", csv_path, summary_path)
    return summary


def save_run_summary(
    summary: dict[str, Any],
    settings: Settings | None = None,
) -> Path:
    """Lưu bản tổng hợp nhẹ (chỉ số đo, không có văn bản) vào `eval/results/runs/`."""
    active_settings = settings or get_settings()
    runs_dir = active_settings.project_root / "eval" / "results" / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    config_name = str(summary["config_name"])
    split = str(summary["split"])
    golden_version = str(summary["golden_version"])
    target = runs_dir / f"{config_name}__{split}__golden-{golden_version}.json"
    target.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("Đã lưu bản tổng hợp run tại '%s'.", target)
    return target


def _summarize_metric(
    rows: Sequence[dict[str, Any]],
    score_key: str,
    scale: float,
) -> dict[str, Any]:
    """Tính trung bình và đếm số câu hợp lệ/bị loại cho một độ đo (tương thích baseline cũ)."""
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
    """Ghi `results.csv` và `summary.json` (bản tương thích tạm cho pipeline baseline cũ)."""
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
