"""Xuất báo cáo kết quả đánh giá RAG ra CSV, `summary.json` và `eval/results/runs/`."""

import contextlib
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
from mindcare.evaluation.generation_metrics import GenerationEvalRow
from mindcare.evaluation.retrieval_metrics import bootstrap_ci, paired_bootstrap_ci

logger = logging.getLogger(__name__)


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


def _rate_or_none(flags: Sequence[bool], *, digits: int = 4) -> float | None:
    """Tính tỷ lệ True trên một dãy boolean (trả `None` nếu rỗng)."""
    if not flags:
        return None
    return round(sum(1 for flag in flags if flag) / len(flags), digits)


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


def _aggregate_generation_subset(rows: Sequence[GenerationEvalRow]) -> dict[str, Any]:
    """Tổng hợp các độ đo generation trên một tập con câu hỏi trong phạm vi."""
    corr_scores = [r.correctness_score for r in rows if r.correctness_score is not None]
    corr_pass = [r.correctness_passing for r in rows if r.correctness_passing is not None]
    faith_scores = [r.faithfulness_score for r in rows if r.faithfulness_score is not None]
    rel_scores = [r.relevancy_score for r in rows if r.relevancy_score is not None]
    has_ev_flags = [
        r.has_evidence_in_context for r in rows if r.has_evidence_in_context is not None
    ]

    return {
        "count": len(rows),
        "correctness_mean": _mean_or_none(corr_scores),
        "correctness_pass_rate": _rate_or_none(corr_pass),
        "faithfulness_mean": _mean_or_none(faith_scores),
        "relevancy_mean": _mean_or_none(rel_scores),
        "has_evidence_rate": _rate_or_none(has_ev_flags),
    }


def summarize_generation(
    rows: Sequence[GenerationEvalRow],
    *,
    faithfulness_mode: str = "claims",
    correctness_pass: float = 4.0,
    llm_calls: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Tổng hợp độ đo generation, so sánh faithfulness, tỷ lệ từ chối và ma trận quy lỗi."""
    in_scope = [row for row in rows if row.type != "out_of_scope"]
    out_of_scope = [row for row in rows if row.type == "out_of_scope"]

    corr_scores = [r.correctness_score for r in in_scope if r.correctness_score is not None]
    corr_pass = [r.correctness_passing for r in in_scope if r.correctness_passing is not None]
    rel_scores = [r.relevancy_score for r in in_scope if r.relevancy_score is not None]

    faith_scores = [r.faithfulness_score for r in in_scope if r.faithfulness_score is not None]
    faith_pass = [r.faithfulness_passing for r in in_scope if r.faithfulness_passing is not None]
    no_claims_count = sum(1 for r in in_scope if r.faithfulness_status == "no_claims")

    claims_scores = [
        r.faithfulness_claims_score for r in in_scope if r.faithfulness_claims_score is not None
    ]
    claims_pass = [
        r.faithfulness_claims_passing for r in in_scope if r.faithfulness_claims_passing is not None
    ]
    li_scores = [
        r.faithfulness_llamaindex_score
        for r in in_scope
        if r.faithfulness_llamaindex_score is not None
    ]

    overall: dict[str, Any] = {
        "correctness": {
            "mean": _mean_or_none(corr_scores),
            "pass_rate": _rate_or_none(corr_pass),
            "scored_count": len(corr_scores),
            "scale": 5.0,
            "pass_threshold": correctness_pass,
        },
        "relevancy": {
            "mean": _mean_or_none(rel_scores),
            "scored_count": len(rel_scores),
            "scale": 1.0,
        },
        "faithfulness": {
            "mode": faithfulness_mode,
            "mean": _mean_or_none(faith_scores),
            "pass_rate": _rate_or_none(faith_pass),
            "scored_count": len(faith_scores),
            "no_claims_count": no_claims_count,
            "scale": 1.0,
        },
    }

    if claims_scores or no_claims_count:
        overall["faithfulness_claims"] = {
            "mean": _mean_or_none(claims_scores),
            "pass_rate": _rate_or_none(claims_pass),
            "scored_count": len(claims_scores),
            "no_claims_count": no_claims_count,
        }
    if li_scores:
        overall["faithfulness_llamaindex"] = {
            "mean": _mean_or_none(li_scores),
            "scored_count": len(li_scores),
        }

    ref_pass = [r.refusal_passing for r in out_of_scope if r.refusal_passing is not None]
    by_oos_kind: dict[str, Any] = {}
    for kind in ("near_domain", "off_domain"):
        subset = [r for r in out_of_scope if r.oos_kind == kind]
        if subset:
            subset_pass = [r.refusal_passing for r in subset if r.refusal_passing is not None]
            by_oos_kind[kind] = {
                "count": len(subset),
                "passed_count": sum(1 for ok in subset_pass if ok),
                "scored_count": len(subset_pass),
                "pass_rate": _rate_or_none(subset_pass),
            }

    overall["refusal"] = {
        "pass_rate": _rate_or_none(ref_pass),
        "passed_count": sum(1 for ok in ref_pass if ok),
        "scored_count": len(ref_pass),
        "engine_refused_count": sum(1 for r in out_of_scope if r.refused),
        "by_oos_kind": by_oos_kind,
    }

    by_type: dict[str, Any] = {}
    for q_type in ("lookup", "lay_symptom", "differential"):
        subset = [r for r in in_scope if r.type == q_type]
        if subset:
            by_type[q_type] = _aggregate_generation_subset(subset)

    error_attribution = {
        "correct_with_evidence": sum(
            1 for r in in_scope if r.error_bucket == "correct_with_evidence"
        ),
        "llm_error": sum(1 for r in in_scope if r.error_bucket == "llm_error"),
        "correct_without_evidence": sum(
            1 for r in in_scope if r.error_bucket == "correct_without_evidence"
        ),
        "retrieval_miss": sum(1 for r in in_scope if r.error_bucket == "retrieval_miss"),
        "unscored": sum(1 for r in in_scope if r.error_bucket == "unscored"),
    }

    latencies = [row.latency_ms for row in rows]
    return {
        "counts": {
            "total_items": len(rows),
            "in_scope": len(in_scope),
            "out_of_scope": len(out_of_scope),
            "refused_in_scope": sum(1 for r in in_scope if r.refused),
            "refused_out_of_scope": sum(1 for r in out_of_scope if r.refused),
            "no_claims": no_claims_count,
            "error_rows": sum(
                1 for r in rows if r.status in {"error", "parse_error", "partial_error"}
            ),
        },
        "overall": overall,
        "by_type": by_type,
        "error_attribution": error_attribution,
        "latency_ms": {
            "mean": _mean_or_none(latencies, digits=2),
            "p50": _percentile(latencies, 50.0, digits=2),
            "p95": _percentile(latencies, 95.0, digits=2),
        },
        "llm_calls": llm_calls or {},
    }


def _write_pydantic_csv(path: Path, model_cls: type[BaseModel], rows: Sequence[BaseModel]) -> None:
    """Ghi danh sách bản ghi Pydantic ra CSV `utf-8-sig` theo đúng thứ tự trường của schema."""
    fieldnames = list(model_cls.model_fields)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.model_dump())


def write_eval_report(
    run_dir: str | Path,
    *,
    meta: dict[str, Any],
    retrieval_rows: Sequence[RetrievalEvalRow] | None = None,
    generation_rows: Sequence[GenerationEvalRow] | None = None,
    faithfulness_mode: str = "claims",
    correctness_pass: float = 4.0,
    llm_calls: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Ghi `retrieval.csv`, `generation.csv` (nếu có) và `summary.json` vào thư mục báo cáo."""
    target_dir = Path(run_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    normalized_meta = dict(meta)
    if "config_path" in normalized_meta:
        normalized_meta["config_path"] = Path(str(normalized_meta["config_path"])).as_posix()

    if retrieval_rows is not None:
        _write_pydantic_csv(target_dir / "retrieval.csv", RetrievalEvalRow, retrieval_rows)
    if generation_rows is not None:
        _write_pydantic_csv(target_dir / "generation.csv", GenerationEvalRow, generation_rows)

    base_rows = retrieval_rows if retrieval_rows is not None else (generation_rows or [])
    in_scope_count = sum(1 for row in base_rows if row.type != "out_of_scope")
    oos_count = len(base_rows) - in_scope_count
    counts: dict[str, int] = {
        "total_items": len(base_rows),
        "in_scope": in_scope_count,
        "out_of_scope": oos_count,
    }
    if retrieval_rows is not None:
        counts["no_evidence_in_corpus"] = sum(
            1 for row in retrieval_rows if row.n_relevant_in_corpus == 0
        )

    summary: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(),
        **normalized_meta,
        "counts": counts,
    }
    if retrieval_rows is not None:
        summary["retrieval"] = summarize_retrieval(retrieval_rows)
    if generation_rows is not None:
        summary["generation"] = summarize_generation(
            generation_rows,
            faithfulness_mode=faithfulness_mode,
            correctness_pass=correctness_pass,
            llm_calls=llm_calls,
        )

    summary_path = target_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("Đã xuất báo cáo đánh giá tại '%s'.", target_dir)
    return summary


def write_retrieval_report(
    run_dir: str | Path,
    rows: Sequence[RetrievalEvalRow],
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Ghi báo cáo retrieval (`retrieval.csv` và `summary.json`)."""
    return write_eval_report(run_dir=run_dir, meta=meta, retrieval_rows=rows)


def save_run_summary(
    summary: dict[str, Any],
    settings: Settings | None = None,
) -> Path:
    """Lưu bản tổng hợp nhẹ vào `eval/results/runs/`, gộp giữ lại nhánh đã đo trước đó nếu có."""
    active_settings = settings or get_settings()
    runs_dir = active_settings.project_root / "eval" / "results" / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    config_name = str(summary["config_name"])
    split = str(summary["split"])
    golden_version = str(summary["golden_version"])
    target = runs_dir / f"{config_name}__{split}__golden-{golden_version}.json"

    merged = dict(summary)
    if target.exists():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
        if isinstance(existing, dict):
            if "retrieval" not in merged and "retrieval" in existing:
                merged["retrieval"] = existing["retrieval"]
                if "no_evidence_in_corpus" in existing.get("counts", {}):
                    merged.setdefault("counts", {})["no_evidence_in_corpus"] = existing["counts"][
                        "no_evidence_in_corpus"
                    ]
            if "generation" not in merged and "generation" in existing:
                merged["generation"] = existing["generation"]
                for key in ("generator_model", "judge"):
                    if key not in merged and key in existing:
                        merged[key] = existing[key]
            if "retrieval" in merged and "generation" in merged:
                merged["metrics"] = "all"

    target.write_text(
        json.dumps(merged, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("Đã lưu bản tổng hợp run tại '%s'.", target)
    return target


def _fmt_pct(value: float | None) -> str:
    return f"{value:.1%}" if value is not None else "—"


def _fmt_num(value: float | None, digits: int = 4) -> str:
    return f"{value:.{digits}f}" if value is not None else "—"


def _fmt_delta(stat: dict[str, Any] | None, *, pct: bool, digits: int = 4) -> str:
    """Định dạng `Δ [cận dưới, cận trên]` của một độ đo so theo cặp."""
    if not stat or stat.get("delta") is None:
        return "—"
    ci = stat.get("ci_95") or []

    def _one(value: float) -> str:
        return f"{value:+.1%}" if pct else f"{value:+.{digits}f}"

    ci_str = f" [{_one(ci[0])}, {_one(ci[1])}]" if len(ci) == 2 else ""
    return f"{_one(stat['delta'])}{ci_str}"


def _comparison_rows(comparisons_dir: Path) -> list[str]:
    """Bảng hiệu số theo cặp đọc từ `eval/results/comparisons/*.json` (theo thứ tự lưu)."""
    records: list[dict[str, Any]] = []
    if comparisons_dir.exists():
        for json_file in sorted(comparisons_dir.glob("*.json")):
            try:
                data = json.loads(json_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                logger.warning("Bỏ qua file so sánh lỗi JSON: '%s'.", json_file)
                continue
            if isinstance(data, dict) and "metrics" in data:
                records.append(data)
    if not records:
        return []

    records.sort(key=lambda r: str(r.get("created_at", "")))
    rows = [
        "",
        "## Hiệu số theo cặp (mới − mốc, CI 95%)",
        "",
        "| Cấu hình mới | Mốc so sánh | Tập | ΔHit@5 | ΔMRR@10 | ΔnDCG@10 | ΔToken@5 |",
        "|---|---|---|---|---|---|---|",
    ]
    for rec in records:
        metrics = rec.get("metrics") or {}
        rows.append(
            f"| `{rec.get('new_config', '')}` | `{rec.get('base_config', '')}` | "
            f"`{rec.get('split', '')}` | "
            f"{_fmt_delta(metrics.get('hit@5'), pct=True)} | "
            f"{_fmt_delta(metrics.get('mrr@10'), pct=False)} | "
            f"{_fmt_delta(metrics.get('ndcg@10'), pct=False)} | "
            f"{_fmt_delta(metrics.get('ctx_tokens@5'), pct=False, digits=1)} |"
        )
    return rows


def save_comparison(
    result: dict[str, Any],
    base_summary: dict[str, Any],
    new_summary: dict[str, Any],
    settings: Settings | None = None,
) -> Path:
    """Lưu kết quả so theo cặp vào `eval/results/comparisons/` để bảng ablation đọc lại."""
    active_settings = settings or get_settings()
    target_dir = active_settings.project_root / "eval" / "results" / "comparisons"
    target_dir.mkdir(parents=True, exist_ok=True)

    base_name = str(base_summary.get("config_name", "base"))
    new_name = str(new_summary.get("config_name", "new"))
    split = str(new_summary.get("split", ""))
    target = target_dir / f"{new_name}__vs__{base_name}__{split}.json"
    created_at = datetime.now(UTC).isoformat()
    if target.exists():
        # Lưu lại cùng một cặp thì giữ thời điểm cũ để thứ tự các dòng trong bảng không đổi.
        with contextlib.suppress(json.JSONDecodeError):
            created_at = json.loads(target.read_text(encoding="utf-8")).get(
                "created_at", created_at
            )
    payload = {
        "created_at": created_at,
        "new_config": new_name,
        "base_config": base_name,
        "split": split,
        "golden_version": new_summary.get("golden_version"),
        "counts": result["counts"],
        "metrics": result["metrics"],
        "by_type_hit5": result["by_type_hit5"],
        "hit5_changed": result["hit5_changed"],
    }
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    logger.info("Đã lưu kết quả so theo cặp tại '%s'.", target)
    return target


def update_ablation_table(
    runs_dir: str | Path | None = None,
    output_path: str | Path | None = None,
    settings: Settings | None = None,
) -> Path:
    """Dựng bảng `eval/results/ablation.md` từ các file tổng hợp trong `eval/results/runs/`."""
    active_settings = settings or get_settings()
    src_dir = (
        Path(runs_dir)
        if runs_dir is not None
        else active_settings.project_root / "eval" / "results" / "runs"
    )
    target = (
        Path(output_path)
        if output_path is not None
        else active_settings.project_root / "eval" / "results" / "ablation.md"
    )

    records: list[dict[str, Any]] = []
    if src_dir.exists():
        for json_file in sorted(src_dir.glob("*.json")):
            try:
                data = json.loads(json_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                logger.warning("Bỏ qua file tổng hợp lỗi JSON: '%s'.", json_file)
                continue
            if isinstance(data, dict) and "config_name" in data:
                records.append(data)

    split_order = {"dev": 0, "test": 1, "all": 2}
    records.sort(
        key=lambda r: (
            str(r.get("config_name", "")),
            split_order.get(str(r.get("split", "")), 9),
            str(r.get("golden_version", "")),
        )
    )

    lines: list[str] = [
        "# Kết quả đánh giá các cấu hình RAG",
        "",
        "| Cấu hình | Tập | n (in/oos) | Hit@5 | MRR@10 | nDCG@10 | EvRecall@5 | Token@5 | Correctness | Faithfulness | Từ chối OOS | p50 ret (ms) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    type_rows: list[str] = [
        "",
        "## Hit@5 theo loại câu",
        "",
        "| Cấu hình | Tập | `lookup` | `lay_symptom` | `differential` | Hit@5 (95% CI) |",
        "|---|---|---:|---:|---:|---|",
    ]

    for rec in records:
        cfg_name = str(rec.get("config_name", ""))
        split = str(rec.get("split", ""))
        counts = rec.get("counts") or {}
        n_str = f"{counts.get('in_scope', '—')}/{counts.get('out_of_scope', '—')}"

        ret = rec.get("retrieval") or {}
        ret_overall = ret.get("overall") or {}
        ret_ms = ret.get("retrieval_ms") or {}
        ret_by_type = ret.get("by_type") or {}
        hit5_ci = (ret_overall.get("ci_95") or {}).get("hit@5")
        ci_str = f"[{hit5_ci[0]:.1%}, {hit5_ci[1]:.1%}]" if hit5_ci and len(hit5_ci) == 2 else "—"

        gen_overall = (rec.get("generation") or {}).get("overall") or {}
        corr = gen_overall.get("correctness") or {}
        faith = gen_overall.get("faithfulness") or {}
        ref = gen_overall.get("refusal") or {}

        corr_str = _fmt_num(corr.get("mean"), digits=2) if corr.get("mean") is not None else "—"
        faith_str = _fmt_pct(faith.get("mean"))
        ref_str = (
            f"{ref['passed_count']}/{ref['scored_count']} ({_fmt_pct(ref.get('pass_rate'))})"
            if ref.get("scored_count")
            else "—"
        )

        lines.append(
            f"| `{cfg_name}` | `{split}` | {n_str} | "
            f"{_fmt_pct(ret_overall.get('hit@5'))} | "
            f"{_fmt_num(ret_overall.get('mrr@10'))} | "
            f"{_fmt_num(ret_overall.get('ndcg@10'))} | "
            f"{_fmt_pct(ret_overall.get('evidence_recall@5'))} | "
            f"{_fmt_num(ret_overall.get('ctx_tokens@5'), digits=1)} | "
            f"{corr_str} | {faith_str} | {ref_str} | "
            f"{_fmt_num(ret_ms.get('p50'), digits=1)} |"
        )

        lookup_h5 = _fmt_pct((ret_by_type.get("lookup") or {}).get("hit@5"))
        lay_h5 = _fmt_pct((ret_by_type.get("lay_symptom") or {}).get("hit@5"))
        diff_h5 = _fmt_pct((ret_by_type.get("differential") or {}).get("hit@5"))
        type_rows.append(
            f"| `{cfg_name}` | `{split}` | {lookup_h5} | {lay_h5} | {diff_h5} | {ci_str} |"
        )

    lines.extend(type_rows)
    lines.extend(_comparison_rows(src_dir.parent / "comparisons"))
    lines.extend(
        [
            "",
            "- Bộ đánh giá: `golden_v1` (120 câu; `dev` 72, `test` 48, `eval_k = 10`, không cutoff).",
            "- Hiệu số theo cặp: bootstrap 1000 lần trên hiệu số từng câu trong phạm vi (`dev`: 61 câu), lưu bằng `scripts/compare_runs.py --save`.",
            "- Giám khảo generation: `configs/eval/judge_v1.yaml` (`gemini-3.5-flash-lite`, `temp = 0.0`, `faithfulness: claims`).",
            "",
        ]
    )

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Đã cập nhật bảng ablation tại '%s' (%d dòng kết quả).", target, len(records))
    return target


_RETRIEVAL_OPTIONAL_NUMERIC_FIELDS = frozenset(
    {
        "top1_score",
        "n_relevant_in_corpus",
        "first_rank",
        "hit_at_1",
        "hit_at_3",
        "hit_at_5",
        "hit_at_10",
        "mrr_at_10",
        "ndcg_at_10",
        "evidence_recall_at_5",
        "ctx_tokens_at_5",
    }
)

_COMPARE_METRIC_SPECS: tuple[tuple[str, str, int], ...] = (
    ("hit@1", "hit_at_1", 4),
    ("hit@3", "hit_at_3", 4),
    ("hit@5", "hit_at_5", 4),
    ("hit@10", "hit_at_10", 4),
    ("mrr@10", "mrr_at_10", 4),
    ("ndcg@10", "ndcg_at_10", 4),
    ("evidence_recall@5", "evidence_recall_at_5", 4),
    ("ctx_tokens@5", "ctx_tokens_at_5", 1),
)


def load_retrieval_rows(csv_path: str | Path) -> list[RetrievalEvalRow]:
    """Đọc lại danh sách `RetrievalEvalRow` từ file `retrieval.csv` (ô số trống -> `None`)."""
    path = Path(csv_path)
    rows: list[RetrievalEvalRow] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            cleaned: dict[str, Any] = {}
            for key, val in raw.items():
                if key in _RETRIEVAL_OPTIONAL_NUMERIC_FIELDS:
                    cleaned[key] = None if (val is None or val.strip() == "") else val
                else:
                    cleaned[key] = "" if val is None else val
            rows.append(RetrievalEvalRow.model_validate(cleaned))
    return rows


def _paired_metric_stats(
    pairs: Sequence[tuple[RetrievalEvalRow, RetrievalEvalRow]],
    attr: str,
    *,
    digits: int = 4,
    bootstrap_n: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Tính trung bình hai bên, hiệu số và CI 95% theo cặp cho một trường độ đo."""
    base_vals: list[float] = []
    new_vals: list[float] = []
    for base_row, new_row in pairs:
        b_val = getattr(base_row, attr)
        n_val = getattr(new_row, attr)
        if b_val is not None and n_val is not None:
            base_vals.append(float(b_val))
            new_vals.append(float(n_val))

    ci = paired_bootstrap_ci(base_vals, new_vals, n=bootstrap_n, seed=seed)
    return {
        "count": len(base_vals),
        "base": _mean_or_none(base_vals, digits=digits),
        "new": _mean_or_none(new_vals, digits=digits),
        "delta": round(ci[0], digits) if ci is not None else None,
        "ci_95": [round(ci[1], digits), round(ci[2], digits)] if ci is not None else None,
    }


def compare_retrieval_runs(
    base_rows: Sequence[RetrievalEvalRow],
    new_rows: Sequence[RetrievalEvalRow],
    *,
    bootstrap_n: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """So sánh theo cặp hai lần chạy retrieval trên cùng tập câu hỏi (ghép theo `id`)."""
    base_by_id = {row.id: row for row in base_rows}
    new_by_id = {row.id: row for row in new_rows}

    if len(base_by_id) != len(base_rows) or len(new_by_id) != len(new_rows):
        raise ValueError("Danh sách câu hỏi có mã `id` bị trùng, không thể so theo cặp.")
    if set(base_by_id) != set(new_by_id):
        only_base = sorted(set(base_by_id) - set(new_by_id))
        only_new = sorted(set(new_by_id) - set(base_by_id))
        raise ValueError(
            f"Hai lần chạy không khớp tập `id` (chỉ có ở base: {only_base[:5]}, "
            f"chỉ có ở new: {only_new[:5]})."
        )

    ordered_pairs = [(row, new_by_id[row.id]) for row in base_rows]
    in_scope_pairs = [(b, n) for b, n in ordered_pairs if b.type != "out_of_scope"]

    metrics: dict[str, Any] = {}
    for metric_name, attr, digits in _COMPARE_METRIC_SPECS:
        metrics[metric_name] = _paired_metric_stats(
            in_scope_pairs,
            attr,
            digits=digits,
            bootstrap_n=bootstrap_n,
            seed=seed,
        )

    by_type: dict[str, Any] = {}
    for q_type in ("lookup", "lay_symptom", "differential"):
        subset = [(b, n) for b, n in in_scope_pairs if b.type == q_type]
        if subset:
            by_type[q_type] = _paired_metric_stats(
                subset,
                "hit_at_5",
                digits=4,
                bootstrap_n=bootstrap_n,
                seed=seed,
            )

    diff_top10_ids = [
        b.id for b, n in ordered_pairs if b.retrieved_chunk_ids != n.retrieved_chunk_ids
    ]
    lost_ids = [
        b.id
        for b, n in in_scope_pairs
        if b.hit_at_5 is not None and n.hit_at_5 is not None and b.hit_at_5 > 0 and n.hit_at_5 == 0
    ]
    gained_ids = [
        b.id
        for b, n in in_scope_pairs
        if b.hit_at_5 is not None and n.hit_at_5 is not None and b.hit_at_5 == 0 and n.hit_at_5 > 0
    ]

    return {
        "counts": {
            "total": len(ordered_pairs),
            "in_scope": len(in_scope_pairs),
            "out_of_scope": len(ordered_pairs) - len(in_scope_pairs),
        },
        "metrics": metrics,
        "by_type_hit5": by_type,
        "diff_top10_count": len(diff_top10_ids),
        "diff_top10_ids": diff_top10_ids,
        "hit5_changed": {
            "lost": lost_ids,
            "gained": gained_ids,
        },
    }
