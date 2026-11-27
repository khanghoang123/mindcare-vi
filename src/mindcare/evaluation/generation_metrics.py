"""Chấm điểm câu trả lời RAG bằng 3 chỉ số: Correctness, Faithfulness và Relevancy."""

import logging
from collections.abc import Sequence
from typing import Any

from llama_index.core.evaluation import (
    BatchEvalRunner,
    CorrectnessEvaluator,
    FaithfulnessEvaluator,
    RelevancyEvaluator,
)
from llama_index.core.evaluation.base import EvaluationResult
from llama_index.core.llms import LLM

from mindcare.evaluation.datasets import EvalItem
from mindcare.retrieval import AnswerWithSources

logger = logging.getLogger(__name__)


def _build_base_row(item: EvalItem, answer: AnswerWithSources) -> dict[str, Any]:
    """Tạo dòng kết quả nền chứa thông tin câu hỏi, nguồn truy xuất và độ trễ."""
    chunk_ids = "; ".join(chunk.chunk_id for chunk in answer.chunks)
    top1_score = round(answer.chunks[0].score, 4) if answer.chunks else None
    return {
        "id": item.id,
        "question": item.question,
        "reference_answer": item.reference_answer,
        "generated_answer": answer.answer,
        "source_chunk_id": item.source_chunk_id,
        "source_page": item.source_page,
        "retrieved_chunk_ids": chunk_ids,
        "top1_score": top1_score,
        "latency_ms": round(answer.latency_ms, 2),
        "refused": answer.refused,
        "status": "refused" if answer.refused else "ok",
        "correctness_score": None,
        "correctness_passing": None,
        "correctness_feedback": "",
        "faithfulness_score": None,
        "faithfulness_passing": None,
        "faithfulness_feedback": "",
        "relevancy_score": None,
        "relevancy_passing": None,
        "relevancy_feedback": "",
    }


def _apply_metric(row: dict[str, Any], prefix: str, result: EvaluationResult) -> None:
    """Ghi điểm, trạng thái đạt và nhận xét của một evaluator vào dòng kết quả."""
    row[f"{prefix}_score"] = result.score
    row[f"{prefix}_passing"] = result.passing
    row[f"{prefix}_feedback"] = (result.feedback or "").strip()


async def evaluate_answers(
    items: Sequence[EvalItem],
    answers: Sequence[AnswerWithSources],
    judge_llm: LLM,
    workers: int = 1,
) -> list[dict[str, Any]]:
    """Chấm 3 độ đo cho danh sách câu trả lời bằng `BatchEvalRunner` với model giám khảo riêng."""
    if len(items) != len(answers):
        raise ValueError(
            f"Số lượng câu hỏi ({len(items)}) không khớp số lượng câu trả lời ({len(answers)})."
        )

    rows = [_build_base_row(item, answer) for item, answer in zip(items, answers, strict=True)]

    active_indices: list[int] = [
        idx for idx, answer in enumerate(answers) if not answer.refused and len(answer.chunks) > 0
    ]
    if not active_indices:
        logger.warning("Không có câu trả lời hợp lệ nào để chấm (toàn bộ đều bị từ chối).")
        return rows

    active_items = [items[idx] for idx in active_indices]
    active_answers = [answers[idx] for idx in active_indices]

    runner = BatchEvalRunner(
        {
            "correctness": CorrectnessEvaluator(llm=judge_llm),
            "faithfulness": FaithfulnessEvaluator(llm=judge_llm),
            "relevancy": RelevancyEvaluator(llm=judge_llm),
        },
        workers=workers,
        show_progress=True,
    )

    eval_results = await runner.aevaluate_response_strs(
        queries=[item.question for item in active_items],
        response_strs=[answer.answer for answer in active_answers],
        contexts_list=[[chunk.text for chunk in answer.chunks] for answer in active_answers],
        correctness={"reference": [item.reference_answer for item in active_items]},
    )

    invalid_count = 0
    for pos, orig_idx in enumerate(active_indices):
        row = rows[orig_idx]
        corr_res = eval_results["correctness"][pos]
        faith_res = eval_results["faithfulness"][pos]
        rel_res = eval_results["relevancy"][pos]

        _apply_metric(row, "correctness", corr_res)
        _apply_metric(row, "faithfulness", faith_res)
        _apply_metric(row, "relevancy", rel_res)

        if corr_res.score is None or faith_res.score is None or rel_res.score is None:
            row["status"] = "invalid_score"
            invalid_count += 1

    if invalid_count > 0:
        logger.warning(
            "Có %d/%d câu bị thiếu điểm (score=None) do model chấm trả sai định dạng.",
            invalid_count,
            len(active_indices),
        )
    return rows
