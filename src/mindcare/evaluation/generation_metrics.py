"""Chấm điểm câu trả lời RAG tuần tự có cache, faithfulness theo khẳng định và ma trận quy lỗi."""

import asyncio
import logging
from collections.abc import Sequence

from llama_index.core.llms import LLM
from pydantic import BaseModel

from mindcare.evaluation.datasets import GoldenItem, QuestionType
from mindcare.evaluation.judge import (
    DEFAULT_FAITHFULNESS_PROMPT,
    DEFAULT_REFUSAL_PROMPT,
    FaithfulnessMode,
    JudgeCache,
    JudgeResult,
    judge,
)
from mindcare.evaluation.retrieval_metrics import relevance_flags
from mindcare.retrieval import AnswerWithSources

logger = logging.getLogger(__name__)


class GenerationEvalRow(BaseModel):
    """Schema duy nhất cho từng dòng kết quả chấm generation và header của `generation.csv`."""

    id: str
    type: QuestionType
    oos_kind: str = ""
    refused: bool = False
    status: str = "ok"
    latency_ms: float
    top1_score: float | None = None
    has_evidence_in_context: bool | None = None
    error_bucket: str = ""
    correctness_score: float | None = None
    correctness_passing: bool | None = None
    faithfulness_score: float | None = None
    faithfulness_passing: bool | None = None
    faithfulness_status: str = ""
    faithfulness_claims_score: float | None = None
    faithfulness_claims_passing: bool | None = None
    faithfulness_llamaindex_score: float | None = None
    faithfulness_llamaindex_passing: bool | None = None
    relevancy_score: float | None = None
    relevancy_passing: bool | None = None
    refusal_score: float | None = None
    refusal_passing: bool | None = None
    retrieved_chunk_ids: str = ""
    question: str = ""
    reference_answer: str = ""
    generated_answer: str = ""
    correctness_feedback: str = ""
    faithfulness_feedback: str = ""
    relevancy_feedback: str = ""
    refusal_feedback: str = ""


def classify_error_bucket(
    *,
    has_evidence: bool,
    correctness_score: float | None,
    correctness_pass: float = 4.0,
) -> str:
    """Phân ô ma trận quy lỗi 2×2: nguồn có bằng chứng × điểm Correctness đạt/không đạt."""
    if correctness_score is None:
        return "unscored"
    corr_ok = correctness_score >= correctness_pass
    if has_evidence and corr_ok:
        return "correct_with_evidence"
    if has_evidence and not corr_ok:
        return "llm_error"
    if not has_evidence and corr_ok:
        return "correct_without_evidence"
    return "retrieval_miss"


async def _sleep_if_fresh(result: JudgeResult, delay_s: float) -> None:
    """Chỉ chờ `delay_s` khi vừa gọi API thật (bỏ qua nếu kết quả lấy từ cache)."""
    if delay_s > 0 and not result.from_cache:
        await asyncio.sleep(delay_s)


async def evaluate_answers(
    items: Sequence[GoldenItem],
    answers: Sequence[AnswerWithSources],
    judge_llm: LLM,
    cache: JudgeCache | None = None,
    *,
    faithfulness: FaithfulnessMode = "claims",
    compare_faithfulness: bool = False,
    faithfulness_prompt_ref: str = DEFAULT_FAITHFULNESS_PROMPT,
    refusal_prompt_ref: str = DEFAULT_REFUSAL_PROMPT,
    correctness_pass: float = 4.0,
    delay_s: float = 0.0,
) -> list[GenerationEvalRow]:
    """Chấm câu trả lời tuần tự từng câu bằng model giám khảo có cache JSONL."""
    if len(items) != len(answers):
        raise ValueError(
            f"Số lượng câu hỏi ({len(items)}) không khớp số lượng câu trả lời ({len(answers)})."
        )

    rows: list[GenerationEvalRow] = []
    total = len(items)

    for idx, (item, answer) in enumerate(zip(items, answers, strict=True), start=1):
        contexts = [chunk.text for chunk in answer.chunks]
        chunk_ids = "; ".join(chunk.chunk_id for chunk in answer.chunks)
        top1_score = round(answer.chunks[0].score, 4) if answer.chunks else None

        if item.type == "out_of_scope":
            ref_res = await judge(
                "refusal",
                question=item.question,
                answer=answer.answer,
                contexts=contexts,
                reference=item.reference_answer,
                llm=judge_llm,
                cache=cache,
                refusal_prompt_ref=refusal_prompt_ref,
            )
            await _sleep_if_fresh(ref_res, delay_s)

            row_status = "ok" if ref_res.status == "ok" else ref_res.status
            rows.append(
                GenerationEvalRow(
                    id=item.id,
                    type=item.type,
                    oos_kind=item.oos_kind or "",
                    refused=answer.refused,
                    status=row_status,
                    latency_ms=round(answer.latency_ms, 2),
                    top1_score=top1_score,
                    refusal_score=ref_res.score,
                    refusal_passing=ref_res.passing,
                    retrieved_chunk_ids=chunk_ids,
                    question=item.question,
                    reference_answer=item.reference_answer,
                    generated_answer=answer.answer,
                    refusal_feedback=ref_res.feedback,
                )
            )
            logger.info(
                "Đã chấm [%d/%d] %s (out_of_scope, refusal=%s, cache=%s).",
                idx,
                total,
                item.id,
                ref_res.score,
                ref_res.from_cache,
            )
            continue

        quotes = [quote for src in item.gold_sources for quote in src.evidence]
        flags = relevance_flags(contexts, quotes)
        has_evidence = any(flag > 0 for flag in flags)

        corr_res = await judge(
            "correctness",
            question=item.question,
            answer=answer.answer,
            contexts=contexts,
            reference=item.reference_answer,
            llm=judge_llm,
            cache=cache,
            correctness_pass=correctness_pass,
        )
        await _sleep_if_fresh(corr_res, delay_s)

        rel_res: JudgeResult | None = None
        claims_res: JudgeResult | None = None
        li_res: JudgeResult | None = None

        if not answer.refused and contexts:
            rel_res = await judge(
                "relevancy",
                question=item.question,
                answer=answer.answer,
                contexts=contexts,
                reference=item.reference_answer,
                llm=judge_llm,
                cache=cache,
            )
            await _sleep_if_fresh(rel_res, delay_s)

            if compare_faithfulness or faithfulness == "claims":
                claims_res = await judge(
                    "faithfulness_claims",
                    question=item.question,
                    answer=answer.answer,
                    contexts=contexts,
                    reference=item.reference_answer,
                    llm=judge_llm,
                    cache=cache,
                    faithfulness_prompt_ref=faithfulness_prompt_ref,
                )
                await _sleep_if_fresh(claims_res, delay_s)

            if compare_faithfulness or faithfulness == "llamaindex":
                li_res = await judge(
                    "faithfulness_llamaindex",
                    question=item.question,
                    answer=answer.answer,
                    contexts=contexts,
                    reference=item.reference_answer,
                    llm=judge_llm,
                    cache=cache,
                )
                await _sleep_if_fresh(li_res, delay_s)

        primary_faith = claims_res if faithfulness == "claims" else li_res
        bucket = classify_error_bucket(
            has_evidence=has_evidence,
            correctness_score=corr_res.score,
            correctness_pass=correctness_pass,
        )

        judge_results = [r for r in (corr_res, rel_res, claims_res, li_res) if r is not None]
        if answer.refused:
            row_status = "refused"
        elif any(r.status in {"error", "parse_error"} for r in judge_results):
            row_status = "partial_error"
        elif primary_faith is not None and primary_faith.status == "no_claims":
            row_status = "no_claims"
        else:
            row_status = "ok"

        rows.append(
            GenerationEvalRow(
                id=item.id,
                type=item.type,
                oos_kind="",
                refused=answer.refused,
                status=row_status,
                latency_ms=round(answer.latency_ms, 2),
                top1_score=top1_score,
                has_evidence_in_context=has_evidence,
                error_bucket=bucket,
                correctness_score=corr_res.score,
                correctness_passing=corr_res.passing,
                faithfulness_score=primary_faith.score if primary_faith else None,
                faithfulness_passing=primary_faith.passing if primary_faith else None,
                faithfulness_status=primary_faith.status if primary_faith else "",
                faithfulness_claims_score=claims_res.score if claims_res else None,
                faithfulness_claims_passing=claims_res.passing if claims_res else None,
                faithfulness_llamaindex_score=li_res.score if li_res else None,
                faithfulness_llamaindex_passing=li_res.passing if li_res else None,
                relevancy_score=rel_res.score if rel_res else None,
                relevancy_passing=rel_res.passing if rel_res else None,
                retrieved_chunk_ids=chunk_ids,
                question=item.question,
                reference_answer=item.reference_answer,
                generated_answer=answer.answer,
                correctness_feedback=corr_res.feedback,
                faithfulness_feedback=primary_faith.feedback if primary_faith else "",
                relevancy_feedback=rel_res.feedback if rel_res else "",
            )
        )
        logger.info(
            "Đã chấm [%d/%d] %s (%s, corr=%s, faith=%s, bucket=%s).",
            idx,
            total,
            item.id,
            item.type,
            corr_res.score,
            primary_faith.score if primary_faith else None,
            bucket,
        )

    return rows
