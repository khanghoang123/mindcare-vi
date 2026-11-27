"""Sinh bộ câu hỏi + đáp án tham chiếu từ các chunk đã tách và lưu/nạp JSONL."""

import asyncio
import json
import logging
import random
from collections.abc import Sequence
from pathlib import Path

from llama_index.core.llms import LLM
from llama_index.core.schema import MetadataMode, TextNode
from pydantic import BaseModel, Field

from mindcare.exceptions import ConfigError
from mindcare.prompts import load_prompt

logger = logging.getLogger(__name__)


class EvalItem(BaseModel):
    """Một mẫu câu hỏi kiểm thử kèm đáp án tham chiếu và nguồn chunk gốc."""

    id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    reference_answer: str = Field(..., min_length=1)
    source_chunk_id: str = Field(..., min_length=1)
    source_page: int | None = None


def _parse_page(raw_page: object) -> int | None:
    """Chuyển đổi giá trị trang trong metadata sang số nguyên hợp lệ."""
    if isinstance(raw_page, bool):
        return None
    if isinstance(raw_page, int):
        return raw_page
    if isinstance(raw_page, str) and raw_page.strip().isdigit():
        return int(raw_page.strip())
    return None


def _parse_qa_json(raw_text: str) -> tuple[str, str] | None:
    """Tách cặp `(question, reference_answer)` từ phản hồi JSON của LLM."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3:
            cleaned = "\n".join(lines[1:-1]).strip()

    candidates = [cleaned]
    start_idx = cleaned.find("{")
    end_idx = cleaned.rfind("}")
    if start_idx != -1 and end_idx > start_idx:
        extracted = cleaned[start_idx : end_idx + 1]
        if extracted != cleaned:
            candidates.append(extracted)

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        question = data.get("question")
        reference = data.get("reference_answer")
        if (
            isinstance(question, str)
            and isinstance(reference, str)
            and question.strip()
            and reference.strip()
        ):
            return question.strip(), reference.strip()

    return None


async def agenerate_questions(
    nodes: Sequence[TextNode],
    llm: LLM,
    n: int = 40,
    seed: int = 42,
    prompt_ref: str = "eval_question_gen.v1",
    delay_s: float = 0.0,
) -> tuple[list[EvalItem], int]:
    """Lấy mẫu ngẫu nhiên `n` chunk và sinh cặp `(question, reference_answer)` bất đồng bộ.

    Trả về tuple `(danh_sach_EvalItem, so_chunk_bi_bo_qua_do_loi_JSON_hoac_LLM)`.
    """
    eligible_nodes = [
        node for node in nodes if node.get_content(metadata_mode=MetadataMode.NONE).strip()
    ]
    if not eligible_nodes or n <= 0:
        return [], 0

    sample_size = min(n, len(eligible_nodes))
    sampled_nodes = random.Random(seed).sample(eligible_nodes, sample_size)
    prompt = load_prompt(prompt_ref)

    items: list[EvalItem] = []
    skipped = 0

    for idx, node in enumerate(sampled_nodes, start=1):
        context_str = node.get_content(metadata_mode=MetadataMode.NONE).strip()
        metadata = node.metadata or {}
        chunk_id = str(metadata.get("chunk_id") or node.node_id)
        page = _parse_page(metadata.get("page"))
        rendered = prompt.render(context_str=context_str)

        try:
            response = await llm.acomplete(rendered)
            parsed = _parse_qa_json(str(response))
        except Exception as exc:
            logger.warning(
                "Bỏ qua chunk '%s' (%d/%d) do lỗi gọi LLM: %s",
                chunk_id,
                idx,
                sample_size,
                exc,
            )
            skipped += 1
            continue

        if parsed is None:
            logger.warning(
                "Bỏ qua chunk '%s' (%d/%d) do phản hồi JSON không hợp lệ.",
                chunk_id,
                idx,
                sample_size,
            )
            skipped += 1
        else:
            question, reference_answer = parsed
            items.append(
                EvalItem(
                    id=f"eval_{len(items) + 1:04d}",
                    question=question,
                    reference_answer=reference_answer,
                    source_chunk_id=chunk_id,
                    source_page=page,
                )
            )

        if delay_s > 0 and idx < sample_size:
            await asyncio.sleep(delay_s)

    logger.info(
        "Hoàn tất sinh câu hỏi đánh giá: tạo được %d/%d câu (bỏ qua %d chunk lỗi).",
        len(items),
        sample_size,
        skipped,
    )
    return items, skipped


def generate_questions(
    nodes: Sequence[TextNode],
    llm: LLM,
    n: int = 40,
    seed: int = 42,
    prompt_ref: str = "eval_question_gen.v1",
    delay_s: float = 0.0,
) -> list[EvalItem]:
    """Bản đồng bộ tiện lợi của `agenerate_questions`."""
    items, _ = asyncio.run(
        agenerate_questions(
            nodes=nodes,
            llm=llm,
            n=n,
            seed=seed,
            prompt_ref=prompt_ref,
            delay_s=delay_s,
        )
    )
    return items


def save_items(items: Sequence[EvalItem], path: str | Path) -> Path:
    """Lưu danh sách `EvalItem` xuống file JSONL."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item.model_dump(), ensure_ascii=False) + "\n")
    logger.info("Đã lưu %d câu hỏi đánh giá tại '%s'.", len(items), target)
    return target


def load_items(path: str | Path) -> list[EvalItem]:
    """Đọc danh sách `EvalItem` từ file JSONL đã lưu trước đó."""
    target = Path(path)
    if not target.exists():
        raise ConfigError(f"Không tìm thấy file câu hỏi đánh giá: {target}")

    items: list[EvalItem] = []
    with target.open("r", encoding="utf-8") as f:
        for line in f:
            raw_line = line.strip()
            if raw_line:
                items.append(EvalItem.model_validate_json(raw_line))
    logger.info("Đã nạp %d câu hỏi đánh giá từ '%s'.", len(items), target)
    return items
