"""Điều phối pipeline đánh giá Golden Set (retrieval không gọi LLM + generation có cache/resume)."""

import asyncio
import logging
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from llama_index.core.llms import LLM
from llama_index.core.utils import get_tokenizer

from mindcare.config import Settings, get_settings, load_yaml_config
from mindcare.evaluation.datasets import CorpusChunk, GoldenItem, load_corpus, load_golden
from mindcare.evaluation.generation_metrics import GenerationEvalRow, evaluate_answers
from mindcare.evaluation.judge import (
    JudgeCache,
    JudgeConfig,
    build_eval_judge_llm,
    get_default_judge_cache_path,
    load_judge_config,
)
from mindcare.evaluation.report import (
    RetrievalEvalRow,
    save_run_summary,
    update_ablation_table,
    write_eval_report,
)
from mindcare.evaluation.retrieval_metrics import (
    count_relevant_in_corpus,
    evidence_recall_at_k,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    relevance_flags,
)
from mindcare.exceptions import ConfigError
from mindcare.indexing.vector_store import (
    file_sha256,
    get_index_persist_dir,
    load_index,
    read_index_meta,
)
from mindcare.ingestion.pipeline import IngestionConfig, get_processed_nodes_path
from mindcare.retrieval import (
    DEFAULT_RETRIEVAL_CONFIG,
    AnswerWithSources,
    RagEngine,
    RetrievalConfig,
    Retriever,
    build_engine,
    build_retriever,
)

logger = logging.getLogger(__name__)

SplitName = Literal["dev", "test", "all"]
MetricsMode = Literal["retrieval", "generation", "all"]


class CachedAnswer(AnswerWithSources):
    """Một dòng lưu trong `answers.jsonl` để tái sử dụng khi chạy `--resume`."""

    id: str


def _load_cached_answers(path: Path) -> dict[str, CachedAnswer]:
    """Đọc các câu trả lời đã lưu từ `answers.jsonl` theo mã câu hỏi `id`."""
    cached: dict[str, CachedAnswer] = {}
    if not path.exists():
        return cached
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = CachedAnswer.model_validate_json(line)
            except Exception as exc:
                logger.warning("Bỏ qua dòng answers.jsonl lỗi (%s:%d): %s", path, line_no, exc)
                continue
            cached[record.id] = record
    return cached


def _append_cached_answer(path: Path, record: CachedAnswer) -> None:
    """Ghi nối ngay một câu trả lời vào `answers.jsonl` để an toàn khi gián đoạn giữa chừng."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(record.model_dump_json() + "\n")


async def run_retrieval_eval(
    items: Sequence[GoldenItem],
    retriever: Retriever,
    corpus: Sequence[CorpusChunk],
    *,
    eval_k: int = 10,
) -> list[RetrievalEvalRow]:
    """Chấm chất lượng truy xuất trên từng câu GoldenItem (không gọi LLM nào)."""
    corpus_norm_texts = [chunk.normalized_text for chunk in corpus]
    corpus_token_map = {chunk.chunk_id: chunk.token_count for chunk in corpus}
    tokenizer = get_tokenizer()

    rows: list[RetrievalEvalRow] = []
    for item in items:
        start = time.perf_counter()
        chunks = await retriever.aretrieve(item.question)
        retrieval_ms = round((time.perf_counter() - start) * 1000.0, 2)

        top_chunks = chunks[:eval_k]
        top1_score = round(top_chunks[0].score, 4) if top_chunks else None
        chunk_ids_str = "; ".join(chunk.chunk_id for chunk in top_chunks)

        if item.type == "out_of_scope":
            rows.append(
                RetrievalEvalRow(
                    id=item.id,
                    type=item.type,
                    oos_kind=item.oos_kind or "",
                    retrieval_ms=retrieval_ms,
                    top1_score=top1_score,
                    retrieved_chunk_ids=chunk_ids_str,
                    question=item.question,
                )
            )
            continue

        quotes = [quote for src in item.gold_sources for quote in src.evidence]
        n_relevant = count_relevant_in_corpus(
            corpus_norm_texts,
            quotes,
            already_normalized=True,
        )
        retrieved_texts = [chunk.text for chunk in top_chunks]
        flags = relevance_flags(retrieved_texts, quotes)
        first_rank = next((rank for rank, flag in enumerate(flags, start=1) if flag > 0), None)
        ctx_tokens_5 = sum(
            corpus_token_map.get(chunk.chunk_id, len(tokenizer(chunk.text)))
            for chunk in top_chunks[:5]
        )

        rows.append(
            RetrievalEvalRow(
                id=item.id,
                type=item.type,
                oos_kind="",
                retrieval_ms=retrieval_ms,
                top1_score=top1_score,
                n_relevant_in_corpus=n_relevant,
                first_rank=first_rank,
                hit_at_1=hit_at_k(flags, 1),
                hit_at_3=hit_at_k(flags, 3),
                hit_at_5=hit_at_k(flags, 5),
                hit_at_10=hit_at_k(flags, 10),
                mrr_at_10=round(mrr_at_k(flags, k=10), 4),
                ndcg_at_10=round(ndcg_at_k(flags, n_relevant=n_relevant, k=10), 4),
                evidence_recall_at_5=round(evidence_recall_at_k(retrieved_texts, quotes, k=5), 4),
                ctx_tokens_at_5=ctx_tokens_5,
                retrieved_chunk_ids=chunk_ids_str,
                question=item.question,
            )
        )

    return rows


async def run_generation_eval(
    items: Sequence[GoldenItem],
    engine: RagEngine,
    judge_llm: LLM,
    *,
    run_dir: Path,
    cache: JudgeCache,
    judge_cfg: JudgeConfig,
    compare_faithfulness: bool = False,
    delay_s: float = 1.0,
) -> tuple[list[GenerationEvalRow], dict[str, int]]:
    """Sinh câu trả lời (có nối `answers.jsonl` cho `--resume`) rồi chấm bằng model giám khảo."""
    answers_path = run_dir / "answers.jsonl"
    cached_by_id = _load_cached_answers(answers_path)

    answers: list[AnswerWithSources] = []
    gen_new = 0
    gen_cached = 0
    total = len(items)

    for idx, item in enumerate(items, start=1):
        cached = cached_by_id.get(item.id)
        if (
            cached is not None
            and cached.question == item.question
            and cached.model == engine.model_name
        ):
            answers.append(cached)
            gen_cached += 1
            continue

        answer = await engine.aanswer(item.question)
        record = CachedAnswer(id=item.id, **answer.model_dump())
        _append_cached_answer(answers_path, record)
        cached_by_id[item.id] = record
        answers.append(answer)
        gen_new += 1
        logger.info(
            "Đã sinh [%d/%d] %s (%.1f ms, refused=%s).",
            idx,
            total,
            item.id,
            answer.latency_ms,
            answer.refused,
        )
        if delay_s > 0 and idx < total:
            await asyncio.sleep(delay_s)

    logger.info(
        "Hoàn tất bước sinh câu trả lời: mới=%d, tái sử dụng từ answers.jsonl=%d.",
        gen_new,
        gen_cached,
    )

    hits_before = cache.hits
    misses_before = cache.misses
    gen_rows = await evaluate_answers(
        items=items,
        answers=answers,
        judge_llm=judge_llm,
        cache=cache,
        faithfulness=judge_cfg.faithfulness,
        compare_faithfulness=compare_faithfulness,
        faithfulness_prompt_ref=judge_cfg.faithfulness_prompt_ref(),
        refusal_prompt_ref=judge_cfg.refusal_prompt_ref(),
        correctness_pass=judge_cfg.correctness_pass,
        delay_s=delay_s,
    )
    judge_cached = cache.hits - hits_before
    judge_new = cache.misses - misses_before
    llm_calls = {
        "generator_new": gen_new,
        "generator_cached": gen_cached,
        "judge_new": judge_new,
        "judge_cached": judge_cached,
    }
    logger.info(
        "Thống kê lời gọi LLM: sinh mới=%d (cache=%d) | chấm mới=%d (cache=%d).",
        gen_new,
        gen_cached,
        judge_new,
        judge_cached,
    )
    return gen_rows, llm_calls


def _verify_processed_sha256(cfg: RetrievalConfig, settings: Settings) -> None:
    """Đảm bảo file chunk JSONL khớp với bản đã dùng khi dựng collection/index."""
    meta = read_index_meta(get_index_persist_dir(cfg.index_name, settings=settings))
    if meta is None or meta.processed_sha256 is None:
        return
    ingestion_cfg = load_yaml_config(cfg.ingestion_config, IngestionConfig)
    processed_path = get_processed_nodes_path(ingestion_cfg.name, settings=settings)
    if not processed_path.exists():
        raise ConfigError(
            f"Không tìm thấy file chunk '{processed_path}' để đối chiếu với index "
            f"'{cfg.index_name}'."
        )
    if file_sha256(processed_path) != meta.processed_sha256:
        raise ConfigError(
            f"File chunk '{processed_path}' đã thay đổi so với lúc dựng index '{cfg.index_name}'. "
            "Hãy chạy lại 'scripts/build_index.py --config <config> --rebuild' trước khi đánh giá."
        )


async def run_eval(
    config_path: str | Path = DEFAULT_RETRIEVAL_CONFIG,
    *,
    split: SplitName = "dev",
    metrics: MetricsMode = "retrieval",
    golden_version: str = "v1",
    eval_k: int = 10,
    limit: int | None = None,
    run_dir: Path | None = None,
    resume_dir: Path | None = None,
    allow_test: bool = False,
    delay_s: float = 1.0,
    judge_config_path: str | Path | None = None,
    compare_faithfulness: bool = False,
    cache_path: str | Path | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Chạy đánh giá hoàn chỉnh (retrieval / generation / all) và xuất báo cáo."""
    if split == "test" and not allow_test:
        raise ConfigError(
            "Không cho phép chạy tập 'test' khi thiếu cờ '--allow-test' để tránh rò rỉ dữ liệu."
        )
    if resume_dir is not None and run_dir is not None:
        raise ConfigError("Không truyền đồng thời '--resume' và '--run-dir'.")

    active_settings = settings or get_settings()
    cfg_path = Path(config_path)
    cfg = load_yaml_config(cfg_path, RetrievalConfig)

    items = load_golden(version=golden_version, split=split, settings=active_settings)
    if limit is not None:
        if limit <= 0:
            raise ConfigError("Tham số '--limit' phải lớn hơn 0.")
        items = items[:limit]
    if not items:
        raise ConfigError(
            f"Không có câu hỏi nào trong Golden Set '{golden_version}' (split='{split}')."
        )

    if resume_dir is not None:
        target_dir = Path(resume_dir)
        if not target_dir.exists():
            raise ConfigError(f"Không tìm thấy thư mục chạy trước để resume: '{target_dir}'.")
    else:
        timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        target_dir = run_dir or (
            active_settings.project_root / "eval" / "reports" / f"{cfg.name}_{split}_{timestamp}"
        )

    total_start = time.perf_counter()
    index = load_index(
        cfg.index_name,
        cfg.embedding_model,
        vector_store=cfg.vector_store,
        expected_ingestion_config=Path(cfg.ingestion_config).stem,
        settings=active_settings,
    )

    retrieval_rows: list[RetrievalEvalRow] | None = None
    generation_rows: list[GenerationEvalRow] | None = None
    llm_calls: dict[str, int] | None = None
    judge_cfg = load_judge_config(judge_config_path)

    meta: dict[str, Any] = {
        "config_name": cfg.name,
        "config_path": cfg_path.as_posix(),
        "index_name": cfg.index_name,
        "vector_store": cfg.vector_store,
        "embedding_model": cfg.embedding_model,
        "golden_version": golden_version,
        "split": split,
        "metrics": metrics,
        "eval_k": eval_k,
        "limit": limit,
    }

    if metrics in {"retrieval", "all"}:
        _verify_processed_sha256(cfg, active_settings)
        corpus = load_corpus(cfg, settings=active_settings)
        retriever = build_retriever(cfg, index, top_k=eval_k, use_cutoff=False)
        logger.info(
            "Bắt đầu chấm retrieval '%s' trên %d câu (golden=%s, split=%s, eval_k=%d)...",
            cfg.name,
            len(items),
            golden_version,
            split,
            eval_k,
        )
        retrieval_rows = await run_retrieval_eval(items, retriever, corpus, eval_k=eval_k)

    if metrics in {"generation", "all"}:
        engine = build_engine(cfg_path, settings=active_settings, index=index)
        judge_llm, judge_profile_name = build_eval_judge_llm(
            judge_cfg=judge_cfg,
            settings=active_settings,
        )
        judge_model = str(getattr(judge_llm, "model", None) or judge_llm.metadata.model_name)
        resolved_cache_path = (
            Path(cache_path)
            if cache_path is not None
            else get_default_judge_cache_path(active_settings)
        )
        cache = JudgeCache(resolved_cache_path)

        logger.info(
            "Bắt đầu chấm generation '%s' trên %d câu "
            "(gen=%s, judge=%s@temp=%.1f, cache=%d mục, dir=%s)...",
            cfg.name,
            len(items),
            engine.model_name,
            judge_model,
            judge_cfg.temperature,
            len(cache),
            target_dir.as_posix(),
        )
        generation_rows, llm_calls = await run_generation_eval(
            items=items,
            engine=engine,
            judge_llm=judge_llm,
            run_dir=target_dir,
            cache=cache,
            judge_cfg=judge_cfg,
            compare_faithfulness=compare_faithfulness,
            delay_s=delay_s,
        )
        meta["generator_model"] = engine.model_name
        meta["judge"] = {
            "config_name": judge_cfg.name,
            "profile": judge_profile_name,
            "model": judge_model,
            "temperature": judge_cfg.temperature,
            "faithfulness_mode": judge_cfg.faithfulness,
            "compare_faithfulness": compare_faithfulness,
            "prompts": judge_cfg.prompts,
            "correctness_pass": judge_cfg.correctness_pass,
        }

    meta["total_runtime_s"] = round(time.perf_counter() - total_start, 2)
    summary = write_eval_report(
        run_dir=target_dir,
        meta=meta,
        retrieval_rows=retrieval_rows,
        generation_rows=generation_rows,
        faithfulness_mode=judge_cfg.faithfulness,
        correctness_pass=judge_cfg.correctness_pass,
        llm_calls=llm_calls,
    )
    if split in {"dev", "test"} and limit is None:
        save_run_summary(summary, settings=active_settings)
        update_ablation_table(settings=active_settings)

    summary["run_dir"] = target_dir.as_posix()
    return summary
