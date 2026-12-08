"""Điều phối pipeline đánh giá Golden Set (nạp index 1 lần, chấm retrieval không gọi LLM)."""

import logging
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from llama_index.core.utils import get_tokenizer

from mindcare.config import Settings, get_settings, load_yaml_config
from mindcare.evaluation.datasets import CorpusChunk, GoldenItem, load_corpus, load_golden
from mindcare.evaluation.report import RetrievalEvalRow, save_run_summary, write_retrieval_report
from mindcare.evaluation.retrieval_metrics import (
    count_relevant_in_corpus,
    evidence_recall_at_k,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    relevance_flags,
)
from mindcare.exceptions import ConfigError
from mindcare.indexing.vector_store import load_persisted_index
from mindcare.retrieval import (
    DEFAULT_RETRIEVAL_CONFIG,
    RetrievalConfig,
    Retriever,
    build_retriever,
)

logger = logging.getLogger(__name__)

SplitName = Literal["dev", "test", "all"]
MetricsMode = Literal["retrieval", "generation", "all"]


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


async def run_eval(
    config_path: str | Path = DEFAULT_RETRIEVAL_CONFIG,
    *,
    split: SplitName = "dev",
    metrics: MetricsMode = "retrieval",
    golden_version: str = "v1",
    eval_k: int = 10,
    limit: int | None = None,
    run_dir: Path | None = None,
    allow_test: bool = False,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Chạy đánh giá hoàn chỉnh cho một cấu hình retrieval và xuất báo cáo."""
    if split == "test" and not allow_test:
        raise ConfigError(
            "Không cho phép chạy tập 'test' khi thiếu cờ '--allow-test' để tránh rò rỉ dữ liệu."
        )
    if metrics != "retrieval":
        raise ConfigError(
            f"Chế độ '--metrics {metrics}' sẽ được tích hợp ở bước đánh giá generation tiếp theo; "
            "hiện tại dùng '--metrics retrieval'."
        )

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

    total_start = time.perf_counter()
    corpus = load_corpus(cfg, settings=active_settings)
    index = load_persisted_index(
        cfg.index_name,
        cfg.embedding_model,
        settings=active_settings,
        expected_ingestion_config=Path(cfg.ingestion_config).stem,
    )
    retriever = build_retriever(cfg, index, top_k=eval_k, use_cutoff=False)

    logger.info(
        "Bắt đầu chấm retrieval '%s' trên %d câu (golden=%s, split=%s, eval_k=%d)...",
        cfg.name,
        len(items),
        golden_version,
        split,
        eval_k,
    )
    rows = await run_retrieval_eval(items, retriever, corpus, eval_k=eval_k)

    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    target_dir = run_dir or (
        active_settings.project_root / "eval" / "reports" / f"{cfg.name}_{split}_{timestamp}"
    )
    total_runtime_s = round(time.perf_counter() - total_start, 2)
    meta = {
        "config_name": cfg.name,
        "config_path": cfg_path.as_posix(),
        "index_name": cfg.index_name,
        "embedding_model": cfg.embedding_model,
        "golden_version": golden_version,
        "split": split,
        "metrics": metrics,
        "eval_k": eval_k,
        "limit": limit,
        "total_runtime_s": total_runtime_s,
    }
    summary = write_retrieval_report(run_dir=target_dir, rows=rows, meta=meta)
    if split in {"dev", "test"} and limit is None:
        save_run_summary(summary, settings=active_settings)

    summary["run_dir"] = target_dir.as_posix()
    return summary
