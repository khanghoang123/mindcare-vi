"""CLI so sánh theo cặp hai lần chạy retrieval trên tập dev (bootstrap CI 95%).

`--base` và `--new` nhận thư mục báo cáo, hoặc tên cấu hình (lấy lần chạy dev mới nhất trong
`eval/reports/`). `--details N` in thêm chi tiết tối đa N câu đổi kết quả để đọc lỗi.
"""

import argparse
import contextlib
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llama_index.core.schema import MetadataMode
from llama_index.core.utils import get_tokenizer

from mindcare.config import get_settings, load_yaml_config
from mindcare.evaluation import (
    RetrievalEvalRow,
    compare_retrieval_runs,
    load_golden,
    load_retrieval_rows,
    normalize_text,
    save_comparison,
    tokenize_syllables,
    update_ablation_table,
)
from mindcare.exceptions import ConfigError, MindcareError
from mindcare.ingestion.pipeline import (
    IngestionConfig,
    get_processed_nodes_path,
    load_processed_nodes,
)
from mindcare.retrieval.base import RetrievalConfig

_PCT_METRICS = frozenset({"hit@1", "hit@3", "hit@5", "hit@10", "evidence_recall@5"})
_TOP_SHOWN = 3
# Loại điểm của chunk hạng 1 theo chế độ truy xuất; khác loại thì không so được.
_SCORE_KINDS = {"dense": "cosine", "bm25": "BM25", "hybrid": "RRF"}


@dataclass(frozen=True)
class _ChunkInfo:
    """Thông tin rút gọn của một chunk, dùng khi đọc câu đổi kết quả."""

    chunk_id: str
    normalized_text: str
    syllables: frozenset[str]
    tokens: int
    page: int | None
    heading_no: str | None
    section_type: str | None
    disorder: str | None
    subsection: str | None

    def describe(self) -> str:
        if self.heading_no:
            name = (self.subsection or self.disorder or "").split("(", 1)[0].strip()
            return (
                f"{self.chunk_id} [{self.heading_no} {self.section_type}] "
                f"{_short(name, 40)} ({self.tokens} tok)"
            )
        page = f"tr. {self.page}" if self.page is not None else "tr. ?"
        return f"{self.chunk_id} [{page}] ({self.tokens} tok)"


@dataclass(frozen=True)
class _Run:
    """Một lần chạy đem so: thư mục báo cáo, summary và cấu hình đọc lại từ `config_path`."""

    label: str
    run_dir: Path
    summary: dict[str, Any]
    cfg: RetrievalConfig | None
    chunking: str | None

    @property
    def mode(self) -> str:
        return self.cfg.retrieval.mode if self.cfg is not None else "dense"

    @property
    def score_kind(self) -> str:
        """Loại điểm của chunk hạng 1: theo `mode`, hoặc điểm của reranker nếu có."""
        if self.cfg is not None and self.cfg.reranker is not None:
            return f"reranker {self.cfg.reranker.model}"
        return _SCORE_KINDS.get(self.mode, self.mode)

    def describe(self) -> str:
        """Các thành phần retriever thật sự dùng, theo `mode` của cấu hình."""
        parts = [f"mode={self.mode}", f"chunk={self.chunking or '?'}"]
        if self.mode != "bm25":
            parts.append(f"emb={self.summary.get('embedding_model', '?')}")
            parts.append(f"store={self.summary.get('vector_store', 'simple')}")
        if self.cfg is not None and self.mode != "dense":
            parts.append(f"bm25={self.cfg.retrieval.bm25_tokenizer}")
        if self.cfg is not None and self.cfg.reranker is not None:
            parts.append(
                f"rerank={self.cfg.reranker.model} ({self.cfg.reranker.pool_size} ứng viên)"
            )
        return ", ".join(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="So sánh theo cặp hai lần chạy retrieval trên tập dev."
    )
    parser.add_argument(
        "--base",
        required=True,
        help=(
            "Lần chạy mốc: thư mục báo cáo (chứa summary.json và retrieval.csv), hoặc tên cấu hình "
            "để lấy lần chạy dev mới nhất trong eval/reports/."
        ),
    )
    parser.add_argument(
        "--new",
        required=True,
        help="Lần chạy cấu hình mới, cùng cách ghi như --base.",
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
    parser.add_argument(
        "--details",
        type=int,
        default=0,
        help=(
            "In chi tiết tối đa N câu đổi kết quả: câu đổi Hit@5 trước, rồi câu đổi hạng nhiều nhất "
            "(mặc định: 0, không in)."
        ),
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help=(
            "Lưu kết quả vào eval/results/comparisons/ và dựng lại eval/results/ablation.md "
            "(thêm dòng vào bảng hiệu số theo cặp)."
        ),
    )
    return parser.parse_args()


def _short(text: str, width: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1].rstrip() + "…"


def _opt_str(value: object) -> str | None:
    return str(value) if value else None


def _resolve_run_dir(value: str, reports_dir: Path) -> Path:
    """Nhận thư mục báo cáo; nếu là tên cấu hình thì lấy lần chạy dev mới nhất có `retrieval.csv`."""
    path = Path(value)
    if path.is_dir():
        return path
    candidates = sorted(
        run_dir
        for run_dir in reports_dir.glob(f"{value}_dev_*")
        if (run_dir / "summary.json").exists() and (run_dir / "retrieval.csv").exists()
    )
    if not candidates:
        raise ConfigError(
            f"'{value}' không phải thư mục báo cáo, và trong '{reports_dir}' không có lần chạy dev "
            "nào của cấu hình này."
        )
    return candidates[-1]


def _load_run_files(run_dir: Path, label: str) -> tuple[dict[str, Any], list[RetrievalEvalRow]]:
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


def _load_run(label: str, run_dir: Path, summary: dict[str, Any]) -> _Run:
    """Đọc lại cấu hình retrieval và tên cấu hình chunk từ `config_path` trong summary."""
    cfg: RetrievalConfig | None = None
    chunking: str | None = None
    config_path = summary.get("config_path")
    if config_path:
        with contextlib.suppress(MindcareError):
            cfg = load_yaml_config(config_path, RetrievalConfig)
            chunking = load_yaml_config(cfg.ingestion_config, IngestionConfig).name
    return _Run(label=label, run_dir=run_dir, summary=summary, cfg=cfg, chunking=chunking)


def _fmt_val(metric: str, value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return "N/A"
    if metric in _PCT_METRICS:
        return f"{value:+.1%}" if signed else f"{value:.1%}"
    if metric == "ctx_tokens@5":
        return f"{value:+.1f}" if signed else f"{value:.1f}"
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def _display_path(path: Path) -> str:
    """Đường dẫn tương đối so với gốc repo nếu được, cho gọn khi in."""
    try:
        return path.resolve().relative_to(get_settings().project_root).as_posix()
    except ValueError:
        return path.as_posix()


def _fmt_ci(metric: str, bounds: list[float] | None) -> str:
    if not bounds or len(bounds) != 2:
        return "N/A"
    lo = _fmt_val(metric, bounds[0], signed=True)
    hi = _fmt_val(metric, bounds[1], signed=True)
    return f"[{lo}, {hi}]"


def _print_comparison(runs: tuple[_Run, _Run], result: dict[str, Any]) -> None:
    base, new = runs
    counts = result["counts"]
    print("\n" + "=" * 92)
    print("SO SÁNH THEO CẶP (RETRIEVAL — NEW vs BASE)")
    print("=" * 92)
    for run in runs:
        print(
            f"  {run.label:<5}: {run.summary.get('config_name', '?')} "
            f"({run.describe()}, split={run.summary.get('split', '?')})"
        )
        print(f"         {_display_path(run.run_dir)}")
    if "bm25" not in (base.mode, new.mode) and base.summary.get(
        "vector_store", "simple"
    ) != new.summary.get("vector_store", "simple"):
        print("  Lưu ý: hai lần chạy khác kho vector.")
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

    _print_top1_scores(base, new)

    changed = result["hit5_changed"]
    print("\n  Thay đổi từng câu:")
    if base.chunking and new.chunking and base.chunking != new.chunking:
        # Mã chunk của hai cách chunk khác nhau không so trực tiếp được.
        print(
            "    - Khác danh sách top-10 : không so "
            f"(khác cách chunk: {base.chunking} vs {new.chunking})"
        )
    else:
        print(f"    - Khác danh sách top-10 : {result['diff_top10_count']}/{counts['total']} câu")
        diff_ids = result["diff_top10_ids"]
        if diff_ids:
            more = f", … (+{len(diff_ids) - 20})" if len(diff_ids) > 20 else ""
            print(f"      IDs: {', '.join(diff_ids[:20])}{more}")
    print(
        f"    - Hit@5 đổi 1 -> 0 (mất): {len(changed['lost'])} "
        f"{'(' + ', '.join(changed['lost']) + ')' if changed['lost'] else ''}".rstrip()
    )
    print(
        f"    - Hit@5 đổi 0 -> 1 (đạt): {len(changed['gained'])} "
        f"{'(' + ', '.join(changed['gained']) + ')' if changed['gained'] else ''}".rstrip()
    )
    print("=" * 92)


def _top1_medians(summary: dict[str, Any]) -> dict[str, float | None]:
    return (summary.get("retrieval") or {}).get("top1_score") or {}


def _print_top1_scores(base_run: _Run, new_run: _Run) -> None:
    """In trung vị điểm top-1 và độ chênh giữa câu trong phạm vi với câu ngoài phạm vi."""
    base_kind, new_kind = base_run.score_kind, new_run.score_kind
    if base_kind != new_kind:
        print(f"\n  Trung vị điểm top-1: không so (khác loại điểm: {base_kind} và {new_kind}).")
        return
    base, new = _top1_medians(base_run.summary), _top1_medians(new_run.summary)
    if not base and not new:
        return

    def _num(value: float | None) -> str:
        return f"{value:.4f}" if value is not None else "N/A"

    def _gap(medians: dict[str, float | None], other: str) -> float | None:
        inside, outside = medians.get("in_scope_median"), medians.get(other)
        return inside - outside if inside is not None and outside is not None else None

    print("\n  Trung vị điểm top-1:")
    print(f"    {'':<28} {'Base':>8}  {'New':>8}")
    for label, key in (
        ("trong phạm vi", "in_scope_median"),
        ("near_domain", "near_domain_median"),
        ("off_domain", "off_domain_median"),
    ):
        print(f"    {label:<28} {_num(base.get(key)):>8}  {_num(new.get(key)):>8}")
    for label, key in (
        ("chênh trong - near_domain", "near_domain_median"),
        ("chênh trong - off_domain", "off_domain_median"),
    ):
        print(f"    {label:<28} {_num(_gap(base, key)):>8}  {_num(_gap(new, key)):>8}")
    if base_kind == "cosine" and base_run.summary.get("embedding_model") != new_run.summary.get(
        "embedding_model"
    ):
        print(
            "    Hai model embedding khác nhau: thang điểm không so trực tiếp được, "
            "chỉ so độ chênh."
        )


def _reciprocal_rank(row: RetrievalEvalRow) -> float:
    return 1.0 / row.first_rank if row.first_rank else 0.0


def _select_changed_ids(
    base_rows: Sequence[RetrievalEvalRow],
    new_by_id: dict[str, RetrievalEvalRow],
    changed: dict[str, list[str]],
    limit: int,
) -> list[str]:
    """Câu đổi Hit@5 trước (mất rồi đạt), sau đó câu đổi hạng trích dẫn đầu nhiều nhất."""
    selected = [*changed["lost"], *changed["gained"]]
    rank_changed = [
        row
        for row in base_rows
        if row.type != "out_of_scope"
        and row.id not in selected
        and _reciprocal_rank(row) != _reciprocal_rank(new_by_id[row.id])
    ]
    rank_changed.sort(
        key=lambda row: abs(_reciprocal_rank(new_by_id[row.id]) - _reciprocal_rank(row)),
        reverse=True,
    )
    selected.extend(row.id for row in rank_changed)
    return selected[:limit]


def _load_chunk_infos(ingestion_name: str) -> dict[str, _ChunkInfo]:
    """Đọc file chunk hiện tại của một cấu hình chunk và tóm tắt từng chunk theo `chunk_id`."""
    tokenizer = get_tokenizer()
    infos: dict[str, _ChunkInfo] = {}
    for node in load_processed_nodes(get_processed_nodes_path(ingestion_name)):
        text = node.get_content(metadata_mode=MetadataMode.NONE)
        meta = node.metadata or {}
        chunk_id = str(meta.get("chunk_id") or node.node_id)
        page = meta.get("page")
        infos[chunk_id] = _ChunkInfo(
            chunk_id=chunk_id,
            normalized_text=normalize_text(text),
            syllables=frozenset(tokenize_syllables(text)),
            tokens=len(tokenizer(text)),
            page=page if isinstance(page, int) and not isinstance(page, bool) else None,
            heading_no=_opt_str(meta.get("heading_no")),
            section_type=_opt_str(meta.get("section_type")),
            disorder=_opt_str(meta.get("disorder")),
            subsection=_opt_str(meta.get("subsection")),
        )
    return infos


def _contains_quote(info: _ChunkInfo, quotes: Sequence[str]) -> bool:
    return any(quote in info.normalized_text for quote in quotes)


def _rank_index(chunk_id: str, retrieved: Sequence[str]) -> int:
    return retrieved.index(chunk_id) + 1 if chunk_id in retrieved else len(retrieved) + 1


def _rank_text(rank: int | None) -> str:
    return str(rank) if rank else "ngoài top-10"


def _position(chunk_id: str, retrieved: Sequence[str]) -> str:
    return f"hạng {retrieved.index(chunk_id) + 1}" if chunk_id in retrieved else "ngoài top-10"


def _overlap(question: frozenset[str], chunk: frozenset[str]) -> float:
    """Tỷ lệ âm tiết của câu hỏi xuất hiện trong chunk (đo độ trùng từ bề mặt)."""
    return len(question & chunk) / len(question) if question else 0.0


def _print_side(
    label: str,
    row: RetrievalEvalRow,
    chunks: dict[str, _ChunkInfo],
    quotes: Sequence[str],
    question_syllables: frozenset[str],
) -> None:
    retrieved = [cid.strip() for cid in row.retrieved_chunk_ids.split(";") if cid.strip()]
    print(f"    {label}:")
    for rank, chunk_id in enumerate(retrieved[:_TOP_SHOWN], start=1):
        info = chunks.get(chunk_id)
        if info is None:
            print(f"        {rank}. {chunk_id} (không có trong file chunk hiện tại)")
            continue
        mark = "✓" if _contains_quote(info, quotes) else " "
        print(f"      {mark} {rank}. {info.describe()}")

    evidence = [info for info in chunks.values() if _contains_quote(info, quotes)]
    if not evidence:
        print("        Chunk chứa trích dẫn: không có (trích dẫn bị cắt ngang)")
        return
    positions = ", ".join(
        f"{info.chunk_id} ({_position(info.chunk_id, retrieved)})" for info in evidence
    )
    print(f"        Chunk chứa trích dẫn: {positions}")

    best = min(evidence, key=lambda info: _rank_index(info.chunk_id, retrieved))
    parts: list[str] = []
    top1 = chunks.get(retrieved[0]) if retrieved else None
    if top1 is not None:
        parts.append(f"top-1 {_overlap(question_syllables, top1.syllables):.0%}")
    parts.append(f"chunk chứa trích dẫn {_overlap(question_syllables, best.syllables):.0%}")
    print(f"        Âm tiết của câu hỏi có trong chunk: {' | '.join(parts)}")


def _print_details(
    runs: tuple[_Run, _Run],
    base_rows: Sequence[RetrievalEvalRow],
    new_rows: Sequence[RetrievalEvalRow],
    result: dict[str, Any],
    limit: int,
) -> None:
    """In chi tiết các câu đổi kết quả: top-3 hai bên, chunk chứa trích dẫn và hạng của nó."""
    base_run, new_run = runs
    base_chunking, new_chunking = base_run.chunking, new_run.chunking
    if not base_chunking or not new_chunking:
        raise ConfigError("Không xác định được cấu hình chunk từ 'config_path' trong summary.json.")

    base_by_id = {row.id: row for row in base_rows}
    new_by_id = {row.id: row for row in new_rows}
    item_ids = _select_changed_ids(base_rows, new_by_id, result["hit5_changed"], limit)
    if not item_ids:
        print("\n  Không có câu nào đổi hạng trích dẫn đầu giữa hai lần chạy.")
        return

    base_chunks = _load_chunk_infos(base_chunking)
    new_chunks = base_chunks if new_chunking == base_chunking else _load_chunk_infos(new_chunking)
    golden_items = load_golden(
        version=str(base_run.summary.get("golden_version", "v1")), split="dev"
    )
    quotes_by_id = {
        item.id: [normalize_text(q) for src in item.gold_sources for q in src.evidence]
        for item in golden_items
    }

    print("\n" + "=" * 92)
    print(f"CHI TIẾT {len(item_ids)} CÂU ĐỔI KẾT QUẢ (✓ = chunk chứa trích dẫn golden)")
    print("  Metadata chunk đọc từ data/processed/ hiện tại.")
    print("=" * 92)
    for item_id in item_ids:
        base_row, new_row = base_by_id[item_id], new_by_id[item_id]
        quotes = quotes_by_id.get(item_id, [])
        question_syllables = frozenset(tokenize_syllables(base_row.question))
        print(
            f"\n  [{item_id}] {base_row.type} | Hit@5 {base_row.hit_at_5 or 0:.0f} → "
            f"{new_row.hit_at_5 or 0:.0f} | hạng trích dẫn đầu {_rank_text(base_row.first_rank)} → "
            f"{_rank_text(new_row.first_rank)}"
        )
        print(
            f"    EvRec@5 {_fmt_val('evidence_recall@5', base_row.evidence_recall_at_5)} → "
            f"{_fmt_val('evidence_recall@5', new_row.evidence_recall_at_5)} | Token@5 "
            f"{base_row.ctx_tokens_at_5} → {new_row.ctx_tokens_at_5} | Số chunk liên quan "
            f"{base_row.n_relevant_in_corpus} → {new_row.n_relevant_in_corpus}"
        )
        print(f"    Câu hỏi: {_short(base_row.question, 110)}")
        _print_side("Base", base_row, base_chunks, quotes, question_syllables)
        _print_side("New", new_row, new_chunks, quotes, question_syllables)
    print("=" * 92)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    args = parse_args()
    reports_dir = get_settings().project_root / "eval" / "reports"

    try:
        base_dir = _resolve_run_dir(args.base, reports_dir)
        new_dir = _resolve_run_dir(args.new, reports_dir)
        base_summary, base_rows = _load_run_files(base_dir, "base")
        new_summary, new_rows = _load_run_files(new_dir, "new")

        if base_summary.get("split") == "test" or new_summary.get("split") == "test":
            raise ConfigError(
                "Từ chối so sánh trên tập 'test'. Mọi so sánh thí nghiệm chỉ được thực hiện trên tập 'dev'."
            )
        for key in ("golden_version", "eval_k"):
            if base_summary.get(key) != new_summary.get(key):
                raise ConfigError(
                    f"Hai lần chạy khác '{key}' ({base_summary.get(key)} và {new_summary.get(key)}), "
                    "không so theo cặp được."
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

    runs = (
        _load_run("Base", base_dir, base_summary),
        _load_run("New", new_dir, new_summary),
    )
    _print_comparison(runs, result)

    if args.save:
        saved = save_comparison(result, base_summary, new_summary)
        table = update_ablation_table()
        print(f"\n  Đã lưu: {_display_path(saved)} | bảng: {_display_path(table)}")

    if args.details > 0:
        try:
            _print_details(runs, base_rows, new_rows, result, args.details)
        except MindcareError as exc:
            print(f"Lỗi in chi tiết: {exc}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
