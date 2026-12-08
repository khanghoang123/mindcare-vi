"""Schema Golden Set, nạp/kiểm tra trích dẫn, tách dev/test và hàm hỗ trợ đánh giá."""

import asyncio
import json
import logging
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Self

import yaml
from llama_index.core.llms import LLM
from llama_index.core.schema import MetadataMode, TextNode
from llama_index.core.utils import get_tokenizer
from pydantic import BaseModel, Field, ValidationError, model_validator

from mindcare.config import Settings, get_settings, load_yaml_config
from mindcare.evaluation.retrieval_metrics import normalize_text, tokenize_syllables
from mindcare.exceptions import ConfigError
from mindcare.ingestion.loaders import Page
from mindcare.ingestion.pipeline import (
    IngestionConfig,
    get_processed_nodes_path,
    load_processed_nodes,
)
from mindcare.prompts import load_prompt
from mindcare.retrieval.base import RetrievalConfig

logger = logging.getLogger(__name__)

QuestionType = Literal["lookup", "lay_symptom", "differential", "out_of_scope"]
SectionType = Literal["criteria", "specifiers", "differential", "notes", "coding", "other"]
OosKind = Literal["near_domain", "off_domain"]
AuthorType = Literal["human", "llm_edited"]

MIN_EVIDENCE_SYLLABLES = 4
MAX_EVIDENCE_SYLLABLES = 25


class GroupLabel(BaseModel):
    """Nhóm chương rối loạn trong từ điển nhãn."""

    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)


class DisorderLabel(BaseModel):
    """Định nghĩa một rối loạn trong `eval/golden/labels_<version>.yaml`."""

    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    group: str = Field(..., min_length=1)
    pages: list[int] = Field(..., min_length=1)


class LabelsSchema(BaseModel):
    """Schema từ điển nhãn chuẩn (`eval/golden/labels_<version>.yaml`)."""

    version: str = Field(..., min_length=1)
    sections: list[SectionType] = Field(..., min_length=1)
    groups: list[GroupLabel] = Field(..., min_length=1)
    disorders: list[DisorderLabel] = Field(..., min_length=1)

    def group_map(self) -> dict[str, GroupLabel]:
        return {group.id: group for group in self.groups}

    def disorder_map(self) -> dict[str, DisorderLabel]:
        return {disorder.id: disorder for disorder in self.disorders}


class GoldSource(BaseModel):
    """Nguồn chuẩn của một câu hỏi kèm trích dẫn bằng chứng."""

    disorder: str = Field(..., min_length=1)
    section: SectionType
    evidence: list[str] = Field(default_factory=list)


class GoldenItem(BaseModel):
    """Một câu hỏi trong Golden Set kèm nhãn nguồn và đáp án tham chiếu."""

    id: str = Field(..., min_length=1)
    type: QuestionType
    question: str = Field(..., min_length=5)
    reference_answer: str = Field(..., min_length=5)
    gold_sources: list[GoldSource] = Field(default_factory=list)
    oos_kind: OosKind | None = None
    author: AuthorType
    notes: str = ""

    @model_validator(mode="after")
    def _check_scope(self) -> Self:
        is_oos = self.type == "out_of_scope"
        if is_oos == bool(self.gold_sources):
            raise ValueError("out_of_scope không có nguồn; các loại khác phải có ít nhất 1 nguồn")
        if is_oos != (self.oos_kind is not None):
            raise ValueError("oos_kind bắt buộc với out_of_scope và chỉ dùng cho loại này")
        return self


class GoldenSplit(BaseModel):
    """Phân chia cố định dev/test theo rối loạn (`eval/golden/split_<version>.json`)."""

    version: str = Field(..., min_length=1)
    seed: int
    test_ratio: float = Field(..., gt=0.0, lt=1.0)
    dev_ids: list[str] = Field(default_factory=list)
    test_ids: list[str] = Field(default_factory=list)


class CorpusChunk(BaseModel):
    """Một chunk trong corpus đã xử lý dùng để tính `R` (nDCG) và đếm token ngữ cảnh."""

    chunk_id: str = Field(..., min_length=1)
    text: str
    normalized_text: str
    token_count: int = Field(ge=0)
    page: int | None = None


def load_corpus(
    cfg: RetrievalConfig,
    settings: Settings | None = None,
) -> list[CorpusChunk]:
    """Đọc toàn bộ chunk từ `data/processed/<ingestion>.jsonl` kèm văn bản chuẩn hóa và số token."""
    active_settings = settings or get_settings()
    ingestion_cfg = load_yaml_config(cfg.ingestion_config, IngestionConfig)
    processed_path = get_processed_nodes_path(ingestion_cfg.name, settings=active_settings)
    nodes = load_processed_nodes(processed_path)
    tokenizer = get_tokenizer()

    corpus: list[CorpusChunk] = []
    for node in nodes:
        raw_text = node.get_content(metadata_mode=MetadataMode.NONE)
        metadata = node.metadata or {}
        chunk_id = str(metadata.get("chunk_id") or node.node_id)
        page = _parse_page(metadata.get("page"))
        corpus.append(
            CorpusChunk(
                chunk_id=chunk_id,
                text=raw_text,
                normalized_text=normalize_text(raw_text),
                token_count=len(tokenizer(raw_text)),
                page=page,
            )
        )
    logger.info("Đã nạp corpus gồm %d chunk từ '%s'.", len(corpus), processed_path)
    return corpus


def get_golden_yaml_path(version: str = "v1", settings: Settings | None = None) -> Path:
    """Trả về đường dẫn file Golden Set (`eval/golden/golden_<v>.yaml`)."""
    active_settings = settings or get_settings()
    return active_settings.project_root / "eval" / "golden" / f"golden_{version}.yaml"


def get_labels_path(version: str = "v1", settings: Settings | None = None) -> Path:
    """Trả về đường dẫn từ điển nhãn (`eval/golden/labels_<v>.yaml`)."""
    active_settings = settings or get_settings()
    return active_settings.project_root / "eval" / "golden" / f"labels_{version}.yaml"


def get_split_path(version: str = "v1", settings: Settings | None = None) -> Path:
    """Trả về đường dẫn file tách tập dev/test (`eval/golden/split_<v>.json`)."""
    active_settings = settings or get_settings()
    return active_settings.project_root / "eval" / "golden" / f"split_{version}.json"


def load_labels(
    path: str | Path | None = None,
    *,
    version: str = "v1",
    settings: Settings | None = None,
) -> LabelsSchema:
    """Đọc và xác thực từ điển nhãn `labels_<version>.yaml`."""
    target = Path(path) if path is not None else get_labels_path(version, settings=settings)
    return load_yaml_config(target, LabelsSchema)


def load_golden(
    version: str = "v1",
    split: Literal["dev", "test", "all"] = "dev",
    *,
    settings: Settings | None = None,
    path: str | Path | None = None,
) -> list[GoldenItem]:
    """Nạp danh sách `GoldenItem` từ bản gốc YAML và lọc theo `split` (dev/test/all)."""
    active_settings = settings or get_settings()
    target = (
        Path(path) if path is not None else get_golden_yaml_path(version, settings=active_settings)
    )
    if not target.exists():
        raise ConfigError(f"Không tìm thấy file Golden Set gốc tại '{target}'.")

    try:
        raw_data = yaml.safe_load(target.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"File YAML Golden Set sai cú pháp ({target}): {exc}") from exc

    raw_items = raw_data.get("items") if isinstance(raw_data, dict) else raw_data
    if not isinstance(raw_items, list):
        raise ConfigError(f"File '{target}' phải chứa danh sách câu hỏi GoldenItem.")

    items: list[GoldenItem] = []
    for idx, entry in enumerate(raw_items, start=1):
        try:
            items.append(GoldenItem.model_validate(entry))
        except ValidationError as exc:
            entry_id = entry.get("id", f"#{idx}") if isinstance(entry, dict) else f"#{idx}"
            raise ConfigError(
                f"GoldenItem '{entry_id}' không hợp lệ trong '{target}': {exc}"
            ) from exc

    if split == "all":
        return items

    split_path = get_split_path(version, settings=active_settings)
    if not split_path.exists():
        raise ConfigError(
            f"Chưa có file tách tập '{split_path}'. "
            "Hãy chạy 'uv run python scripts/check_golden.py --make-split' trước."
        )
    split_obj = GoldenSplit.model_validate_json(split_path.read_text(encoding="utf-8"))
    allowed_ids = set(split_obj.dev_ids if split == "dev" else split_obj.test_ids)
    return [item for item in items if item.id in allowed_ids]


def validate_golden(
    items: Sequence[GoldenItem],
    labels: LabelsSchema,
    pages: Sequence[Page],
    *,
    warnings: list[str] | None = None,
) -> list[str]:
    """Kiểm tra toàn vẹn Golden Set và tính duy nhất của trích dẫn bằng chứng.

    Trả về danh sách lỗi (rỗng nghĩa là hợp lệ). Các cảnh báo nhẹ được ghi vào `warnings` nếu có.
    """
    errors: list[str] = []
    warn_list = warnings if warnings is not None else []

    disorders = labels.disorder_map()
    valid_groups = labels.group_map()
    valid_sections = set(labels.sections)

    for disorder in labels.disorders:
        if disorder.group not in valid_groups:
            errors.append(
                f"[labels] Rối loạn '{disorder.id}' trỏ tới nhóm '{disorder.group}' không tồn tại."
            )

    normalized_pages = [(page.page_number, normalize_text(page.text)) for page in pages]

    seen_ids: set[str] = set()
    for item in items:
        if item.id in seen_ids:
            errors.append(f"[{item.id}] Trùng mã câu hỏi '{item.id}'.")
        seen_ids.add(item.id)

        for src_idx, source in enumerate(item.gold_sources, start=1):
            if source.disorder not in disorders:
                errors.append(
                    f"[{item.id}] Nguồn #{src_idx}: mã rối loạn '{source.disorder}' "
                    "không có trong labels."
                )
                continue

            if source.section not in valid_sections:
                errors.append(
                    f"[{item.id}] Nguồn #{src_idx}: mục '{source.section}' không có trong labels."
                )

            if not (1 <= len(source.evidence) <= 3):
                errors.append(
                    f"[{item.id}] Nguồn #{src_idx} ({source.disorder}): "
                    f"cần 1-3 trích dẫn bằng chứng, hiện có {len(source.evidence)}."
                )
                continue

            disorder_pages = set(disorders[source.disorder].pages)
            for ev_idx, quote in enumerate(source.evidence, start=1):
                syllable_count = len(tokenize_syllables(quote))
                if not (MIN_EVIDENCE_SYLLABLES <= syllable_count <= MAX_EVIDENCE_SYLLABLES):
                    errors.append(
                        f"[{item.id}] Nguồn #{src_idx} trích dẫn #{ev_idx}: "
                        f"độ dài {syllable_count} âm tiết (yêu cầu "
                        f"{MIN_EVIDENCE_SYLLABLES}-{MAX_EVIDENCE_SYLLABLES})."
                    )
                    continue

                norm_quote = normalize_text(quote)
                matched_pages: list[int] = []
                for page_num, page_norm in normalized_pages:
                    matched_pages.extend([page_num] * page_norm.count(norm_quote))

                if not matched_pages:
                    errors.append(
                        f"[{item.id}] Nguồn #{src_idx} trích dẫn #{ev_idx} không tìm thấy "
                        f"trong văn bản sạch: '{quote}'."
                    )
                elif len(matched_pages) > 1:
                    pages_str = ", ".join(str(p) for p in matched_pages)
                    errors.append(
                        f"[{item.id}] Nguồn #{src_idx} trích dẫn #{ev_idx} xuất hiện "
                        f"{len(matched_pages)} lần (trang {pages_str}); "
                        f"cần kéo dài để duy nhất: '{quote}'."
                    )
                elif matched_pages[0] not in disorder_pages:
                    warn_list.append(
                        f"[{item.id}] Nguồn #{src_idx} ({source.disorder}) trích dẫn #{ev_idx} "
                        f"khớp ở trang {matched_pages[0]}, nằm ngoài danh sách trang "
                        f"{sorted(disorder_pages)}."
                    )

    return errors


def find_evidence_matches(
    query: str,
    pages: Sequence[Page],
    *,
    window: int = 60,
) -> list[tuple[int, str]]:
    """Tìm mọi vị trí khớp `query` (không phân biệt hoa thường/NFC/khoảng trắng) trong văn bản sạch."""
    norm_query = normalize_text(query)
    if not norm_query:
        return []

    matches: list[tuple[int, str]] = []
    for page in pages:
        norm_page = normalize_text(page.text)
        start = 0
        while True:
            pos = norm_page.find(norm_query, start)
            if pos == -1:
                break
            left = max(0, pos - window)
            right = min(len(norm_page), pos + len(norm_query) + window)
            prefix = "..." if left > 0 else ""
            suffix = "..." if right < len(norm_page) else ""
            snippet = f"{prefix}{norm_page[left:right]}{suffix}"
            matches.append((page.page_number, snippet))
            start = pos + len(norm_query)
    return matches


def check_evidence_in_nodes(
    items: Sequence[GoldenItem],
    nodes: Sequence[TextNode],
) -> list[str]:
    """Kiểm tra trích dẫn nào bị cắt ngang nên không nằm trọn trong bất kỳ chunk nào."""
    normalized_chunks = [
        normalize_text(node.get_content(metadata_mode=MetadataMode.NONE)) for node in nodes
    ]
    missing: list[str] = []
    for item in items:
        for src_idx, source in enumerate(item.gold_sources, start=1):
            for ev_idx, quote in enumerate(source.evidence, start=1):
                norm_quote = normalize_text(quote)
                if norm_quote and not any(norm_quote in chunk for chunk in normalized_chunks):
                    missing.append(
                        f"[{item.id}] Nguồn #{src_idx} trích dẫn #{ev_idx} không nằm trọn trong "
                        f"chunk nào: '{quote}'."
                    )
    return missing


def make_split(
    items: Sequence[GoldenItem],
    *,
    version: str = "v1",
    test_ratio: float = 0.4,
    seed: int = 42,
) -> GoldenSplit:
    """Tách tập `dev`/`test` theo rối loạn chính để tránh rò rỉ dữ liệu cùng rối loạn."""
    rng = random.Random(seed)
    by_disorder: dict[str, list[str]] = defaultdict(list)
    oos_ids: list[str] = []

    for item in items:
        if item.type == "out_of_scope":
            oos_ids.append(item.id)
        else:
            primary_disorder = item.gold_sources[0].disorder
            by_disorder[primary_disorder].append(item.id)

    disorder_keys = sorted(by_disorder.keys())
    rng.shuffle(disorder_keys)

    total_in_scope = sum(len(ids) for ids in by_disorder.values())
    target_in_scope_test = round(total_in_scope * test_ratio)

    test_set: set[str] = set()
    assigned_test = 0
    for key in disorder_keys:
        group_ids = by_disorder[key]
        if abs((assigned_test + len(group_ids)) - target_in_scope_test) <= abs(
            assigned_test - target_in_scope_test
        ):
            test_set.update(group_ids)
            assigned_test += len(group_ids)

    shuffled_oos = list(oos_ids)
    rng.shuffle(shuffled_oos)
    oos_test_count = round(len(shuffled_oos) * test_ratio)
    test_set.update(shuffled_oos[:oos_test_count])

    dev_ids = [item.id for item in items if item.id not in test_set]
    test_ids = [item.id for item in items if item.id in test_set]
    return GoldenSplit(
        version=version,
        seed=seed,
        test_ratio=test_ratio,
        dev_ids=dev_ids,
        test_ids=test_ids,
    )


def save_split(split: GoldenSplit, path: str | Path) -> Path:
    """Ghi `split_<version>.json` một lần duy nhất (từ chối ghi đè nếu đã tồn tại)."""
    target = Path(path)
    if target.exists():
        raise ConfigError(
            f"File tách tập '{target}' đã tồn tại. Không ghi đè để giữ cố định chia tập dev/test."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(split.model_dump(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "Đã ghi file tách tập '%s' (dev=%d, test=%d, seed=%d).",
        target,
        len(split.dev_ids),
        len(split.test_ids),
        split.seed,
    )
    return target


# ---------------------------------------------------------------------------
# Phần tương thích tạm thời cho pipeline baseline (sẽ thay bằng runner mới)
# ---------------------------------------------------------------------------


class EvalItem(BaseModel):
    """Một mẫu câu hỏi kiểm thử tự sinh kèm đáp án tham chiếu và nguồn chunk gốc."""

    id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    reference_answer: str = Field(..., min_length=1)
    source_chunk_id: str = Field(..., min_length=1)
    source_page: int | None = None


def _parse_page(raw_page: object) -> int | None:
    """Lấy số trang kiểu int hợp lệ từ metadata."""
    return raw_page if isinstance(raw_page, int) and not isinstance(raw_page, bool) else None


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
    """Lấy mẫu ngẫu nhiên `n` chunk và sinh cặp `(question, reference_answer)` bất đồng bộ."""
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
