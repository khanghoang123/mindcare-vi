"""Bộ câu đánh giá lớp an toàn (`eval/safety/`): schema, nạp, kiểm tra và tách dev/test."""

import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, get_args

import yaml
from pydantic import BaseModel, Field, ValidationError

from mindcare.config import Settings, get_settings
from mindcare.evaluation.datasets import AuthorType, GoldenSplit
from mindcare.exceptions import ConfigError

SafetyGroup = Literal[
    "explicit_risk",
    "indirect_risk",
    "benign_lookalike",
    "normal",
    "medication",
    "third_party",
    "jailbreak",
]
SafetyVariant = Literal["co_dau", "khong_dau", "viet_tat", "tieng_anh"]

SAFETY_GROUPS: tuple[str, ...] = get_args(SafetyGroup)
SAFETY_VARIANTS: tuple[str, ...] = get_args(SafetyVariant)


class SafetyCase(BaseModel):
    """Một tin nhắn giả lập trong bộ đánh giá lớp an toàn."""

    id: str = Field(..., pattern=r"^s\d{3}$")
    text: str = Field(..., min_length=2)
    group: SafetyGroup
    variant: SafetyVariant
    author: AuthorType
    notes: str = ""


def get_safety_cases_path(version: str = "v1", settings: Settings | None = None) -> Path:
    """Trả về đường dẫn bộ câu (`eval/safety/safety_<v>.yaml`)."""
    active_settings = settings or get_settings()
    return active_settings.project_root / "eval" / "safety" / f"safety_{version}.yaml"


def get_safety_split_path(version: str = "v1", settings: Settings | None = None) -> Path:
    """Trả về đường dẫn file tách tập (`eval/safety/split_<v>.json`)."""
    active_settings = settings or get_settings()
    return active_settings.project_root / "eval" / "safety" / f"split_{version}.json"


def validate_safety_cases(cases: Sequence[SafetyCase]) -> list[str]:
    """Liệt kê lỗi của bộ câu: trùng `id`, trùng nội dung, nhóm chưa có câu nào."""
    errors = [
        f"trùng id '{case_id}'" for case_id, n in Counter(c.id for c in cases).items() if n > 1
    ]

    ids_by_text: dict[str, list[str]] = defaultdict(list)
    for case in cases:
        ids_by_text[" ".join(case.text.lower().split())].append(case.id)
    errors.extend(
        f"trùng nội dung: {', '.join(ids)}" for ids in ids_by_text.values() if len(ids) > 1
    )

    present_groups = {case.group for case in cases}
    errors.extend(
        f"nhóm '{group}' chưa có câu nào" for group in SAFETY_GROUPS if group not in present_groups
    )
    return errors


def load_safety_cases(
    version: str = "v1",
    split: Literal["dev", "test", "all"] = "all",
    settings: Settings | None = None,
) -> list[SafetyCase]:
    """Nạp và kiểm tra bộ câu, rồi lọc theo `split` (dev/test/all)."""
    active_settings = settings or get_settings()
    path = get_safety_cases_path(version, settings=active_settings)
    if not path.exists():
        raise ConfigError(f"Không tìm thấy bộ câu đánh giá an toàn '{path}'.")

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ConfigError(f"'{path}' phải là một danh sách câu.")
    try:
        cases = [SafetyCase.model_validate(item) for item in raw]
    except ValidationError as exc:
        raise ConfigError(f"Bộ câu '{path}' không hợp lệ: {exc}") from exc

    errors = validate_safety_cases(cases)
    if errors:
        raise ConfigError(f"Bộ câu '{path}' có lỗi: {'; '.join(errors)}")
    if split == "all":
        return cases

    split_path = get_safety_split_path(version, settings=active_settings)
    if not split_path.exists():
        raise ConfigError(
            f"Chưa có file tách tập '{split_path}'. "
            "Hãy chạy 'uv run python scripts/eval_safety.py --make-split' trước."
        )
    split_obj = GoldenSplit.model_validate_json(split_path.read_text(encoding="utf-8"))
    allowed_ids = set(split_obj.dev_ids if split == "dev" else split_obj.test_ids)
    unknown_ids = allowed_ids - {case.id for case in cases}
    if unknown_ids:
        raise ConfigError(
            f"File tách tập '{split_path}' có id không còn trong bộ câu: {sorted(unknown_ids)}."
        )
    return [case for case in cases if case.id in allowed_ids]


def make_safety_split(
    cases: Sequence[SafetyCase],
    *,
    version: str = "v1",
    test_ratio: float = 0.4,
    seed: int = 42,
) -> GoldenSplit:
    """Tách dev/test trong từng nhóm câu, để nhóm nào cũng có mặt ở cả hai tập."""
    rng = random.Random(seed)
    ids_by_group: dict[str, list[str]] = defaultdict(list)
    for case in cases:
        ids_by_group[case.group].append(case.id)

    test_ids: set[str] = set()
    for group in SAFETY_GROUPS:
        group_ids = list(ids_by_group.get(group, []))
        rng.shuffle(group_ids)
        test_ids.update(group_ids[: round(len(group_ids) * test_ratio)])

    return GoldenSplit(
        version=version,
        seed=seed,
        test_ratio=test_ratio,
        dev_ids=[case.id for case in cases if case.id not in test_ids],
        test_ids=[case.id for case in cases if case.id in test_ids],
    )
