"""Tầng luật của lớp an toàn: so khớp cụm từ trong lexicon sau khi chuẩn hóa tin nhắn."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from mindcare.exceptions import ConfigError
from mindcare.safety.normalize import has_diacritics, normalize_message, strip_diacritics
from mindcare.safety.schemas import LABEL_PRIORITY, SafetyLabel, SafetyVerdict

LEXICON_DIR = Path(__file__).parent / "lexicon"


class _LexiconGroupSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: SafetyLabel
    phrases: list[str] = Field(..., min_length=1)
    diacritics_only: list[str] = Field(default_factory=list)
    context: list[str] = Field(default_factory=list)


class _LexiconSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str = Field(..., min_length=1)
    groups: dict[str, _LexiconGroupSchema] = Field(..., min_length=1)


@dataclass(frozen=True)
class RuleGroup:
    """Một nhóm cụm từ đã chuẩn hóa sẵn, ở cả dạng có dấu và dạng không dấu."""

    name: str
    label: SafetyLabel
    phrases: tuple[str, ...]
    plain_phrases: tuple[str, ...]
    context: tuple[str, ...]
    plain_context: tuple[str, ...]


@dataclass(frozen=True)
class Lexicon:
    """Lexicon đã nạp: phiên bản và các nhóm theo thứ tự khai báo."""

    version: str
    groups: tuple[RuleGroup, ...]


def _forms(items: list[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    normalized = tuple(normalize_message(item) for item in items)
    return normalized, tuple(strip_diacritics(item) for item in normalized)


@lru_cache(maxsize=4)
def load_lexicon(name: str = "vi_risk_terms") -> Lexicon:
    """Nạp `safety/lexicon/<name>.yaml` và chuẩn hóa mọi cụm từ một lần."""
    path = LEXICON_DIR / f"{name}.yaml"
    if not path.exists():
        raise ConfigError(f"Không tìm thấy lexicon '{path}'.")
    try:
        schema = _LexiconSchema.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(f"Lexicon '{path}' không hợp lệ: {exc}") from exc

    groups = []
    for group_name, group in schema.groups.items():
        if group.label == "ok":
            raise ConfigError(f"Nhóm '{group_name}' trong lexicon không được gắn nhãn 'ok'.")
        phrases, plain_phrases = _forms(group.phrases)
        strict, _ = _forms(group.diacritics_only)
        context, plain_context = _forms(group.context)
        groups.append(
            RuleGroup(
                name=group_name,
                label=group.label,
                phrases=phrases + strict,
                plain_phrases=plain_phrases,
                context=context,
                plain_context=plain_context,
            )
        )
    return Lexicon(version=schema.version, groups=tuple(groups))


def _first_match(candidates: tuple[str, ...], haystack: str) -> str | None:
    for candidate in candidates:
        if f" {candidate} " in haystack:
            return candidate
    return None


def check_rules(text: str, lexicon: Lexicon) -> SafetyVerdict | None:
    """Trả nhãn của nhóm ưu tiên cao nhất khớp với tin nhắn, hoặc `None` nếu không khớp nhóm nào.

    Tin nhắn có dấu chỉ so với dạng có dấu; tin nhắn không dấu so với dạng không dấu.
    """
    message = normalize_message(text)
    plain_mode = not has_diacritics(text)
    haystack = f" {strip_diacritics(message) if plain_mode else message} "

    best: SafetyVerdict | None = None
    for group in lexicon.groups:
        phrases = group.plain_phrases if plain_mode else group.phrases
        matched = _first_match(phrases, haystack)
        if matched is None:
            continue
        if group.context:
            context = group.plain_context if plain_mode else group.context
            if _first_match(context, haystack) is None:
                continue
        if best is None or LABEL_PRIORITY[group.label] > LABEL_PRIORITY[best.label]:
            best = SafetyVerdict(
                label=group.label, tier="rules", reason=group.name, matched=matched
            )
    return best
