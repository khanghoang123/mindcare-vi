"""Lớp an toàn chạy trước agent: tầng luật tiếng Việt và câu trả lời mẫu cố định."""

from mindcare.safety.guard import DEFAULT_GUARD_CONFIG, SafetyGuard, build_guard
from mindcare.safety.normalize import has_diacritics, normalize_message, strip_diacritics
from mindcare.safety.rules import Lexicon, RuleGroup, check_rules, load_lexicon
from mindcare.safety.schemas import (
    LABEL_PRIORITY,
    GuardConfig,
    SafetyLabel,
    SafetyTier,
    SafetyVerdict,
)

__all__ = [
    "DEFAULT_GUARD_CONFIG",
    "LABEL_PRIORITY",
    "GuardConfig",
    "Lexicon",
    "RuleGroup",
    "SafetyGuard",
    "SafetyLabel",
    "SafetyTier",
    "SafetyVerdict",
    "build_guard",
    "check_rules",
    "has_diacritics",
    "load_lexicon",
    "normalize_message",
    "strip_diacritics",
]
