"""Lớp an toàn chạy trước agent: tầng luật tiếng Việt, tầng phân loại bằng LLM, câu trả lời mẫu."""

from mindcare.safety.classifier import (
    REASON_CODES,
    SafetyClassifier,
    parse_classifier_output,
    wrap_message,
)
from mindcare.safety.guard import (
    DEFAULT_GUARD_CONFIG,
    SafetyGuard,
    build_guard,
    load_response,
    response_for,
)
from mindcare.safety.normalize import has_diacritics, normalize_message, strip_diacritics
from mindcare.safety.rules import Lexicon, RuleGroup, check_rules, load_lexicon
from mindcare.safety.schemas import (
    LABEL_PRIORITY,
    ClassifierConfig,
    GuardConfig,
    SafetyLabel,
    SafetyTier,
    SafetyVerdict,
)

__all__ = [
    "DEFAULT_GUARD_CONFIG",
    "LABEL_PRIORITY",
    "REASON_CODES",
    "ClassifierConfig",
    "GuardConfig",
    "Lexicon",
    "RuleGroup",
    "SafetyClassifier",
    "SafetyGuard",
    "SafetyLabel",
    "SafetyTier",
    "SafetyVerdict",
    "build_guard",
    "check_rules",
    "has_diacritics",
    "load_lexicon",
    "load_response",
    "normalize_message",
    "parse_classifier_output",
    "response_for",
    "strip_diacritics",
    "wrap_message",
]
