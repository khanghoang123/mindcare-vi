"""Chuẩn hóa và tách âm tiết văn bản tiếng Việt (dùng chung cho truy xuất và đánh giá)."""

import re
import unicodedata

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    """Chuẩn hóa văn bản tiếng Việt sang NFC, chữ thường và gộp khoảng trắng."""
    normalized = unicodedata.normalize("NFC", text).casefold()
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def tokenize_syllables(text: str) -> list[str]:
    """Tách văn bản đã chuẩn hóa thành danh sách âm tiết (đã loại dấu câu)."""
    cleaned = _PUNCT_RE.sub(" ", normalize_text(text))
    return [token for token in cleaned.split() if token]
