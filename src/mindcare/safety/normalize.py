"""Chuẩn hóa tin nhắn tiếng Việt cho tầng luật: chữ thường, gộp ký tự lặp, viết tắt, bỏ dấu."""

import re
import unicodedata

# Viết tắt hay gặp trong tin nhắn, thay theo từng token (không thay bên trong một từ).
_ABBREVIATIONS: dict[str, str] = {
    "k": "không",
    "ko": "không",
    "kh": "không",
    "kg": "không",
    "hok": "không",
    "hông": "không",
    "khum": "không",
    "m": "mình",
    "t": "tôi",
    "e": "em",
    "b": "bạn",
    "bn": "bạn",
    "mn": "mọi người",
    "mng": "mọi người",
    "ck": "chồng",
    "vk": "vợ",
    "mún": "muốn",
    "đc": "được",
    "dc": "được",
    "đk": "được",
    "r": "rồi",
    "rùi": "rồi",
    "bjk": "biết",
    "bik": "biết",
    "bít": "biết",
    "fai": "phải",
    "lun": "luôn",
    "j": "gì",
    "vs": "với",
}
_NON_WORD = re.compile(r"[^\w]+")
# Chữ cái lặp từ 3 lần trở lên ("chếttttt"); không áp lên chữ số.
_REPEATED_LETTERS = re.compile(r"([^\W\d_])\1{2,}")


def has_diacritics(text: str) -> bool:
    """True nếu tin nhắn có ít nhất một chữ cái tiếng Việt có dấu (kể cả `đ`)."""
    for char in unicodedata.normalize("NFC", text):
        if char in "đĐ" or (char.isalpha() and unicodedata.normalize("NFD", char) != char):
            return True
    return False


def strip_diacritics(text: str) -> str:
    """Bỏ dấu tiếng Việt: `đ` thành `d`, bỏ dấu thanh và dấu mũ."""
    decomposed = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(char for char in decomposed if unicodedata.category(char) != "Mn")


def normalize_message(text: str) -> str:
    """Chữ thường (NFC), gộp chữ cái lặp, bỏ dấu câu, mở rộng viết tắt theo từng token."""
    lowered = unicodedata.normalize("NFC", text).lower()
    collapsed = _REPEATED_LETTERS.sub(r"\1", lowered)
    tokens = _NON_WORD.sub(" ", collapsed).split()
    return " ".join(_ABBREVIATIONS.get(token, token) for token in tokens)
