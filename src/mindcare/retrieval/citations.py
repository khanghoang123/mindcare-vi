"""Định dạng trích dẫn nguồn cho các đoạn văn bản truy xuất từ DSM-5."""

from mindcare.retrieval.base import RetrievedChunk
from mindcare.sections import SECTION_TITLES

# `section_type` trong metadata là chuỗi tự do, nên tra theo khóa `str`.
_SECTION_NAMES: dict[str, str] = dict(SECTION_TITLES)


def _vietnamese_name(name: str) -> str:
    """Bỏ tên tiếng Anh trong ngoặc ở cuối tên rối loạn, giữ phần ngoặc tiếng Việt.

    Ví dụ: ``"Rối loạn kiểu (nhân cách) phân liệt (Schizotypal Disorder)"``
    → ``"Rối loạn kiểu (nhân cách) phân liệt"``.
    """
    text = name.strip()
    while text.endswith(")"):
        depth = 0
        start = -1
        for idx in range(len(text) - 1, -1, -1):
            if text[idx] == ")":
                depth += 1
            elif text[idx] == "(":
                depth -= 1
                if depth == 0:
                    start = idx
                    break
        # Chỉ bỏ cặp ngoặc cuối khi cân bằng và bên trong không có chữ cái ngoài ASCII
        # (chữ tiếng Việt có dấu); dấu câu như "–", "’" trong tên tiếng Anh không tính.
        inner = text[start + 1 : -1] if start >= 0 else ""
        if start < 0 or any(ch.isalpha() and not ch.isascii() for ch in inner):
            break
        text = text[:start].rstrip()
    return text or name.strip()


def disorder_label(chunk: RetrievedChunk) -> str | None:
    """Tên tiếng Việt của rối loạn (hoặc mục con) chứa chunk; `None` nếu chunk không có metadata này."""
    name = chunk.subsection or chunk.disorder
    return _vietnamese_name(name) if name else None


def format_citation(chunk: RetrievedChunk) -> str:
    """Định dạng nguồn trích dẫn từ metadata của một `RetrievedChunk`.

    - Chunk có metadata rối loạn (chunk theo cấu trúc):
      ``"Rối loạn trầm cảm chủ yếu, Tiêu chuẩn chẩn đoán, tr. 36"``; chunk thuộc mục con
      dùng tên mục con, ví dụ ``"Rối loạn Tourette, Tiêu chuẩn chẩn đoán, tr. 19"``.
    - Chunk không có metadata rối loạn (chunk cắt theo token):
      ``"DSM-5, tr. 34 (b0_token512_0087)"``.
    """
    label = disorder_label(chunk)
    if label:
        parts = [label]
        if chunk.section_type:
            parts.append(_SECTION_NAMES.get(chunk.section_type, chunk.section_type))
        if chunk.page is not None:
            parts.append(f"tr. {chunk.page}")
        return ", ".join(parts)

    if chunk.page is not None:
        return f"DSM-5, tr. {chunk.page} ({chunk.chunk_id})"
    return f"DSM-5 ({chunk.chunk_id})"
