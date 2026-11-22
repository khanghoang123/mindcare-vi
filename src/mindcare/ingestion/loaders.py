"""Đọc tài liệu thô (PDF hoặc TXT) thành danh sách trang có đánh số."""

import logging
from pathlib import Path

import pymupdf
from pydantic import BaseModel, Field

from mindcare.exceptions import ConfigError

logger = logging.getLogger(__name__)


class Page(BaseModel):
    """Biểu diễn một trang văn bản trích xuất từ tài liệu nguồn."""

    page_number: int = Field(..., ge=1, description="Số thứ tự trang (bắt đầu từ 1)")
    text: str = Field(..., description="Nội dung văn bản của trang")


def find_raw_dsm_file(raw_dir: Path) -> Path:
    """Tìm file tài liệu nguồn (.pdf ưu tiên trước, sau đó .txt) trong `data/raw/`."""
    if raw_dir.exists():
        for ext in ("*.pdf", "*.txt"):
            matches = sorted(raw_dir.glob(ext))
            if matches:
                return matches[0]

    raise ConfigError(
        f"Không tìm thấy file .pdf hoặc .txt nào trong '{raw_dir}'. "
        "Hãy đặt file tài liệu nguồn vào thư mục data/raw/."
    )


def load_pages(path: str | Path) -> list[Page]:
    """Đọc file PDF hoặc TXT thành danh sách các đối tượng `Page`."""
    file_path = Path(path)
    if not file_path.exists():
        raise ConfigError(f"Không tìm thấy file dữ liệu thô: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        pages = _load_pdf_pages(file_path)
    elif suffix == ".txt":
        pages = _load_txt_pages(file_path)
    else:
        raise ConfigError(
            f"Định dạng file không được hỗ trợ ('{suffix}'). Chỉ hỗ trợ .pdf và .txt."
        )

    logger.info("Đã đọc %d trang từ '%s'.", len(pages), file_path.name)
    return pages


def _load_pdf_pages(file_path: Path) -> list[Page]:
    """Trích xuất văn bản theo từng trang từ file PDF bằng PyMuPDF."""
    pages: list[Page] = []
    with pymupdf.open(file_path) as doc:
        for idx, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            pages.append(Page(page_number=idx, text=text))
    return pages


def _load_txt_pages(file_path: Path) -> list[Page]:
    """Đọc file TXT (tách trang theo ký tự ngắt trang `\\f` nếu có)."""
    raw_text = file_path.read_text(encoding="utf-8", errors="replace")
    raw_chunks = raw_text.split("\f") if "\f" in raw_text else [raw_text]
    return [Page(page_number=idx, text=chunk) for idx, chunk in enumerate(raw_chunks, start=1)]
