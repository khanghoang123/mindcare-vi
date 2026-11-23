"""Làm sạch văn bản thô: xóa watermark StuDocu, xóa số trang rời, nối dòng, chuẩn hóa NFC."""

import logging
import re
import unicodedata

from mindcare.ingestion.loaders import Page

logger = logging.getLogger(__name__)

# Các mẫu watermark, email cá nhân và tiêu đề lặp cần loại bỏ hoàn toàn
WATERMARK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"lOMoARcPSD\|\d+", re.IGNORECASE),
    re.compile(r"Downloaded\s+by\s+.*", re.IGNORECASE),
    re.compile(
        r"Studocu\s+is\s+not\s+sponsored\s+or\s+endorsed\s+by\s+any\s+college\s+or\s+university.*",
        re.IGNORECASE,
    ),
    re.compile(r"^\s*\(?\s*TÀI\s+LIỆU\s+SỬ\s+DỤNG\s+NỘI\s+BỘ\s*\)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*\(?\s*LƯU\s+HÀNH\s+NỘI\s+BỘ\s*\)?\s*$", re.IGNORECASE),
    # Trang bìa do StuDocu tự chèn (tên tài liệu trên StuDocu + tên môn học)
    re.compile(r"^.*\(StuDocu\s+University\)\s*$", re.IGNORECASE),
    re.compile(r"^\s*DSM-5\s+sách\s+tiếng\s+việt\s*$", re.IGNORECASE),
)

# Dòng chỉ chứa số trang đứng riêng lẻ (ví dụ: "12", "- 12 -", "Trang 12")
_STANDALONE_PAGE_NUM_RE = re.compile(
    r"^\s*(?:-\s*)?(?:trang\s+)?\d{1,4}(?:\s*-)?\s*$",
    re.IGNORECASE,
)

# Dòng bắt đầu bằng ký hiệu danh sách hoặc đề mục (không được nối gộp vào dòng trên)
_LIST_OR_HEADING_START_RE = re.compile(
    r"^(?:"
    r"[A-ZĐ]\.\s+"  # Tiêu chuẩn A. B. C.
    r"|(?:Tiêu\s+chuẩn|Chẩn\s+đoán|Hướng\s+dẫn|Mã\s+số|Ghi\s+chú|Biệt\s+định)\b"
    r"|\d{1,2}[\.\)]\s+"  # 1. 2. 1) 2)
    r"|[a-zđ][\.\)]\s+"  # a. b. a) b)
    r"|\([0-9a-zđ]+\)\s+"  # (1) (a)
    r"|[-•+*–—]\s+"  # Gạch đầu dòng
    r")"
)

# Dấu kết thúc câu ở cuối dòng trước
_SENTENCE_END_RE = re.compile(r"[.!?:;”\"'\)\]]$")

# Dòng tiếp theo bắt đầu bằng chữ cái thường tiếng Việt (dấu hiệu bị ngắt dòng giữa câu)
_LOWERCASE_START_RE = re.compile(
    r"^[a-zàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]"
)


def _is_watermark_or_noise(line: str) -> bool:
    """Kiểm tra dòng có phải là watermark hoặc số trang đứng lẻ không."""
    if _STANDALONE_PAGE_NUM_RE.match(line):
        return True
    return any(pattern.search(line) for pattern in WATERMARK_PATTERNS)


def _strip_inline_watermarks(line: str) -> str:
    """Xóa các cụm watermark bị dính liền trên cùng dòng với văn bản thật."""
    cleaned = line
    for pattern in WATERMARK_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    return re.sub(r"[ \t]+", " ", cleaned).strip()


def _should_merge_lines(prev_line: str, next_line: str) -> bool:
    """Quyết định xem `next_line` có phải là phần bị ngắt giữa câu của `prev_line` không."""
    if not prev_line or not next_line:
        return False
    # Không nối nếu dòng trước là tiêu đề viết IN HOA toàn bộ
    if prev_line.isupper() and len(prev_line) > 3:
        return False
    # Không nối nếu dòng trước đã kết thúc bằng dấu chấm câu / dấu hai chấm
    if _SENTENCE_END_RE.search(prev_line):
        return False
    # Không nối nếu dòng sau là một mục danh sách hoặc tiêu chuẩn mới
    if _LIST_OR_HEADING_START_RE.match(next_line):
        return False
    # Nối nếu dòng sau bắt đầu bằng chữ thường
    return bool(_LOWERCASE_START_RE.match(next_line))


def clean_page(text: str) -> str:
    """Làm sạch văn bản của một trang đơn lẻ."""
    if not text:
        return ""

    # 1. Chuẩn hóa Unicode về dạng dựng sẵn NFC
    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")

    # 2. Lọc bỏ dòng watermark, số trang rời và khoảng trắng thừa
    filtered_lines: list[str] = []
    for raw_line in normalized.split("\n"):
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line:
            filtered_lines.append("")
            continue
        if _is_watermark_or_noise(line):
            continue
        line = _strip_inline_watermarks(line)
        if not line or _is_watermark_or_noise(line):
            continue
        filtered_lines.append(line)

    # 3. Nối các dòng bị ngắt giữa câu
    merged_lines: list[str] = []
    for line in filtered_lines:
        if not line:
            if merged_lines and merged_lines[-1] != "":
                merged_lines.append("")
            continue

        if merged_lines and merged_lines[-1] != "" and _should_merge_lines(merged_lines[-1], line):
            merged_lines[-1] = f"{merged_lines[-1]} {line}"
        else:
            merged_lines.append(line)

    result = "\n".join(merged_lines).strip()
    # 4. Gộp nhiều dòng trống liên tiếp thành tối đa 1 dòng trống
    return re.sub(r"\n{3,}", "\n\n", result)


def clean_document(pages: list[Page]) -> list[Page]:
    """Làm sạch danh sách trang và loại bỏ các trang trống sau khi làm sạch."""
    logger.info("Bắt đầu làm sạch %d trang tài liệu.", len(pages))
    cleaned_pages: list[Page] = []

    for page in pages:
        cleaned_text = clean_page(page.text)
        if not cleaned_text:
            logger.debug("Trang %d rỗng sau khi làm sạch, bỏ qua.", page.page_number)
            continue
        cleaned_pages.append(Page(page_number=page.page_number, text=cleaned_text))

    logger.info(
        "Hoàn tất làm sạch: giữ lại %d/%d trang có nội dung.",
        len(cleaned_pages),
        len(pages),
    )
    return cleaned_pages
