"""Bộ phân tích cấu trúc tài liệu DSM-5 tiếng Việt thành các khối `(rối loạn, mục)`."""

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

from mindcare.ingestion.loaders import Page

SectionType = Literal["criteria", "specifiers", "differential", "notes", "coding", "other"]

SECTION_TITLES: dict[SectionType, str] = {
    "criteria": "Tiêu chuẩn chẩn đoán",
    "specifiers": "Biệt định",
    "differential": "Chẩn đoán phân biệt",
    "notes": "Lưu ý",
    "coding": "Mã",
    "other": "Mô tả chung",
}

_TOC_LEVEL2_RE = re.compile(r"^(\d{1,2}\.\d{1,2})$")
_SUBSECTION_RE = re.compile(r"^(1\.\d{1,2}\.\d{1,2}(?:\.\d{1,2})?)\.?(?:\s*(.*))$")
_DISORDER_RE = re.compile(r"^(1\.\d{1,2})\.?(?:\s+(.*))?$")
_CRITERION_RE = re.compile(r"^([A-K])\.\s*\S")
_DIFFERENTIAL_RE = re.compile(r"^chẩn\s+đoán\s*phân\s+biệt\b", re.IGNORECASE)
_SPECIFIER_RE = re.compile(
    r"^(?:biệt\s+định|được\s+biệt\s+định|các\s+thể\s+biệt\s+định)\b",
    re.IGNORECASE,
)
_CODING_RE = re.compile(r"^Mã(?:\s|:|$)")
_NOTES_RE = re.compile(r"^(?:lưu\s+ý|chú\s+ý|ghi\s+chú)\s*[:.]?", re.IGNORECASE)
_FOOTNOTE_DIGIT_RE = re.compile(r"([^\W\d_])\d+\b", flags=re.UNICODE)
_LEADING_CHAPTER_NO_RE = re.compile(r"^\d{1,2}\s+")
_WHITESPACE_RE = re.compile(r"\s+")


class Section(BaseModel):
    """Một khối văn bản thuộc đúng một `(rối loạn, mục)` giữ nguyên các dòng gốc."""

    group: str | None = None
    heading_no: str
    disorder: str
    subsection: str | None = None
    section_type: SectionType
    page_start: int
    page_end: int
    lines: list[str] = Field(default_factory=list)
    # Trang của từng dòng (cùng độ dài với `lines`), để chunk cắt ra từ khối dài mang đúng trang.
    line_pages: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_line_pages(self) -> Self:
        if self.lines and not self.line_pages:
            self.line_pages = [self.page_start] * len(self.lines)
        if len(self.line_pages) != len(self.lines):
            raise ValueError(
                f"line_pages ({len(self.line_pages)}) phải cùng độ dài với lines ({len(self.lines)})."
            )
        return self


class ParseReport(BaseModel):
    """Thống kê kiểm tra chất lượng phân tích cấu trúc và đối chiếu với mục lục."""

    skipped_pages: list[int] = Field(default_factory=list)
    toc_heading_count: int = 0
    body_heading_nos: list[str] = Field(default_factory=list)
    missing_heading_nos: list[str] = Field(default_factory=list)
    extra_heading_nos: list[str] = Field(default_factory=list)
    num_disorders: int = 0
    num_sections: int = 0
    sections_by_type: dict[str, int] = Field(default_factory=dict)


def _norm_basic(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def _starts_with_upper(text: str) -> bool:
    """Kiểm tra ký tự mở đầu viết hoa bằng `str.isupper()` (hỗ trợ đúng Ă, Đ, Ỉ tiếng Việt)."""
    stripped = text.strip()
    return bool(stripped) and stripped[0].isupper()


def _clean_heading_text(text: str) -> str:
    """Chuẩn hóa nhẹ chuỗi tiêu đề dùng làm metadata (gỡ số chú thích dính vào chữ như `bệnh1`)."""
    cleaned = _FOOTNOTE_DIGIT_RE.sub(r"\1", text)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _clean_group_name(text: str) -> str:
    """Gỡ số chương đứng đầu và phần tiếng Anh trong ngoặc để tên chương gọn sạch."""
    without_no = _LEADING_CHAPTER_NO_RE.sub("", text).strip()
    before_paren = without_no.split("(", 1)[0].strip()
    return _WHITESPACE_RE.sub(" ", before_paren or without_no)


def _strip_english_paren(text: str) -> str:
    """Lấy phần tên tiếng Việt trước phần chú thích tiếng Anh nếu có."""
    return text.split("(", 1)[0].strip()


def is_toc_page(page: Page) -> bool:
    """Nhận diện trang mục lục: hơn 50% dòng không rỗng kết thúc bằng chữ số."""
    lines = [line.strip() for line in page.text.splitlines() if line.strip()]
    if not lines:
        return False
    digit_ended = sum(1 for line in lines if line[-1].isdigit())
    return (digit_ended / len(lines)) > 0.5


def _extract_toc_level2_count(toc_pages: Sequence[Page]) -> int:
    """Đếm số mục rối loạn cấp 2 trong mục lục (dạng `C.N` đứng riêng dòng)."""
    count = 0
    for page in toc_pages:
        for raw_line in page.text.splitlines():
            line = raw_line.strip()
            if _TOC_LEVEL2_RE.match(line):
                count += 1
    return count


def _match_subsection_heading(line: str) -> tuple[str, str | None] | None:
    """Khớp tiêu đề cấp 3–4 (`1.N.M` hoặc `1.N.M.K`), kể cả trường hợp số đứng riêng dòng."""
    match = _SUBSECTION_RE.match(line)
    if not match:
        return None
    heading_no = match.group(1)
    rest = match.group(2).strip()
    if not rest:
        return (heading_no, None)
    if _starts_with_upper(rest):
        return (heading_no, rest)
    return None


def _match_disorder_heading(line: str) -> tuple[str, str | None] | None:
    """Khớp tiêu đề rối loạn cấp 2 (`1.N`), kiểm tra chữ hoa bằng `str.isupper()`."""
    if _match_subsection_heading(line) is not None:
        return None
    match = _DISORDER_RE.match(line)
    if not match:
        return None
    heading_no = match.group(1)
    rest = (match.group(2) or "").strip()
    if not rest:
        return (heading_no, None)
    if _starts_with_upper(rest):
        return (heading_no, rest)
    return None


def _is_chapter_heading(line: str, *, continuation: bool = False) -> bool:
    """Nhận diện tiêu đề chương viết HOA (không bắt nhầm `- PTSD.`, `OCD).`, hay dòng tiêu chuẩn)."""
    if not line or len(line) > 100:
        return False
    if line[0] in {"-", "*", "•", "("}:
        return False
    if line.endswith("."):
        return False
    if _match_subsection_heading(line) is not None or _match_disorder_heading(line) is not None:
        return False
    if _CRITERION_RE.match(line) is not None:
        return False

    prefix = line.split("(", 1)[0].strip() if "(" in line else line
    letters = [ch for ch in prefix if ch.isalpha()]
    min_letters = 3 if continuation else 5
    if len(letters) < min_letters:
        return False
    upper_ratio = sum(1 for ch in letters if ch.isupper()) / len(letters)
    return upper_ratio >= 0.8


def _detect_section_marker(line: str) -> SectionType | None:
    """Xác định một dòng có mở đầu mục mới (`criteria`/`differential`/`specifiers`/`coding`/`notes`)."""
    if _DIFFERENTIAL_RE.match(line):
        return "differential"
    if _SPECIFIER_RE.match(line):
        return "specifiers"
    if _CODING_RE.match(line):
        return "coding"
    if _NOTES_RE.match(line):
        return "notes"
    if _CRITERION_RE.match(line):
        return "criteria"
    return None


def _is_any_heading(line: str) -> bool:
    return (
        _match_subsection_heading(line) is not None
        or _match_disorder_heading(line) is not None
        or _is_chapter_heading(line)
    )


def _has_later_criterion_in_list(lines: Sequence[tuple[int, str]], start_idx: int) -> bool:
    """Kiểm tra phía sau dấu mục (trước tiêu đề kế tiếp, `differential`, hoặc `A.` mới) còn `B.`..`K.`."""
    for idx in range(start_idx, len(lines)):
        line = lines[idx][1]
        if _is_any_heading(line) or _DIFFERENTIAL_RE.match(line):
            return False
        crit_match = _CRITERION_RE.match(line)
        if crit_match is not None:
            letter = crit_match.group(1)
            return letter != "A"
    return False


def _consume_wrapped_title(
    lines: Sequence[tuple[int, str]],
    start_idx: int,
    initial_title: str,
) -> tuple[str, int]:
    """Gộp các dòng tiếp nối thuộc cùng một tiêu đề bị xuống dòng (ngoặc mở hoặc tên tiếng Anh)."""
    parts = [initial_title]
    idx = start_idx
    extra = 0
    while idx < len(lines) and extra < 2:
        nxt = lines[idx][1]
        if _is_any_heading(nxt) or _detect_section_marker(nxt) is not None:
            break
        joined = " ".join(parts)
        unclosed_paren = joined.count("(") > joined.count(")")
        standalone_paren = nxt.startswith("(") and len(nxt) <= 95 and not nxt.endswith(".")
        wrapped_with_paren = (
            extra == 0
            and "(" in nxt
            and "(" not in joined
            and len(nxt) <= 95
            and not nxt.endswith(".")
        )
        if unclosed_paren or standalone_paren or wrapped_with_paren:
            parts.append(nxt)
            idx += 1
            extra += 1
        else:
            break
    return _clean_heading_text(" ".join(parts)), idx


def parse_sections_with_report(pages: Sequence[Page]) -> tuple[list[Section], ParseReport]:
    """Phân tích danh sách trang sạch thành các khối `Section` kèm báo cáo đối chiếu mục lục."""
    toc_pages: list[Page] = []
    body_pages: list[Page] = []
    for page in pages:
        if is_toc_page(page):
            toc_pages.append(page)
        else:
            body_pages.append(page)

    flat_lines: list[tuple[int, str]] = []
    for page in body_pages:
        for raw_line in page.text.splitlines():
            line = raw_line.strip()
            if line:
                flat_lines.append((page.page_number, line))

    sections: list[Section] = []
    current_group: str | None = None
    current_heading_no: str | None = None
    current_disorder: str | None = None
    current_subsection: str | None = None
    current_section: Section | None = None
    seen_heading_nos: list[str] = []

    def _flush_section() -> None:
        nonlocal current_section
        if current_section is not None and current_section.lines:
            sections.append(current_section)
        current_section = None

    def _start_section(section_type: SectionType, page_num: int) -> None:
        nonlocal current_section
        _flush_section()
        if current_heading_no is None or current_disorder is None:
            return
        current_section = Section(
            group=current_group,
            heading_no=current_heading_no,
            disorder=current_disorder,
            subsection=current_subsection,
            section_type=section_type,
            page_start=page_num,
            page_end=page_num,
            lines=[],
        )

    idx = 0
    total = len(flat_lines)
    while idx < total:
        page_num, line = flat_lines[idx]

        # 1. Tiêu đề chương viết HOA (có thể gói 2–3 dòng kèm tên tiếng Anh trong ngoặc)
        if _is_chapter_heading(line):
            _flush_section()
            group_parts = [line]
            idx += 1
            while idx < total:
                nxt = flat_lines[idx][1]
                joined = " ".join(group_parts)
                unclosed = joined.count("(") > joined.count(")")
                paren_line = nxt.startswith("(") and len(nxt) <= 95
                if _is_chapter_heading(nxt, continuation=True) or unclosed or paren_line:
                    group_parts.append(nxt)
                    idx += 1
                else:
                    break
            current_group = _clean_group_name(" ".join(group_parts))
            continue

        # 2. Tiêu đề mục con cấp 3–4 (`1.N.M`, `1.N.M.K`)
        sub_match = _match_subsection_heading(line)
        if sub_match is not None and current_disorder is not None:
            _flush_section()
            _, inline_title = sub_match
            idx += 1
            if inline_title is None:
                if idx < total:
                    inline_title = flat_lines[idx][1]
                    idx += 1
                else:
                    inline_title = sub_match[0]
            current_subsection, idx = _consume_wrapped_title(flat_lines, idx, inline_title)
            continue

        # 3. Tiêu đề rối loạn cấp 2 (`1.N`)
        dis_match = _match_disorder_heading(line)
        if dis_match is not None:
            _flush_section()
            heading_no, inline_title = dis_match
            idx += 1
            if inline_title is None:
                if idx < total:
                    inline_title = flat_lines[idx][1]
                    idx += 1
                else:
                    inline_title = heading_no
            current_heading_no = heading_no
            current_disorder, idx = _consume_wrapped_title(flat_lines, idx, inline_title)
            current_subsection = None
            if heading_no not in seen_heading_nos:
                seen_heading_nos.append(heading_no)
            continue

        # Dòng nằm trước tiêu đề rối loạn đầu tiên (trang bìa, danh sách dịch giả) -> bỏ qua
        if current_disorder is None:
            idx += 1
            continue

        # Trở lại cấp rối loạn chính khi một dòng nhắc lại đúng tên rối loạn sau các mục con (vd: 1.16)
        if (
            current_subsection is not None
            and _norm_basic(line) == _norm_basic(_strip_english_paren(current_disorder))
            and idx + 1 < total
            and _CRITERION_RE.match(flat_lines[idx + 1][1]) is not None
        ):
            _flush_section()
            current_subsection = None
            idx += 1
            continue

        # 4. Nhận diện dấu mục (`criteria`, `differential`, `specifiers`, `coding`, `notes`)
        marker = _detect_section_marker(line)
        if marker is not None:
            effective_type = marker
            # Dấu mục nằm giữa danh sách tiêu chuẩn vẫn tính là `criteria` (theo SCHEMA.md).
            if (
                current_section is not None
                and current_section.section_type == "criteria"
                and marker in {"notes", "specifiers", "coding"}
                and _has_later_criterion_in_list(flat_lines, idx + 1)
            ):
                effective_type = "criteria"

            if current_section is None or current_section.section_type != effective_type:
                _start_section(effective_type, page_num)
        elif current_section is None:
            _start_section("other", page_num)

        assert current_section is not None
        current_section.lines.append(line)
        current_section.line_pages.append(page_num)
        current_section.page_end = page_num
        idx += 1

    _flush_section()

    # Đối chiếu danh sách số 1.1..1.N với mục lục
    toc_count = _extract_toc_level2_count(toc_pages)
    expected_nos = {f"1.{n}" for n in range(1, toc_count + 1)} if toc_count > 0 else set()
    body_set = set(seen_heading_nos)
    missing = sorted(expected_nos - body_set, key=lambda s: int(s.split(".")[1]))
    extra = sorted(body_set - expected_nos, key=lambda s: int(s.split(".")[1]))
    type_counts = dict(sorted(Counter(sec.section_type for sec in sections).items()))

    report = ParseReport(
        skipped_pages=[page.page_number for page in toc_pages],
        toc_heading_count=toc_count,
        body_heading_nos=seen_heading_nos,
        missing_heading_nos=missing,
        extra_heading_nos=extra,
        num_disorders=len(seen_heading_nos),
        num_sections=len(sections),
        sections_by_type=type_counts,
    )
    return sections, report


def parse_sections(pages: Sequence[Page]) -> list[Section]:
    """Phân tích danh sách trang sạch thành các khối `(rối loạn, mục)`."""
    sections, _ = parse_sections_with_report(pages)
    return sections
