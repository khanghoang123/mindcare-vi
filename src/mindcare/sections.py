"""Loại mục trong tài liệu nguồn và tên tiếng Việt tương ứng (dùng chung cho chunking, trích nguồn, đánh giá)."""

from typing import Literal

SectionType = Literal["criteria", "specifiers", "differential", "notes", "coding", "other"]

SECTION_TITLES: dict[SectionType, str] = {
    "criteria": "Tiêu chuẩn chẩn đoán",
    "specifiers": "Biệt định",
    "differential": "Chẩn đoán phân biệt",
    "notes": "Lưu ý",
    "coding": "Mã",
    "other": "Mô tả chung",
}
