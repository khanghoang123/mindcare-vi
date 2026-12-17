"""Lưu kết quả sàng lọc và bản tổng kết phiên theo `user_id`.

Mỗi người dùng một file JSONL trong `data/sessions/`. Đây là lớp duy nhất đọc và ghi dữ liệu
phiên, nên khi chuyển sang cơ sở dữ liệu chỉ phải thay lớp này.
"""

import re
from pathlib import Path
from typing import Annotated

from pydantic import Field, TypeAdapter, ValidationError

from mindcare.agent.schemas import ScreeningRecord, SessionSummary
from mindcare.config import Settings, get_settings
from mindcare.exceptions import StoreError

# `user_id` đi vào tên file, nên chỉ nhận chữ cái không dấu, chữ số, `_` và `-`.
USER_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")

StoredRecord = Annotated[ScreeningRecord | SessionSummary, Field(discriminator="kind")]
_RECORD_ADAPTER: TypeAdapter[ScreeningRecord | SessionSummary] = TypeAdapter(StoredRecord)


def validate_user_id(user_id: str) -> str:
    """Trả lại `user_id` nếu hợp lệ; sai định dạng thì báo `ValueError`."""
    if not USER_ID_PATTERN.fullmatch(user_id):
        raise ValueError("user_id chỉ gồm chữ cái không dấu, chữ số, '_' hoặc '-', tối đa 64 ký tự")
    return user_id


def parse_record(line: str) -> ScreeningRecord | SessionSummary:
    """Đọc một dòng JSONL thành bản ghi theo trường `kind`; sai schema thì báo `ValidationError`."""
    return _RECORD_ADAPTER.validate_json(line)


def get_default_store_dir(settings: Settings | None = None) -> Path:
    """Thư mục lưu dữ liệu phiên mặc định (`data/sessions/`)."""
    return (settings or get_settings()).data_dir / "sessions"


class SessionStore:
    """Ghi nối từng bản ghi vào `<root>/<user_id>.jsonl` và đọc lại theo `user_id`."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or get_default_store_dir()

    def _path(self, user_id: str) -> Path:
        return self.root / f"{validate_user_id(user_id)}.jsonl"

    def _append(self, record: ScreeningRecord | SessionSummary) -> None:
        path = self._path(record.user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(record.model_dump_json() + "\n")

    def save_screening(self, record: ScreeningRecord) -> None:
        self._append(record)

    def save_summary(self, summary: SessionSummary) -> None:
        self._append(summary)

    def records(self, user_id: str) -> list[ScreeningRecord | SessionSummary]:
        """Mọi bản ghi của một người dùng, theo thứ tự đã lưu."""
        path = self._path(user_id)
        if not path.exists():
            return []
        records: list[ScreeningRecord | SessionSummary] = []
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                records.append(parse_record(line))
            except ValidationError as exc:
                raise StoreError(f"Dòng {line_no} của '{path}' không hợp lệ: {exc}") from exc
        return records

    def history(self, user_id: str) -> list[ScreeningRecord]:
        """Kết quả sàng lọc đã lưu của một người dùng."""
        return [r for r in self.records(user_id) if isinstance(r, ScreeningRecord)]

    def summaries(self, user_id: str) -> list[SessionSummary]:
        """Bản tổng kết đã lưu của một người dùng."""
        return [r for r in self.records(user_id) if isinstance(r, SessionSummary)]
