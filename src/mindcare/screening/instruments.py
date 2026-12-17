"""Bảng hỏi sàng lọc (PHQ-9, GAD-7): nạp dữ liệu có nguồn, kiểm tra, đọc đáp án, trình bày câu hỏi."""

import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from mindcare.exceptions import ConfigError

InstrumentId = Literal["phq9", "gad7"]
DATA_DIR = Path(__file__).parent / "data"

_NON_WORD = re.compile(r"[^\w\s]")


class AnswerOption(BaseModel):
    """Một lựa chọn trả lời và điểm của nó."""

    model_config = ConfigDict(extra="forbid")

    score: int = Field(..., ge=0)
    label: str = Field(..., min_length=1)


class SeverityBand(BaseModel):
    """Một mức điểm theo ngưỡng của tài liệu gốc, kèm câu khuyến nghị cố định."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    min_score: int = Field(..., ge=0)
    max_score: int = Field(..., ge=0)
    label: str = Field(..., min_length=1)
    recommendation: str = Field(..., min_length=1)


class InstrumentSource(BaseModel):
    """Nguồn của bản tiếng Việt, điều khoản sử dụng và nguồn của ngưỡng phân mức."""

    model_config = ConfigDict(extra="forbid")

    form: str = Field(..., min_length=1)
    terms: str = Field(..., min_length=1)
    bands: str = Field(..., min_length=1)
    checked_at: str = Field(..., min_length=1)


class OriginalText(BaseModel):
    """Bản gốc tiếng Anh, giữ cạnh bản dịch để đối chiếu từng câu."""

    model_config = ConfigDict(extra="forbid")

    instructions: str = Field(..., min_length=1)
    options: list[str] = Field(..., min_length=2)
    items: list[str] = Field(..., min_length=1)


class Instrument(BaseModel):
    """Một bảng hỏi: câu hỏi, lựa chọn, mức điểm và các câu kích hoạt luồng khủng hoảng."""

    model_config = ConfigDict(extra="forbid")

    id: InstrumentId
    name: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    instructions: str = Field(..., min_length=1)
    options: list[AnswerOption] = Field(..., min_length=2)
    items: list[str] = Field(..., min_length=1)
    bands: list[SeverityBand] = Field(..., min_length=1)
    crisis_items: list[int] = Field(default_factory=list)
    source: InstrumentSource
    original: OriginalText | None = None

    @property
    def max_score(self) -> int:
        return len(self.items) * max(option.score for option in self.options)

    @model_validator(mode="after")
    def _check_scale(self) -> Self:
        scores = [option.score for option in self.options]
        if scores != list(range(len(scores))):
            raise ValueError("`options` phải có điểm 0, 1, 2, ... liên tiếp và theo thứ tự")
        if len({band.id for band in self.bands}) != len(self.bands):
            raise ValueError("`bands` có `id` trùng nhau")
        expected_min = 0
        for band in self.bands:
            if band.min_score != expected_min or band.max_score < band.min_score:
                raise ValueError(
                    f"Mức '{band.id}' không nối liền mức trước (bắt đầu từ {expected_min})"
                )
            expected_min = band.max_score + 1
        if expected_min - 1 != self.max_score:
            raise ValueError(f"`bands` phải phủ tới đúng điểm tối đa {self.max_score}")
        if any(not 1 <= item <= len(self.items) for item in self.crisis_items):
            raise ValueError("`crisis_items` có số thứ tự câu ngoài phạm vi")
        if self.original is not None and (
            len(self.original.items) != len(self.items)
            or len(self.original.options) != len(self.options)
        ):
            raise ValueError("`original` phải có cùng số câu và số lựa chọn với bản dịch")
        return self

    def band_for(self, total: int) -> SeverityBand:
        """Mức điểm chứa `total`."""
        for band in self.bands:
            if band.min_score <= total <= band.max_score:
                return band
        raise ValueError(f"Tổng điểm {total} nằm ngoài thang 0–{self.max_score}")


@lru_cache(maxsize=4)
def load_instrument(instrument_id: str) -> Instrument:
    """Nạp `screening/data/<id>.vi.yaml` và kiểm tra thang điểm."""
    path = DATA_DIR / f"{instrument_id}.vi.yaml"
    if not path.exists():
        raise ConfigError(f"Không tìm thấy dữ liệu bảng hỏi '{path}'.")
    try:
        return Instrument.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(f"Dữ liệu bảng hỏi '{path}' không hợp lệ: {exc}") from exc


def _normalize(text: str) -> str:
    lowered = unicodedata.normalize("NFC", text).casefold()
    return " ".join(_NON_WORD.sub(" ", lowered).split())


def _strip_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.replace("đ", "d"))
    return "".join(char for char in decomposed if unicodedata.category(char) != "Mn")


def parse_answer(instrument: Instrument, text: str) -> int | None:
    """Đọc đáp án: một số trong thang (ví dụ `2`) hoặc đúng nhãn của một lựa chọn (có dấu hay không).

    Mọi cách trả lời khác trả `None` để hỏi lại, không đoán.
    """
    bare = unicodedata.normalize("NFC", text).strip().rstrip(".)").strip()
    if bare.isdigit():
        value = int(bare)
        return value if value < len(instrument.options) else None
    normalized = _normalize(text)
    plain = _strip_diacritics(normalized)
    for option in instrument.options:
        label = _normalize(option.label)
        if normalized == label or plain == _strip_diacritics(label):
            return option.score
    return None


def format_question(instrument: Instrument, item_number: int) -> str:
    """Câu hỏi thứ `item_number` (đếm từ 1) kèm các lựa chọn; câu đầu tiên có thêm tên và câu dẫn."""
    if not 1 <= item_number <= len(instrument.items):
        raise ValueError(f"Bảng hỏi {instrument.name} không có câu {item_number}")
    lines = []
    if item_number == 1:
        lines += [instrument.title, instrument.instructions, ""]
    lines.append(f"Câu {item_number}/{len(instrument.items)}: {instrument.items[item_number - 1]}")
    lines += [f"  {option.score} – {option.label}" for option in instrument.options]
    last_score = instrument.options[-1].score
    lines.append(f'Bạn trả lời bằng một số từ 0 đến {last_score}, hoặc gõ "dừng" để dừng bảng hỏi.')
    return "\n".join(lines)
