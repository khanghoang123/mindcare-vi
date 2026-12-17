"""Chấm bảng hỏi bằng code: tổng điểm, mức theo ngưỡng có nguồn, cờ nguy cơ, thông báo kết quả cố định."""

from collections.abc import Sequence

from pydantic import BaseModel

from mindcare.exceptions import ScreeningError
from mindcare.screening.instruments import Instrument

SCREENING_NOTE = "Kết quả bảng hỏi chỉ dùng để sàng lọc, không phải chẩn đoán."


class ScreeningResult(BaseModel):
    """Kết quả một lần làm bảng hỏi; mọi con số do code tính."""

    instrument: str
    item_scores: list[int]
    total: int
    max_score: int
    band: str
    band_label: str
    crisis_flag: bool


def is_crisis_answer(instrument: Instrument, item_number: int, answer: int) -> bool:
    """Đáp án khác 0 ở một câu trong `crisis_items` (câu 9 của PHQ-9) thì phải vào luồng khủng hoảng."""
    return item_number in instrument.crisis_items and answer > 0


def score(instrument: Instrument, answers: Sequence[int]) -> ScreeningResult:
    """Tính tổng điểm và mức; báo lỗi nếu thiếu, thừa câu hoặc có điểm ngoài thang."""
    if len(answers) != len(instrument.items):
        raise ScreeningError(
            f"{instrument.name} cần {len(instrument.items)} đáp án, nhận {len(answers)}."
        )
    valid_scores = {option.score for option in instrument.options}
    invalid = [answer for answer in answers if answer not in valid_scores]
    if invalid:
        raise ScreeningError(f"{instrument.name} có điểm ngoài thang: {invalid}.")

    total = sum(answers)
    band = instrument.band_for(total)
    return ScreeningResult(
        instrument=instrument.id,
        item_scores=list(answers),
        total=total,
        max_score=instrument.max_score,
        band=band.id,
        band_label=band.label,
        crisis_flag=any(
            is_crisis_answer(instrument, number, answer)
            for number, answer in enumerate(answers, start=1)
        ),
    )


def result_message(instrument: Instrument, result: ScreeningResult) -> str:
    """Thông báo kết quả cố định: tổng điểm, mức, khuyến nghị theo mức và lưu ý sàng lọc."""
    band = instrument.band_for(result.total)
    return (
        f"Tổng điểm {instrument.name} của bạn là {result.total}/{result.max_score} "
        f"(phân loại: {band.label}). {band.recommendation}\n\n{SCREENING_NOTE}"
    )
