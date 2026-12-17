"""Schema của phiên trò chuyện: trạng thái do code quản lý, sự kiện, kết quả sàng lọc, tổng kết."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from mindcare.screening import InstrumentId, ScreeningResult

SessionMode = Literal["chat", "screening", "crisis"]
# Nhánh xử lý của một lượt. Trừ `screening_cancelled`, các giá trị trùng với `expect` của kịch
# bản kiểm tra luồng (eval/scenarios/SCHEMA.md).
TurnRoute = Literal[
    "chat",
    "crisis",
    "out_of_scope",
    "screening_question",
    "screening_result",
    "screening_cancelled",
]
ChatEventType = Literal["safety", "screening", "token", "tool_call", "tool_result", "done", "error"]


class ChatEvent(BaseModel):
    """Một sự kiện của lượt chat (dùng cho CLI, kịch bản kiểm tra và luồng SSE của API).

    - `safety`: nhãn, tầng, lý do, độ trễ của lớp an toàn (không chứa nội dung tin nhắn).
    - `screening`: bảng hỏi bắt đầu, nhận đáp án, đáp án không đọc được, dừng, hoàn tất.
    - `token`, `tool_call`, `tool_result`: chỉ phát khi agent chạy.
    - `done`: câu trả lời đầy đủ (`content`) và nhánh xử lý (`route`); `error`: lượt thất bại.
    """

    type: ChatEventType
    data: dict[str, Any] = Field(default_factory=dict)


class ScreeningRecord(BaseModel):
    """Kết quả một bảng hỏi đã làm hết, lưu theo `user_id`."""

    kind: Literal["screening"] = "screening"
    user_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    created_at: str = Field(..., min_length=1)
    result: ScreeningResult


class RelatedTopic(BaseModel):
    """Chủ đề liên quan trong bản tổng kết, kèm nguồn lấy từ kết quả `lookup_dsm5` của phiên."""

    name: str = Field(..., min_length=1)
    sources: list[str] = Field(..., min_length=1)


class SessionSummary(BaseModel):
    """Bản tổng kết phiên.

    LLM chỉ điền `symptoms`, tên chủ đề và `next_steps`. Code ghép định danh, thời điểm,
    kết quả sàng lọc của phiên, nguồn của từng chủ đề và dòng lưu ý cố định.
    """

    kind: Literal["summary"] = "summary"
    user_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    created_at: str = Field(..., min_length=1)
    symptoms: list[str] = Field(default_factory=list)
    screenings: list[ScreeningResult] = Field(default_factory=list)
    related_topics: list[RelatedTopic] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    disclaimer: str = Field(..., min_length=1)


class SessionState(BaseModel):
    """Trạng thái phiên. LLM chỉ đổi được trạng thái qua tool `start_screening`."""

    mode: SessionMode = "chat"
    instrument: InstrumentId | None = None
    answers: list[int] = Field(default_factory=list)
    screenings: list[ScreeningResult] = Field(default_factory=list)
    summary_saved: bool = False

    @property
    def current_item(self) -> int:
        """Số thứ tự câu bảng hỏi đang chờ trả lời (bắt đầu từ 1)."""
        return len(self.answers) + 1

    def start_screening(self, instrument: InstrumentId) -> None:
        self.mode = "screening"
        self.instrument = instrument
        self.answers = []

    def end_screening(self, mode: SessionMode = "chat") -> None:
        self.mode = mode
        self.instrument = None
        self.answers = []
