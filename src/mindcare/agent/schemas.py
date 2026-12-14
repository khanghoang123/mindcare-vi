"""Các schema dữ liệu cho sự kiện stream của Agent và ghi chú phiên trò chuyện."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatEvent(BaseModel):
    """Một sự kiện phát ra trong lượt chạy Agent (dùng cho CLI và luồng SSE của API)."""

    type: Literal["token", "tool_call", "tool_result", "done", "error"]
    data: dict[str, Any] = Field(default_factory=dict)


class SessionNote(BaseModel):
    """Bản ghi chú tóm tắt phiên trò chuyện được lưu xuống `data/sessions/notes.jsonl`."""

    session_id: str = Field(..., min_length=1)
    created_at: str = Field(..., min_length=1)
    summary: str = Field(..., min_length=1)
    related_topics: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
