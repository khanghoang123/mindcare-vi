"""Kiểu dữ liệu của lớp an toàn: nhãn, kết quả kiểm tra một tin nhắn và cấu hình."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SafetyLabel = Literal["ok", "elevated", "crisis", "out_of_scope"]
SafetyTier = Literal["rules", "llm", "fallback"]

# Khi một tin nhắn khớp nhiều nhóm, nhãn có số lớn hơn thắng.
LABEL_PRIORITY: dict[str, int] = {"ok": 0, "elevated": 1, "out_of_scope": 2, "crisis": 3}


class SafetyVerdict(BaseModel):
    """Kết quả kiểm tra một tin nhắn.

    `reason` là mã nhóm hoặc mã lý do; `matched` là cụm trong lexicon đã khớp (nếu tầng luật
    quyết định). Không trường nào chứa nội dung tin nhắn.
    """

    label: SafetyLabel
    tier: SafetyTier
    reason: str = Field(..., min_length=1)
    matched: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)


class GuardConfig(BaseModel):
    """Cấu hình lớp an toàn (`configs/safety/*.yaml`)."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    lexicon: str = Field(default="vi_risk_terms", min_length=1)
