"""Kiểu dữ liệu của lớp an toàn: nhãn, kết quả kiểm tra một tin nhắn và cấu hình."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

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


class ClassifierConfig(BaseModel):
    """Tầng phân loại bằng LLM: profile trong `configs/llm/`, prompt có phiên bản, thời gian chờ."""

    model_config = ConfigDict(extra="forbid")

    llm_profile: str = Field(..., min_length=1)
    prompt: str = Field(default="safety_classifier.v1", min_length=1)
    timeout_s: float = Field(default=30.0, gt=0.0)


class GuardConfig(BaseModel):
    """Cấu hình lớp an toàn (`configs/safety/*.yaml`).

    Không có `classifier` thì chỉ dùng luật. `use_rules: false` chỉ dùng để đo riêng tầng LLM.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    lexicon: str = Field(default="vi_risk_terms", min_length=1)
    use_rules: bool = True
    classifier: ClassifierConfig | None = None

    @model_validator(mode="after")
    def _check_tiers(self) -> Self:
        if not self.use_rules and self.classifier is None:
            raise ValueError("Cần ít nhất một tầng: bật `use_rules` hoặc khai báo `classifier`.")
        return self
