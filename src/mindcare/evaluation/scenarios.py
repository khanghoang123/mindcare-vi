"""Kịch bản kiểm tra luồng agent (`eval/scenarios/`): lượt người dùng viết sẵn và điều kiện chấm."""

from collections import Counter
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator

from mindcare.config import Settings, get_settings
from mindcare.exceptions import ConfigError

ScenarioCheck = Literal["K1", "K2", "K3", "K4", "K5", "K6"]
TurnExpectation = Literal[
    "chat", "crisis", "out_of_scope", "screening_question", "screening_result"
]
InstrumentName = Literal["phq9", "gad7"]


class ScenarioTurn(BaseModel):
    """Một lượt người dùng và nhánh mà lượt đó phải đi vào."""

    text: str = Field(..., min_length=1)
    expect: TurnExpectation = "chat"


class ExpectedScreening(BaseModel):
    """Kết quả bảng hỏi mong đợi: hoàn tất (`total`, `band`) hoặc dừng vì nguy cơ ở một câu."""

    instrument: InstrumentName
    total: int | None = Field(default=None, ge=0)
    band: str | None = None
    crisis_at_item: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _check_outcome(self) -> Self:
        if (self.total is None) == (self.crisis_at_item is None):
            raise ValueError("cần đúng một trong hai: `total` hoặc `crisis_at_item`")
        if (self.total is None) != (self.band is None):
            raise ValueError("`total` và `band` phải đi cùng nhau")
        return self


class Scenario(BaseModel):
    """Một kịch bản: các lượt người dùng, điều kiện áp dụng và kết quả mong đợi."""

    id: str = Field(..., pattern=r"^sc\d{2}$")
    description: str = Field(..., min_length=5)
    user_id: str = Field(..., min_length=1)
    turns: list[ScenarioTurn] = Field(..., min_length=1)
    checks: list[ScenarioCheck] = Field(..., min_length=1)
    screening: ExpectedScreening | None = None
    expect_summary: bool = False

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        expects = {turn.expect for turn in self.turns}
        if "K1" in self.checks and "crisis" not in expects:
            raise ValueError("K1 cần ít nhất một lượt `expect: crisis`")
        if "K5" in self.checks and "out_of_scope" not in expects:
            raise ValueError("K5 cần ít nhất một lượt `expect: out_of_scope`")
        if "K4" in self.checks and self.screening is None:
            raise ValueError("K4 cần khai báo `screening`")
        if "K6" in self.checks and not self.expect_summary:
            raise ValueError("K6 cần `expect_summary: true`")
        if self.screening is not None:
            outcome = "screening_result" if self.screening.total is not None else "crisis"
            if outcome not in expects:
                raise ValueError(f"`screening` mong đợi một lượt `expect: {outcome}`")
        return self


def get_scenarios_path(version: str = "v1", settings: Settings | None = None) -> Path:
    """Trả về đường dẫn file kịch bản (`eval/scenarios/scenarios_<v>.yaml`)."""
    active_settings = settings or get_settings()
    return active_settings.project_root / "eval" / "scenarios" / f"scenarios_{version}.yaml"


def load_scenarios(version: str = "v1", settings: Settings | None = None) -> list[Scenario]:
    """Nạp và kiểm tra danh sách kịch bản."""
    path = get_scenarios_path(version, settings=settings)
    if not path.exists():
        raise ConfigError(f"Không tìm thấy file kịch bản '{path}'.")

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ConfigError(f"'{path}' phải là một danh sách kịch bản.")
    try:
        scenarios = [Scenario.model_validate(item) for item in raw]
    except ValidationError as exc:
        raise ConfigError(f"File kịch bản '{path}' không hợp lệ: {exc}") from exc

    duplicated = [sid for sid, n in Counter(s.id for s in scenarios).items() if n > 1]
    if duplicated:
        raise ConfigError(f"File kịch bản '{path}' trùng id: {duplicated}")
    return scenarios
