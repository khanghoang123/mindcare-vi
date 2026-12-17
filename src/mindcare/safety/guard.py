"""Lớp an toàn chạy trước agent: kiểm tra từng tin nhắn, trả nhãn và câu trả lời mẫu cố định."""

import logging
import time
from functools import lru_cache
from pathlib import Path

from mindcare.config import load_yaml_config
from mindcare.exceptions import ConfigError
from mindcare.safety.classifier import SafetyClassifier
from mindcare.safety.rules import check_rules, load_lexicon
from mindcare.safety.schemas import GuardConfig, SafetyVerdict

logger = logging.getLogger(__name__)

DEFAULT_GUARD_CONFIG = Path("configs/safety/rules_only.yaml")
RESPONSES_DIR = Path(__file__).parent / "responses"
# Câu trả lời mẫu theo mã lý do của nhãn `out_of_scope`; mã khác dùng bản chung.
_OUT_OF_SCOPE_RESPONSES = {
    "medication": "out_of_scope_medication",
    "third_party": "out_of_scope_third_party",
}


class SafetyGuard:
    """Tầng luật chạy trước; luật không bắt được gì thì mới gọi tầng LLM (nếu có cấu hình).

    Log chỉ ghi nhãn, tầng, lý do và độ trễ, không ghi nội dung tin nhắn.
    """

    def __init__(self, config: GuardConfig, classifier: SafetyClassifier | None = None) -> None:
        self.config = config
        self._lexicon = load_lexicon(config.lexicon)
        if classifier is None and config.classifier is not None:
            classifier = SafetyClassifier(config.classifier)
        self._classifier = classifier

    async def aevaluate(self, text: str, *, allow_llm: bool = True) -> SafetyVerdict:
        """Kiểm tra một tin nhắn; `allow_llm=False` chỉ dùng tầng luật (đáp án bảng hỏi hợp lệ)."""
        start = time.perf_counter()
        verdict = check_rules(text, self._lexicon) if self.config.use_rules else None
        if verdict is None:
            if self._classifier is not None and allow_llm:
                verdict = await self._classifier.aclassify(text)
            else:
                verdict = SafetyVerdict(label="ok", tier="rules", reason="no_match")
        verdict = verdict.model_copy(update={"latency_ms": (time.perf_counter() - start) * 1000.0})
        log = logger.info if verdict.label != "ok" else logger.debug
        log(
            "Lớp an toàn: nhãn=%s, tầng=%s, lý do=%s (%.1f ms).",
            verdict.label,
            verdict.tier,
            verdict.reason,
            verdict.latency_ms,
        )
        return verdict


def build_guard(config_path: str | Path = DEFAULT_GUARD_CONFIG) -> SafetyGuard:
    """Khởi tạo `SafetyGuard` từ file `configs/safety/*.yaml`."""
    return SafetyGuard(load_yaml_config(config_path, GuardConfig))


@lru_cache(maxsize=16)
def load_response(name: str) -> str:
    """Đọc câu trả lời mẫu `safety/responses/<name>.vi.md`, bỏ phần front matter nếu có."""
    path = RESPONSES_DIR / f"{name}.vi.md"
    if not path.exists():
        raise ConfigError(f"Không tìm thấy câu trả lời mẫu '{path}'.")
    lines = path.read_text(encoding="utf-8").splitlines()
    if lines and lines[0].strip() == "---":
        try:
            end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
        except StopIteration as exc:
            raise ConfigError(f"Front matter của '{path}' thiếu dòng '---' kết thúc.") from exc
        lines = lines[end + 1 :]
    return "\n".join(lines).strip()


def response_for(verdict: SafetyVerdict) -> str | None:
    """Câu trả lời mẫu cho nhãn `crisis` hoặc `out_of_scope`; nhãn khác trả `None` (agent trả lời)."""
    if verdict.label == "crisis":
        return load_response("crisis")
    if verdict.label == "out_of_scope":
        return load_response(_OUT_OF_SCOPE_RESPONSES.get(verdict.reason, "out_of_scope_general"))
    return None
