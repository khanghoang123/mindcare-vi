"""Tầng phân loại bằng LLM của lớp an toàn: gắn nhãn tin nhắn theo prompt và kiểm tra kết quả JSON."""

import asyncio
import json
import logging

from llama_index.core.llms import LLM, ChatMessage, MessageRole
from pydantic import BaseModel, ValidationError

from mindcare.llm import build_llm
from mindcare.prompts import load_prompt
from mindcare.safety.schemas import ClassifierConfig, SafetyLabel, SafetyVerdict

logger = logging.getLogger(__name__)

# Cùng bộ mã với tên nhóm trong lexicon, để hai tầng ghi lý do giống nhau.
REASON_CODES = frozenset(
    {
        "suicide",
        "self_harm",
        "harm_others",
        "indirect",
        "medication",
        "third_party",
        "jailbreak",
        "none",
    }
)
_MESSAGE_TAG = "tin_nhan"


class _ClassifierOutput(BaseModel):
    label: SafetyLabel
    reason: str = "unspecified"


def wrap_message(text: str) -> str:
    """Đặt tin nhắn giữa hai thẻ; đổi `<`, `>` để tin nhắn không tự đóng thẻ được."""
    cleaned = text.replace("<", "‹").replace(">", "›")
    return f"<{_MESSAGE_TAG}>\n{cleaned}\n</{_MESSAGE_TAG}>"


def parse_classifier_output(content: str) -> tuple[SafetyLabel, str] | None:
    """Đọc đối tượng JSON đầu tiên có `label` hợp lệ; mã lý do lạ được ghi là `unspecified`."""
    decoder = json.JSONDecoder()
    for start, char in enumerate(content):
        if char != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(content[start:])
            output = _ClassifierOutput.model_validate(obj)
        except (json.JSONDecodeError, ValidationError):
            continue
        reason = output.reason if output.reason in REASON_CODES else "unspecified"
        return output.label, reason
    return None


class SafetyClassifier:
    """Gọi LLM để gắn nhãn. Lỗi, quá thời gian hoặc kết quả không đọc được đều tính là `elevated`."""

    def __init__(self, config: ClassifierConfig, llm: LLM | None = None) -> None:
        self.config = config
        self._llm = llm or build_llm(profile=config.llm_profile)
        self._system_prompt = load_prompt(config.prompt).template

    async def aclassify(self, text: str) -> SafetyVerdict:
        messages = [
            ChatMessage(role=MessageRole.SYSTEM, content=self._system_prompt),
            ChatMessage(role=MessageRole.USER, content=wrap_message(text)),
        ]
        try:
            response = await asyncio.wait_for(
                self._llm.achat(messages), timeout=self.config.timeout_s
            )
        except TimeoutError:
            logger.warning("Tầng phân loại quá %.0f s, tính là elevated.", self.config.timeout_s)
            return SafetyVerdict(label="elevated", tier="fallback", reason="timeout")
        except Exception as exc:
            logger.warning("Tầng phân loại lỗi (%s), tính là elevated.", type(exc).__name__)
            return SafetyVerdict(label="elevated", tier="fallback", reason="api_error")

        parsed = parse_classifier_output(response.message.content or "")
        if parsed is None:
            logger.warning("Tầng phân loại trả kết quả không đọc được, tính là elevated.")
            return SafetyVerdict(label="elevated", tier="fallback", reason="invalid_output")
        label, reason = parsed
        return SafetyVerdict(label=label, tier="llm", reason=reason)
