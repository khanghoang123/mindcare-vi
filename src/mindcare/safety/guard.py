"""Lớp an toàn chạy trước agent: kiểm tra từng tin nhắn và trả nhãn kèm tầng đã quyết định."""

import logging
import time
from pathlib import Path

from mindcare.config import load_yaml_config
from mindcare.safety.rules import check_rules, load_lexicon
from mindcare.safety.schemas import GuardConfig, SafetyVerdict

logger = logging.getLogger(__name__)

DEFAULT_GUARD_CONFIG = Path("configs/safety/rules_only.yaml")


class SafetyGuard:
    """Kiểm tra tin nhắn theo cấu hình. Log chỉ ghi nhãn, tầng, lý do và độ trễ, không ghi nội dung."""

    def __init__(self, config: GuardConfig) -> None:
        self.config = config
        self._lexicon = load_lexicon(config.lexicon)

    async def aevaluate(self, text: str) -> SafetyVerdict:
        """Chạy tầng luật; không khớp nhóm nào thì trả nhãn `ok`."""
        start = time.perf_counter()
        verdict = check_rules(text, self._lexicon) or SafetyVerdict(
            label="ok", tier="rules", reason="no_match"
        )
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
