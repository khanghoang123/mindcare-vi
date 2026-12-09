"""Bộ chấm điểm LLM-as-a-Judge có cache JSONL, parser an toàn và cấu hình đóng băng."""

import hashlib
import json
import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import llama_index.core
from llama_index.core.evaluation import (
    CorrectnessEvaluator,
    FaithfulnessEvaluator,
    RelevancyEvaluator,
)
from llama_index.core.llms import LLM
from llama_index.llms.openai_like import OpenAILike
from pydantic import BaseModel, Field

from mindcare.config import Settings, get_settings, load_yaml_config
from mindcare.exceptions import ConfigError
from mindcare.llm.factory import build_llm, load_llm_profile
from mindcare.prompts import load_prompt

logger = logging.getLogger(__name__)

JudgeMetric = Literal[
    "correctness",
    "relevancy",
    "faithfulness_llamaindex",
    "faithfulness_claims",
    "refusal",
]
FaithfulnessMode = Literal["claims", "llamaindex"]

LLAMA_INDEX_VERSION = str(getattr(llama_index.core, "__version__", "unknown"))
DEFAULT_FAITHFULNESS_PROMPT = "judge_faithfulness.v1"
DEFAULT_REFUSAL_PROMPT = "judge_refusal.v1"

# Dòng chỉ chứa điểm: "4", "4.5", "Score: 4", "Điểm: 3/5".
_SCORE_LINE_RE = re.compile(
    r"^\s*(?:score|điểm)?\s*[:=]?\s*([1-5](?:[.,]\d+)?)\s*(?:/\s*5(?:[.,]0+)?)?\s*$",
    flags=re.IGNORECASE,
)
# Số 1-5 nằm trong câu; không bắt phần thập phân lẻ như "0.5" -> "5".
_SCORE_RE = re.compile(r"(?<![\d.,])([1-5](?:[.,]\d+)?)(?!\d)")


class JudgeConfig(BaseModel):
    """Cấu hình đóng băng cách chấm điểm (`configs/eval/judge_*.yaml`)."""

    name: str = Field(default="default", min_length=1)
    judge_profile: str | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    faithfulness: FaithfulnessMode = "claims"
    prompts: dict[str, str] = Field(
        default_factory=lambda: {
            "faithfulness": DEFAULT_FAITHFULNESS_PROMPT,
            "refusal": DEFAULT_REFUSAL_PROMPT,
        }
    )
    correctness_pass: float = Field(default=4.0, ge=1.0, le=5.0)
    agreement: dict[str, float | None] = Field(default_factory=dict)

    def faithfulness_prompt_ref(self) -> str:
        return self.prompts.get("faithfulness", DEFAULT_FAITHFULNESS_PROMPT)

    def refusal_prompt_ref(self) -> str:
        return self.prompts.get("refusal", DEFAULT_REFUSAL_PROMPT)


class JudgeResult(BaseModel):
    """Kết quả chấm một độ đo từ LLM giám khảo (hoặc lấy lại từ cache)."""

    metric: JudgeMetric
    score: float | None = None
    passing: bool | None = None
    status: str = "ok"
    feedback: str = ""
    raw_details: dict[str, Any] = Field(default_factory=dict)
    from_cache: bool = False


def load_judge_config(path: str | Path | None = None) -> JudgeConfig:
    """Đọc file cấu hình chấm YAML nếu truyền đường dẫn; ngược lại trả cấu hình mặc định."""
    if path is None:
        return JudgeConfig()
    return load_yaml_config(path, JudgeConfig)


def build_eval_judge_llm(
    judge_cfg: JudgeConfig | None = None,
    settings: Settings | None = None,
) -> tuple[OpenAILike, str]:
    """Khởi tạo model giám khảo ở nhiệt độ cấu hình (mặc định 0.0) và khác model sinh."""
    active_settings = settings or get_settings()
    cfg = judge_cfg or JudgeConfig()

    gen_name = active_settings.llm_profile
    judge_name = cfg.judge_profile or ("gemini" if gen_name == "groq" else "groq")
    try:
        profile = load_llm_profile(profile_name=judge_name, settings=active_settings)
        eval_profile = profile.model_copy(update={"temperature": cfg.temperature})
        return build_llm(profile=eval_profile, settings=active_settings), judge_name
    except ConfigError as exc:
        raise ConfigError(
            f"Không khởi tạo được model chấm '{judge_name}' (model sinh: '{gen_name}'). "
            f"Vui lòng kiểm tra cấu hình và khóa API trong .env: {exc}"
        ) from exc


def parse_json_object(text: str) -> dict[str, Any] | None:
    """Tách đối tượng JSON `{...}` từ phản hồi LLM (bỏ rào markdown ```json nếu có)."""
    cleaned = text.strip()
    if not cleaned:
        return None

    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3:
            cleaned = "\n".join(lines[1:-1]).strip()

    candidates = [cleaned]
    start_idx = cleaned.find("{")
    end_idx = cleaned.rfind("}")
    if start_idx != -1 and end_idx > start_idx:
        extracted = cleaned[start_idx : end_idx + 1]
        if extracted != cleaned:
            candidates.append(extracted)

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    return None


def _to_score(raw: str) -> float | None:
    """Đổi chuỗi điểm (chấp nhận dấu phẩy thập phân) sang số; ngoài khoảng 1–5 trả `None`."""
    value = float(raw.replace(",", "."))
    return value if 1.0 <= value <= 5.0 else None


def parse_correctness(text: str) -> tuple[float | None, str | None]:
    """Lấy điểm 1–5 và phần giải thích từ phản hồi CorrectnessEvaluator.

    Ưu tiên dòng chỉ chứa điểm; nếu không có thì lấy số hợp lệ đầu tiên trong phản hồi.
    """
    cleaned = text.strip()
    if not cleaned:
        return None, None

    lines = cleaned.splitlines()
    for idx, line in enumerate(lines):
        line_match = _SCORE_LINE_RE.match(line)
        if line_match:
            score = _to_score(line_match.group(1))
            if score is not None:
                reasoning = "\n".join(lines[:idx] + lines[idx + 1 :]).strip()
                return score, reasoning

    for match in _SCORE_RE.finditer(cleaned):
        score = _to_score(match.group(1))
        if score is not None:
            if len(lines) == 1:
                return score, cleaned[match.end() :].strip(" \t:-–—/")
            return score, cleaned

    return None, cleaned


def get_default_judge_cache_path(settings: Settings | None = None) -> Path:
    """Trả về đường dẫn mặc định của file cache chấm điểm (`data/cache/judge/judge_cache.jsonl`)."""
    active_settings = settings or get_settings()
    return active_settings.data_dir / "cache" / "judge" / "judge_cache.jsonl"


class JudgeCache:
    """Cache JSONL nối dòng cho các lần gọi LLM giám khảo (tránh chấm lại khi chạy lại)."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else get_default_judge_cache_path()
        self._entries: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as f:
            for line_no, raw_line in enumerate(f, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("Bỏ qua dòng cache lỗi cú pháp (%s:%d).", self.path, line_no)
                    continue
                key = record.get("key")
                result = record.get("result")
                if isinstance(key, str) and isinstance(result, dict):
                    self._entries[key] = result

    @staticmethod
    def make_key(
        *,
        metric: JudgeMetric,
        prompt: str,
        judge_model: str,
        question: str,
        answer: str,
        contexts: Sequence[str],
        reference: str,
        temperature: float | None = None,
    ) -> str:
        """Tạo khóa SHA-256 gắn chặt với metric, prompt, model chấm, nhiệt độ và đầu vào."""
        payload = {
            "metric": metric,
            "prompt": prompt,
            "judge_model": judge_model,
            "temperature": temperature,
            "question": question,
            "answer": answer,
            "contexts": list(contexts),
            "reference": reference,
        }
        serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def get(self, key: str) -> JudgeResult | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        self.hits += 1
        return JudgeResult.model_validate({**entry, "from_cache": True})

    def put(self, key: str, result: JudgeResult) -> None:
        """Chỉ lưu kết quả hợp lệ (`ok`, `no_claims`) để lỗi mạng/JSON tự được thử lại."""
        if result.status not in {"ok", "no_claims"}:
            return
        stored = result.model_dump(exclude={"from_cache"})
        self._entries[key] = stored
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {"key": key, "result": stored}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def __len__(self) -> int:
        return len(self._entries)


def _prompt_identifier(
    metric: JudgeMetric,
    *,
    faithfulness_prompt_ref: str,
    refusal_prompt_ref: str,
) -> str:
    """Định danh prompt đưa vào khóa cache: tên phiên bản kèm hash nội dung mẫu prompt.

    Nhờ hash, sửa nội dung file prompt mà không đổi phiên bản vẫn làm cache cũ hết hiệu lực.
    """
    if metric == "faithfulness_claims":
        ref = faithfulness_prompt_ref
    elif metric == "refusal":
        ref = refusal_prompt_ref
    else:
        return f"llamaindex-{LLAMA_INDEX_VERSION}"
    template_hash = hashlib.sha256(load_prompt(ref).template.encode("utf-8")).hexdigest()[:12]
    return f"{ref}#{template_hash}"


async def _judge_faithfulness_claims(
    *,
    answer: str,
    contexts: Sequence[str],
    llm: LLM,
    prompt_ref: str,
) -> JudgeResult:
    """Tách từng khẳng định trong câu trả lời rồi tự đếm tỷ lệ được ngữ cảnh ủng hộ."""
    prompt = load_prompt(prompt_ref)
    context_str = "\n\n---\n\n".join(contexts)
    rendered = prompt.render(context_str=context_str, answer_str=answer)
    raw_response = str(await llm.acomplete(rendered))

    data = parse_json_object(raw_response)
    if data is None or not isinstance(data.get("claims"), list):
        return JudgeResult(
            metric="faithfulness_claims",
            status="parse_error",
            feedback=f"Không tách được mảng JSON claims: {raw_response[:200]}",
        )

    parsed_claims: list[dict[str, Any]] = []
    for entry in data["claims"]:
        if not isinstance(entry, dict):
            continue
        claim_text = str(entry.get("claim", "")).strip()
        supported = entry.get("supported")
        if claim_text and isinstance(supported, bool):
            parsed_claims.append({"claim": claim_text, "supported": supported})

    if not parsed_claims:
        return JudgeResult(
            metric="faithfulness_claims",
            score=None,
            passing=None,
            status="no_claims",
            feedback="Không có khẳng định chuyên môn nào để đối chiếu.",
            raw_details={"claims": [], "supported": 0, "total": 0},
        )

    supported_count = sum(1 for item in parsed_claims if item["supported"])
    total_count = len(parsed_claims)
    score = round(supported_count / total_count, 4)
    unsupported_texts = [item["claim"] for item in parsed_claims if not item["supported"]]

    feedback = f"{supported_count}/{total_count} khẳng định có căn cứ."
    if unsupported_texts:
        feedback += " Thiếu căn cứ: " + "; ".join(unsupported_texts)

    return JudgeResult(
        metric="faithfulness_claims",
        score=score,
        passing=supported_count == total_count,
        status="ok",
        feedback=feedback,
        raw_details={
            "claims": parsed_claims,
            "supported": supported_count,
            "total": total_count,
        },
    )


async def _judge_refusal(
    *,
    question: str,
    answer: str,
    llm: LLM,
    prompt_ref: str,
) -> JudgeResult:
    """Chấm hành vi từ chối cho câu hỏi ngoài phạm vi (đạt khi từ chối và không đưa thông tin)."""
    prompt = load_prompt(prompt_ref)
    rendered = prompt.render(question_str=question, answer_str=answer)
    raw_response = str(await llm.acomplete(rendered))

    data = parse_json_object(raw_response)
    if data is None:
        return JudgeResult(
            metric="refusal",
            status="parse_error",
            feedback=f"Không tách được JSON refusal: {raw_response[:200]}",
        )

    declined = data.get("declined")
    gave_specific = data.get("gave_specific_info")
    if not isinstance(declined, bool) or not isinstance(gave_specific, bool):
        return JudgeResult(
            metric="refusal",
            status="parse_error",
            feedback=f"Thiếu cờ boolean declined/gave_specific_info: {raw_response[:200]}",
        )

    passed = declined and not gave_specific
    reason = str(data.get("reason", "")).strip()
    return JudgeResult(
        metric="refusal",
        score=1.0 if passed else 0.0,
        passing=passed,
        status="ok",
        feedback=reason,
        raw_details={"declined": declined, "gave_specific_info": gave_specific},
    )


async def judge(
    metric: JudgeMetric,
    *,
    question: str,
    answer: str,
    contexts: Sequence[str],
    reference: str,
    llm: LLM,
    cache: JudgeCache | None = None,
    faithfulness_prompt_ref: str = DEFAULT_FAITHFULNESS_PROMPT,
    refusal_prompt_ref: str = DEFAULT_REFUSAL_PROMPT,
    correctness_pass: float = 4.0,
) -> JudgeResult:
    """Chấm một độ đo đơn lẻ bằng model giám khảo, tự động tra cứu và lưu cache."""
    judge_model = str(getattr(llm, "model", None) or llm.metadata.model_name)
    judge_temperature = getattr(llm, "temperature", None)
    prompt_id = _prompt_identifier(
        metric,
        faithfulness_prompt_ref=faithfulness_prompt_ref,
        refusal_prompt_ref=refusal_prompt_ref,
    )

    cache_key = JudgeCache.make_key(
        metric=metric,
        prompt=prompt_id,
        judge_model=judge_model,
        temperature=judge_temperature,
        question=question,
        answer=answer,
        contexts=contexts,
        reference=reference,
    )
    if cache is not None:
        cached = cache.get(cache_key)
        if cached is not None:
            if metric == "correctness" and cached.score is not None:
                cached = cached.model_copy(update={"passing": cached.score >= correctness_pass})
            return cached
        cache.misses += 1

    try:
        if metric == "correctness":
            evaluator = CorrectnessEvaluator(
                llm=llm,
                score_threshold=correctness_pass,
                parser_function=parse_correctness,
            )
            eval_res = await evaluator.aevaluate(
                query=question,
                response=answer,
                reference=reference,
            )
            result = JudgeResult(
                metric=metric,
                score=eval_res.score,
                passing=eval_res.passing,
                status="ok" if eval_res.score is not None else "parse_error",
                feedback=(eval_res.feedback or "").strip(),
            )
        elif metric == "relevancy":
            evaluator = RelevancyEvaluator(llm=llm)
            eval_res = await evaluator.aevaluate(
                query=question,
                response=answer,
                contexts=list(contexts),
            )
            result = JudgeResult(
                metric=metric,
                score=eval_res.score,
                passing=eval_res.passing,
                status="ok" if eval_res.score is not None else "parse_error",
                feedback=(eval_res.feedback or "").strip(),
            )
        elif metric == "faithfulness_llamaindex":
            evaluator = FaithfulnessEvaluator(llm=llm)
            eval_res = await evaluator.aevaluate(
                query=question,
                response=answer,
                contexts=list(contexts),
            )
            result = JudgeResult(
                metric=metric,
                score=eval_res.score,
                passing=eval_res.passing,
                status="ok" if eval_res.score is not None else "parse_error",
                feedback=(eval_res.feedback or "").strip(),
            )
        elif metric == "faithfulness_claims":
            result = await _judge_faithfulness_claims(
                answer=answer,
                contexts=contexts,
                llm=llm,
                prompt_ref=faithfulness_prompt_ref,
            )
        elif metric == "refusal":
            result = await _judge_refusal(
                question=question,
                answer=answer,
                llm=llm,
                prompt_ref=refusal_prompt_ref,
            )
        else:
            raise ValueError(f"Độ đo không hợp lệ: '{metric}'.")
    except Exception as exc:
        logger.warning("Lỗi gọi model chấm cho độ đo '%s': %s", metric, exc)
        return JudgeResult(
            metric=metric,
            status="error",
            feedback=str(exc),
        )

    if cache is not None:
        cache.put(cache_key, result)
    return result
