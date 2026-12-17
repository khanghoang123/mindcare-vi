"""Factory khởi tạo đối tượng LLM của LlamaIndex từ file profile YAML."""

from llama_index.llms.openai_like import OpenAILike

from mindcare.config import Settings, get_settings, load_yaml_config
from mindcare.exceptions import ConfigError
from mindcare.llm.base import LLMProfile


def load_llm_profile(
    profile_name: str | None = None,
    settings: Settings | None = None,
) -> LLMProfile:
    """Nạp cấu hình LLM từ `configs/llm/<profile_name>.yaml`."""
    active_settings = settings or get_settings()
    name = profile_name or active_settings.llm_profile
    profile_path = active_settings.configs_dir / "llm" / f"{name}.yaml"
    return load_yaml_config(profile_path, LLMProfile)


def build_llm(
    profile: LLMProfile | str | None = None,
    settings: Settings | None = None,
) -> OpenAILike:
    """Khởi tạo đối tượng `OpenAILike` từ LLMProfile hoặc tên profile."""
    active_settings = settings or get_settings()
    resolved_profile = (
        profile
        if isinstance(profile, LLMProfile)
        else load_llm_profile(profile_name=profile, settings=active_settings)
    )
    api_key = active_settings.resolve_api_key(resolved_profile.api_key_env)
    # `OpenAILike` gộp `additional_kwargs` vào thân request gửi tới nhà cung cấp.
    additional_kwargs = (
        {"reasoning_effort": resolved_profile.reasoning_effort}
        if resolved_profile.reasoning_effort is not None
        else {}
    )

    return OpenAILike(
        model=resolved_profile.model,
        api_base=resolved_profile.base_url,
        api_key=api_key,
        temperature=resolved_profile.temperature,
        max_tokens=resolved_profile.max_tokens,
        context_window=resolved_profile.context_window,
        is_chat_model=resolved_profile.is_chat_model,
        is_function_calling_model=resolved_profile.is_function_calling_model,
        timeout=resolved_profile.timeout,
        max_retries=resolved_profile.max_retries,
        additional_kwargs=additional_kwargs,
    )


def build_judge_llm(
    profile: LLMProfile | str | None = None,
    settings: Settings | None = None,
) -> OpenAILike:
    """Khởi tạo LLM làm giám khảo chấm điểm (luôn ưu tiên khác model sinh câu trả lời)."""
    active_settings = settings or get_settings()
    if profile is not None:
        return build_llm(profile=profile, settings=active_settings)

    gen_name = active_settings.llm_profile
    judge_name = "gemini" if gen_name == "groq" else "groq"
    try:
        return build_llm(profile=judge_name, settings=active_settings)
    except ConfigError as exc:
        raise ConfigError(
            f"Model chấm điểm ('{judge_name}') phải khác model sinh ('{gen_name}'). "
            f"Vui lòng bổ sung khóa API cho '{judge_name}' trong file .env."
        ) from exc
