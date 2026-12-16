"""Schema mô tả cấu hình (profile) cho một nhà cung cấp LLM."""

from typing import Literal

from pydantic import BaseModel, Field


class LLMProfile(BaseModel):
    """Thông số kết nối một mô hình LLM qua giao thức tương thích OpenAI."""

    provider: str = Field(..., description="Tên nhà cung cấp (groq, gemini, vllm...)")
    base_url: str = Field(..., description="Endpoint chuẩn OpenAI của nhà cung cấp")
    model: str = Field(..., description="Tên model trên endpoint")
    api_key_env: str = Field(..., description="Tên biến môi trường chứa API key")
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, gt=0)
    reasoning_effort: Literal["low", "medium", "high"] | None = Field(
        default=None,
        description="Mức suy luận của model reasoning (GPT-OSS trên Groq); None thì không gửi",
    )
    context_window: int = Field(default=128000, gt=0)
    is_chat_model: bool = Field(default=True)
    is_function_calling_model: bool = Field(default=True)
    timeout: float = Field(default=60.0, gt=0.0)
    max_retries: int = Field(default=2, ge=0)
