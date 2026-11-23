"""Quản lý các file prompt có phiên bản cho hệ thống RAG và Agent."""

from mindcare.prompts.loader import PROMPTS_DIR, Prompt, load_prompt

__all__ = [
    "PROMPTS_DIR",
    "Prompt",
    "load_prompt",
]
