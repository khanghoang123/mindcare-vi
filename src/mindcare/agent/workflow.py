"""Khởi tạo `FunctionAgent` của LlamaIndex 0.14 từ prompt hệ thống và danh sách tool."""

from collections.abc import Sequence

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.llms import LLM
from llama_index.core.tools import BaseTool

from mindcare.config import Settings
from mindcare.llm import build_llm
from mindcare.prompts import load_prompt


def build_agent(
    tools: Sequence[BaseTool],
    llm: LLM | None = None,
    prompt_ref: str = "agent_system.v1",
    settings: Settings | None = None,
) -> FunctionAgent:
    """Khởi tạo `FunctionAgent` gắn danh sách công cụ và system prompt có phiên bản."""
    active_llm = llm or build_llm(settings=settings)
    prompt = load_prompt(prompt_ref)
    return FunctionAgent(
        tools=list(tools),
        llm=active_llm,
        system_prompt=prompt.template,
    )
