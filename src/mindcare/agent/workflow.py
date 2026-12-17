"""Phiên trò chuyện: trạng thái do code quản lý, `FunctionAgent` (4 tool) và bộ nhớ `Memory`."""

from collections.abc import Sequence
from dataclasses import dataclass
from uuid import uuid4

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.llms import LLM
from llama_index.core.memory import Memory
from llama_index.core.tools import BaseTool

from mindcare.agent.schemas import SessionState
from mindcare.agent.store import SessionStore, validate_user_id
from mindcare.agent.tools import make_tools
from mindcare.config import Settings
from mindcare.llm import build_llm
from mindcare.prompts import load_prompt
from mindcare.retrieval import RagEngine
from mindcare.safety import SafetyGuard

DEFAULT_AGENT_PROMPT = "agent_system.v2"
# Hạn mức lịch sử hội thoại gửi kèm mỗi lời gọi agent, đếm bằng tokenizer mặc định của
# LlamaIndex (cl100k; với tiếng Việt, cl100k đếm nhiều token hơn tokenizer của gpt-oss).
# Mỗi lời gọi còn gửi system prompt và mô tả 4 tool (khoảng 2.200 token cl100k), nên tổng
# một lời gọi tối đa khoảng 6.200 token, dưới hạn mức token/phút của Groq. Vượt hạn mức thì
# bỏ các lượt cũ nhất, giữ trọn từng lượt.
MEMORY_TOKEN_LIMIT = 4000


def build_agent(
    tools: Sequence[BaseTool],
    llm: LLM | None = None,
    prompt_ref: str = DEFAULT_AGENT_PROMPT,
    settings: Settings | None = None,
) -> FunctionAgent:
    """Khởi tạo `FunctionAgent` với danh sách tool và system prompt có phiên bản."""
    active_llm = llm or build_llm(settings=settings)
    prompt = load_prompt(prompt_ref)
    return FunctionAgent(tools=list(tools), llm=active_llm, system_prompt=prompt.template)


def build_memory(session_id: str, token_limit: int = MEMORY_TOKEN_LIMIT) -> Memory:
    """Bộ nhớ ngắn hạn của phiên (SQLite trong RAM); không dùng memory block nên lịch sử
    hội thoại được dùng toàn bộ hạn mức."""
    return Memory.from_defaults(
        session_id=session_id,
        token_limit=token_limit,
        chat_history_token_ratio=1.0,
        token_flush_size=max(1, token_limit // 10),
    )


@dataclass
class ChatSession:
    """Một phiên trò chuyện của một người dùng. `user_id` gắn lúc tạo phiên, không đi qua LLM."""

    user_id: str
    session_id: str
    agent: FunctionAgent
    memory: Memory
    guard: SafetyGuard
    store: SessionStore
    state: SessionState


def create_session(
    user_id: str,
    *,
    engine: RagEngine,
    guard: SafetyGuard,
    store: SessionStore,
    llm: LLM | None = None,
    prompt_ref: str = DEFAULT_AGENT_PROMPT,
    token_limit: int = MEMORY_TOKEN_LIMIT,
) -> ChatSession:
    """Tạo phiên mới: tool gắn `user_id`, `session_id` và trạng thái phiên qua closure."""
    validate_user_id(user_id)
    session_id = uuid4().hex
    state = SessionState()
    tools = make_tools(
        engine=engine, store=store, state=state, user_id=user_id, session_id=session_id
    )
    return ChatSession(
        user_id=user_id,
        session_id=session_id,
        agent=build_agent(tools, llm=llm, prompt_ref=prompt_ref),
        memory=build_memory(session_id, token_limit),
        guard=guard,
        store=store,
        state=state,
    )
