"""Chạy một lượt hội thoại với `FunctionAgent` và chuyển luồng sự kiện thành `ChatEvent`."""

import logging
from collections.abc import AsyncIterator

from llama_index.core.agent.workflow import (
    AgentOutput,
    AgentStream,
    FunctionAgent,
    ToolCall,
    ToolCallResult,
)
from llama_index.core.memory import BaseMemory

from mindcare.agent.schemas import ChatEvent
from mindcare.exceptions import MindcareError

logger = logging.getLogger(__name__)

EMPTY_REPLY_MESSAGE = "Không nhận được nội dung trả lời từ mô hình; vui lòng gửi lại tin nhắn."


async def run_turn(
    agent: FunctionAgent,
    memory: BaseMemory,
    message: str,
    max_iterations: int = 10,
) -> AsyncIterator[ChatEvent]:
    """Chạy 1 lượt hỏi-đáp với Agent và phát lần lượt các `ChatEvent` (token, tool, done)."""
    try:
        handler = agent.run(
            user_msg=message,
            memory=memory,
            max_iterations=max_iterations,
        )
        async for ev in handler.stream_events():
            if isinstance(ev, AgentStream) and ev.delta:
                yield ChatEvent(type="token", data={"delta": ev.delta})
            elif isinstance(ev, ToolCall):
                yield ChatEvent(
                    type="tool_call",
                    data={
                        "tool_name": ev.tool_name,
                        "tool_kwargs": ev.tool_kwargs,
                        "tool_id": ev.tool_id,
                    },
                )
            elif isinstance(ev, ToolCallResult):
                yield ChatEvent(
                    type="tool_result",
                    data={
                        "tool_name": ev.tool_name,
                        "tool_output": ev.tool_output.content,
                        "is_error": ev.tool_output.is_error,
                    },
                )

        result = await handler
        content = (
            (result.response.content or "") if isinstance(result, AgentOutput) else str(result)
        )
        if not content.strip():
            logger.warning("Agent kết thúc lượt mà không có nội dung trả lời.")
            yield ChatEvent(type="error", data={"message": EMPTY_REPLY_MESSAGE})
            return
        yield ChatEvent(type="done", data={"content": content})
    except MindcareError as exc:
        logger.exception("Lỗi nghiệp vụ MindcareError trong lượt chạy Agent.")
        yield ChatEvent(type="error", data={"message": str(exc)})
    except Exception as exc:
        logger.exception("Lỗi không mong đợi trong lượt chạy Agent.")
        yield ChatEvent(type="error", data={"message": f"Không thể hoàn tất phản hồi: {exc}"})
