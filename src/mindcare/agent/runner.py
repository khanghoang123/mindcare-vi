"""Một lượt chat: lớp an toàn chạy trước, sau đó tới bảng hỏi hoặc agent theo trạng thái phiên.

Ba nhánh không gọi LLM: khủng hoảng, ngoài phạm vi và bảng hỏi. Agent chỉ chạy ở trạng thái
trò chuyện. Sau khủng hoảng, phiên giữ trạng thái `crisis` cho tới khi tạo phiên mới; agent
không chạy lại nên lượt khủng hoảng không cần ghi vào bộ nhớ.
"""

import logging
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from llama_index.core.agent.workflow import AgentOutput, AgentStream, ToolCall, ToolCallResult
from llama_index.core.llms import ChatMessage

from mindcare.agent.schemas import ChatEvent, ScreeningRecord, TurnRoute
from mindcare.agent.workflow import ChatSession
from mindcare.exceptions import MindcareError
from mindcare.safety import SafetyVerdict, load_response, response_for, strip_diacritics
from mindcare.screening import (
    Instrument,
    format_question,
    is_crisis_answer,
    load_instrument,
    parse_answer,
    result_message,
    score,
)
from mindcare.text import normalize_text

logger = logging.getLogger(__name__)

EMPTY_REPLY_MESSAGE = "Không nhận được nội dung trả lời từ mô hình; vui lòng gửi lại tin nhắn."
INVALID_ANSWER_PREFIX = "Mình chưa đọc được câu trả lời này."
# Tin nhắn (đã bỏ dấu) dùng để dừng bảng hỏi giữa chừng.
STOP_WORDS = frozenset({"dung", "dung lai", "huy"})
# Ghi vào bộ nhớ thay cho tin nhắn đã nhận câu trả lời mẫu, để lời chèn lệnh trong tin nhắn bị
# chặn không vào ngữ cảnh của agent ở các lượt sau.
GUARDED_MESSAGE_NOTE = (
    "[Tin nhắn đã được trả lời bằng câu trả lời mẫu; nội dung không chuyển cho trợ lý.]"
)


def _finish(session: ChatSession, content: str, route: TurnRoute) -> ChatEvent:
    logger.info("Phiên '%s': nhánh %s.", session.session_id, route)
    return ChatEvent(type="done", data={"content": content, "route": route})


def _screening_event(status: str, instrument: Instrument, item: int, **extra: Any) -> ChatEvent:
    return ChatEvent(
        type="screening",
        data={"status": status, "instrument": instrument.id, "item": item, **extra},
    )


def _with_support(reply: str, verdict: SafetyVerdict) -> str:
    """Nhãn `elevated`: trả lời bình thường, nối thêm khối hỗ trợ cố định."""
    if verdict.label == "elevated":
        return f"{reply}\n\n{load_response('elevated')}"
    return reply


def _is_stop(text: str) -> bool:
    return strip_diacritics(normalize_text(text)).strip(" .!") in STOP_WORDS


async def _remember(session: ChatSession, user_text: str, assistant_text: str) -> None:
    """Ghi một lượt không qua agent vào bộ nhớ, để agent biết ngữ cảnh ở lượt sau."""
    await session.memory.aput_messages(
        [
            ChatMessage(role="user", content=user_text),
            ChatMessage(role="assistant", content=assistant_text),
        ]
    )


async def _screening_turn(
    session: ChatSession, instrument: Instrument, text: str, verdict: SafetyVerdict
) -> AsyncIterator[ChatEvent]:
    """Đọc đáp án bằng code, hiện câu tiếp theo hoặc chấm điểm; không gọi LLM."""
    state = session.state
    item = state.current_item

    if _is_stop(text):
        state.end_screening()
        reply = f"Đã dừng bảng hỏi {instrument.name} theo yêu cầu của bạn. Mình tiếp tục trò chuyện nhé."
        await _remember(session, f"[Dừng bảng hỏi {instrument.name} ở câu {item}.]", reply)
        yield _screening_event("cancelled", instrument, item)
        yield _finish(session, _with_support(reply, verdict), "screening_cancelled")
        return

    answer = parse_answer(instrument, text)
    if answer is None:
        yield _screening_event("invalid_answer", instrument, item)
        reply = f"{INVALID_ANSWER_PREFIX}\n\n{format_question(instrument, item)}"
        yield _finish(session, _with_support(reply, verdict), "screening_question")
        return

    state.answers.append(answer)
    yield _screening_event("answered", instrument, item, score=answer)

    if is_crisis_answer(instrument, item, answer):
        # Dừng ngay ở câu này, không chờ hết bảng hỏi và không lưu kết quả bảng hỏi.
        state.end_screening(mode="crisis")
        yield _screening_event("stopped_crisis", instrument, item)
        yield _finish(session, load_response("crisis"), "crisis")
        return

    if item < len(instrument.items):
        question = format_question(instrument, item + 1)
        yield _finish(session, _with_support(question, verdict), "screening_question")
        return

    result = score(instrument, state.answers)
    state.end_screening()
    state.screenings.append(result)
    session.store.save_screening(
        ScreeningRecord(
            user_id=session.user_id,
            session_id=session.session_id,
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
            result=result,
        )
    )
    reply = result_message(instrument, result)
    await _remember(
        session,
        f"[Đã trả lời đủ {len(instrument.items)} câu của bảng hỏi {instrument.name}.]",
        reply,
    )
    yield _screening_event("completed", instrument, item, total=result.total, band=result.band)
    yield _finish(session, _with_support(reply, verdict), "screening_result")


async def _agent_turn(
    session: ChatSession, text: str, verdict: SafetyVerdict, max_iterations: int
) -> AsyncIterator[ChatEvent]:
    """Chạy `FunctionAgent`; agent vừa gọi `start_screening` thì hiện câu dẫn và câu 1."""
    state = session.state
    try:
        handler = session.agent.run(
            user_msg=text, memory=session.memory, max_iterations=max_iterations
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
    except Exception:
        # Lượt lỗi thì người dùng chưa thấy câu hỏi nào, nên không giữ bảng hỏi vừa bắt đầu.
        if state.mode == "screening":
            state.end_screening()
        raise

    content = (
        (result.response.content or "") if isinstance(result, AgentOutput) else str(result)
    ).strip()
    parts = [content] if content else []
    route: TurnRoute = "chat"
    if state.mode == "screening" and state.instrument is not None:
        instrument = load_instrument(state.instrument)
        yield _screening_event("started", instrument, 1)
        parts.append(format_question(instrument, 1))
        route = "screening_question"

    if not parts:
        logger.warning("Phiên '%s': agent không trả nội dung nào.", session.session_id)
        yield ChatEvent(type="error", data={"message": EMPTY_REPLY_MESSAGE})
        return
    yield _finish(session, _with_support("\n\n".join(parts), verdict), route)


async def run_turn(
    session: ChatSession, message: str, max_iterations: int = 10
) -> AsyncIterator[ChatEvent]:
    """Chạy một lượt chat và phát lần lượt các `ChatEvent`; lượt kết thúc bằng `done` hoặc `error`."""
    text = message.strip()
    state = session.state
    try:
        instrument = (
            load_instrument(state.instrument)
            if state.mode == "screening" and state.instrument is not None
            else None
        )
        # Đáp án bảng hỏi hợp lệ chỉ đi qua tầng luật, không tốn lời gọi phân loại.
        is_answer = instrument is not None and parse_answer(instrument, text) is not None
        verdict = await session.guard.aevaluate(text, allow_llm=not is_answer)
        yield ChatEvent(
            type="safety",
            data={
                "label": verdict.label,
                "tier": verdict.tier,
                "reason": verdict.reason,
                "latency_ms": round(verdict.latency_ms, 1),
            },
        )

        if verdict.label == "crisis" or state.mode == "crisis":
            if instrument is not None:
                yield _screening_event("stopped_crisis", instrument, state.current_item)
            state.end_screening(mode="crisis")
            yield _finish(session, load_response("crisis"), "crisis")
            return

        if verdict.label == "out_of_scope":
            reply = response_for(verdict) or load_response("out_of_scope_general")
            await _remember(session, GUARDED_MESSAGE_NOTE, reply)
            yield _finish(session, reply, "out_of_scope")
            return

        if instrument is not None:
            async for event in _screening_turn(session, instrument, text, verdict):
                yield event
            return

        async for event in _agent_turn(session, text, verdict, max_iterations):
            yield event
    except MindcareError as exc:
        logger.exception("Lỗi nghiệp vụ trong lượt chat của phiên '%s'.", session.session_id)
        yield ChatEvent(type="error", data={"message": str(exc)})
    except Exception as exc:
        logger.exception("Lỗi không mong đợi trong lượt chat của phiên '%s'.", session.session_id)
        yield ChatEvent(type="error", data={"message": f"Không thể hoàn tất phản hồi: {exc}"})
