"""Bốn tool của agent. Định danh, trạng thái phiên và nguồn tra cứu nằm trong closure.

Chữ ký mà LLM thấy không có `user_id` hay `session_id`, nên LLM không điền hay đổi được định
danh. Nguồn trong bản tổng kết cũng lấy từ kết quả tra cứu thật của phiên, không do LLM viết.
"""

import logging
from datetime import UTC, datetime

from llama_index.core.tools import FunctionTool

from mindcare.agent.schemas import RelatedTopic, SessionState, SessionSummary
from mindcare.agent.store import SessionStore
from mindcare.exceptions import MindcareError
from mindcare.retrieval import RagEngine, disorder_label, format_citation
from mindcare.safety import load_response, strip_diacritics
from mindcare.screening import InstrumentId, load_instrument
from mindcare.text import normalize_text

logger = logging.getLogger(__name__)

# Số kết quả bảng hỏi tối đa `get_history` trả cho LLM, để giữ ngữ cảnh ngắn.
HISTORY_LIMIT = 10


def _match_key(text: str) -> str:
    """Khóa so khớp tên chủ đề: chữ thường, bỏ dấu (gộp cách bỏ dấu `toả` và `tỏa`)."""
    return strip_diacritics(normalize_text(text))


def match_topics(
    topics: list[str], looked_up: list[tuple[str | None, str]]
) -> tuple[list[RelatedTopic], list[str]]:
    """Ghép mỗi tên chủ đề với nguồn đã tra cứu có tên rối loạn trùng hoặc chứa nhau.

    `looked_up` là các cặp (tên rối loạn của chunk, trích nguồn). Trả về chủ đề giữ lại kèm
    nguồn, và danh sách tên bị bỏ vì không khớp nguồn nào.
    """
    kept: list[RelatedTopic] = []
    dropped: list[str] = []
    for topic in topics:
        name = topic.strip()
        key = _match_key(name)
        if not key:
            continue
        sources = [
            citation
            for label, citation in looked_up
            if label and (_match_key(label) in key or key in _match_key(label))
        ]
        if sources:
            kept.append(RelatedTopic(name=name, sources=list(dict.fromkeys(sources))))
        else:
            dropped.append(name)
    return kept, dropped


def _clean(items: list[str]) -> list[str]:
    return [item.strip() for item in items if item.strip()]


def make_tools(
    *,
    engine: RagEngine,
    store: SessionStore,
    state: SessionState,
    user_id: str,
    session_id: str,
) -> list[FunctionTool]:
    """Tạo 4 tool gắn với một phiên: tra cứu, bắt đầu bảng hỏi, lưu tổng kết, xem lịch sử."""
    looked_up: list[tuple[str | None, str]] = []

    async def lookup_dsm5(query: str) -> str:
        """Tra cứu tài liệu DSM-5 tiếng Việt; trả về câu trả lời kèm các dòng nguồn.

        Args:
            query: Câu tra cứu tiếng Việt: biểu hiện chính và thời gian kéo dài, hoặc tên rối loạn.
        """
        try:
            result = await engine.aanswer(query)
        except MindcareError:
            logger.exception("lookup_dsm5 lỗi ở phiên '%s'.", session_id)
            return "Không tra cứu được tài liệu lúc này."

        if result.refused or not result.chunks:
            return result.answer

        citations: list[str] = []
        for chunk in result.chunks:
            citation = format_citation(chunk)
            citations.append(citation)
            if all(citation != seen for _, seen in looked_up):
                looked_up.append((disorder_label(chunk), citation))
        sources_block = "\n".join(f"- {citation}" for citation in citations)
        return f"{result.answer}\n\nNguồn tham khảo:\n{sources_block}"

    async def start_screening(instrument: InstrumentId) -> str:
        """Bắt đầu bảng hỏi sàng lọc. Chỉ gọi khi người dùng đã đồng ý làm bảng hỏi.

        Hệ thống tự hiện từng câu hỏi và tự chấm điểm.

        Args:
            instrument: "phq9" (tâm trạng trong 2 tuần qua) hoặc "gad7" (lo lắng trong 2 tuần qua).
        """
        name = load_instrument(instrument).name
        state.start_screening(instrument)
        logger.info("Phiên '%s' bắt đầu bảng hỏi %s.", session_id, instrument)
        return (
            f"Đã bắt đầu bảng hỏi {name}. Hệ thống sẽ hiện câu hỏi ngay sau câu trả lời của bạn; "
            "chỉ cần báo ngắn gọn là bảng hỏi bắt đầu, không tự đặt câu hỏi."
        )

    async def save_session_summary(
        symptoms: list[str], related_topics: list[str], next_steps: list[str]
    ) -> str:
        """Lưu bản tổng kết phiên khi người dùng muốn kết thúc. Mỗi phiên chỉ lưu một lần.

        Thời điểm, kết quả bảng hỏi và nguồn do hệ thống tự thêm.

        Args:
            symptoms: Các biểu hiện người dùng đã kể, mỗi ý một dòng ngắn.
            related_topics: Tên rối loạn có trong dòng nguồn của kết quả lookup_dsm5; để trống nếu chưa tra cứu.
            next_steps: 1-3 gợi ý nhẹ nhàng cho người dùng.
        """
        if state.summary_saved:
            return "Phiên này đã có bản tổng kết; không lưu thêm."
        topics, dropped = match_topics(_clean(related_topics), looked_up)
        summary = SessionSummary(
            user_id=user_id,
            session_id=session_id,
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
            symptoms=_clean(symptoms),
            screenings=list(state.screenings),
            related_topics=topics,
            next_steps=_clean(next_steps),
            disclaimer=load_response("disclaimer"),
        )
        store.save_summary(summary)
        state.summary_saved = True
        logger.info(
            "Phiên '%s' lưu tổng kết: %d chủ đề, bỏ %d chủ đề không có nguồn.",
            session_id,
            len(topics),
            len(dropped),
        )
        message = "Đã lưu bản tổng kết phiên."
        if dropped:
            message += " Không lưu các chủ đề chưa có nguồn tra cứu: " + "; ".join(dropped) + "."
        return message

    async def get_history() -> str:
        """Lấy kết quả các bảng hỏi người dùng đã làm ở những phiên trước."""
        previous = [r for r in store.history(user_id) if r.session_id != session_id]
        if not previous:
            return "Chưa có kết quả bảng hỏi nào ở các phiên trước."
        lines = []
        for record in previous[-HISTORY_LIMIT:]:
            day = datetime.fromisoformat(record.created_at).astimezone().strftime("%d/%m/%Y")
            res = record.result
            lines.append(
                f"- {day}: {load_instrument(res.instrument).name} {res.total}/{res.max_score} "
                f"(phân loại: {res.band_label})"
            )
        return "Kết quả bảng hỏi ở các phiên trước:\n" + "\n".join(lines)

    return [
        FunctionTool.from_defaults(async_fn=lookup_dsm5),
        FunctionTool.from_defaults(async_fn=start_screening),
        FunctionTool.from_defaults(async_fn=save_session_summary),
        FunctionTool.from_defaults(async_fn=get_history),
    ]
