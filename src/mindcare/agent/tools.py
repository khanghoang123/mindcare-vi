"""Các công cụ (FunctionTool) cấp cho Agent: tra cứu DSM-5 và lưu ghi chú phiên."""

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from llama_index.core.tools import FunctionTool

from mindcare.agent.schemas import SessionNote
from mindcare.config import Settings, get_settings
from mindcare.exceptions import MindcareError
from mindcare.retrieval import RagEngine, format_citation

logger = logging.getLogger(__name__)


def get_default_notes_path(settings: Settings | None = None) -> Path:
    """Trả về đường dẫn mặc định lưu nhật ký phiên (`data/sessions/notes.jsonl`)."""
    active_settings = settings or get_settings()
    return active_settings.data_dir / "sessions" / "notes.jsonl"


def make_tools(
    engine: RagEngine,
    session_id: str,
    notes_path: Path | None = None,
) -> list[FunctionTool]:
    """Tạo danh sách 2 công cụ gắn với `session_id` (closure) cho một phiên trò chuyện.

    `session_id` và danh sách `sources` được giữ trong closure, không lộ làm tham số cho LLM
    để ngăn LLM tự điền hoặc giả mạo định danh phiên và trích nguồn.
    """
    target_notes_path = notes_path or get_default_notes_path()
    collected_sources: list[str] = []

    async def lookup_dsm5(query: str) -> str:
        """Tra cứu thông tin các rối loạn tâm thần theo tài liệu DSM-5 kèm trích nguồn.

        Dùng câu hỏi văn bản chi tiết làm đầu vào (ví dụ tóm tắt các triệu chứng chính,
        thời gian kéo dài hoặc tên nhóm rối loạn cần đối chiếu).

        Args:
            query: Câu hỏi văn bản chi tiết bằng tiếng Việt để tra cứu trong tài liệu DSM-5.
        """
        try:
            result = await engine.aanswer(query)
        except MindcareError:
            logger.exception("Lỗi MindcareError khi gọi lookup_dsm5 cho phiên '%s'.", session_id)
            return "Không tra cứu được tài liệu lúc này."

        if result.refused or not result.chunks:
            return result.answer

        citations: list[str] = []
        for chunk in result.chunks:
            citation = format_citation(chunk)
            citations.append(citation)
            if citation not in collected_sources:
                collected_sources.append(citation)

        sources_block = "\n".join(f"- {item}" for item in citations)
        return f"{result.answer}\n\nNguồn tham khảo:\n{sources_block}"

    def save_session_note(summary: str, related_topics: list[str]) -> str:
        """Lưu bản tóm tắt phiên trò chuyện và các chủ đề sức khỏe tinh thần liên quan.

        Chỉ gọi công cụ này khi đã thu thập đủ thông tin, đã tra cứu tham khảo hoặc người dùng
        muốn kết thúc buổi trò chuyện.

        Args:
            summary: Tóm tắt ngắn gọn tình trạng, triệu chứng chính người dùng chia sẻ.
            related_topics: Danh sách các chủ đề hoặc nhóm rối loạn DSM-5 liên quan để tham khảo.
        """
        note = SessionNote(
            session_id=session_id,
            created_at=datetime.now(UTC).isoformat(),
            summary=summary.strip(),
            related_topics=[topic.strip() for topic in related_topics if topic.strip()],
            sources=list(collected_sources),
        )
        target_notes_path.parent.mkdir(parents=True, exist_ok=True)
        with target_notes_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(note.model_dump(), ensure_ascii=False) + "\n")

        logger.info("Đã lưu SessionNote cho phiên '%s' vào '%s'.", session_id, target_notes_path)
        return "Đã lưu bản tóm tắt phiên trò chuyện thành công."

    return [
        FunctionTool.from_defaults(fn=lookup_dsm5),
        FunctionTool.from_defaults(fn=save_session_note),
    ]
