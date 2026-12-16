"""CLI trò chuyện nhiều lượt với Agent (FunctionAgent + 2 tool + ChatMemoryBuffer)."""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from uuid import uuid4

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.llms import LLM
from llama_index.core.memory import ChatMemoryBuffer

from mindcare.agent import build_agent, get_default_notes_path, make_tools, run_turn
from mindcare.config import Settings, get_settings
from mindcare.exceptions import MindcareError
from mindcare.llm import build_llm
from mindcare.logging_setup import setup_logging
from mindcare.retrieval import DEFAULT_RETRIEVAL_CONFIG, RagEngine, build_engine

DISCLAIMER = (
    "Bản thử nghiệm, chưa có lớp an toàn, chỉ dùng với persona giả lập. "
    "Không thay thế bác sĩ hay chuyên gia tâm lý."
)
DEFAULT_TOKEN_LIMIT = 3000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Trò chuyện nhiều lượt với MindCare Agent.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_RETRIEVAL_CONFIG,
        help=f"File cấu hình retrieval YAML (mặc định: {DEFAULT_RETRIEVAL_CONFIG.as_posix()}).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Tên profile LLM trong configs/llm/ (vd: groq, gemini). Mặc định đọc từ .env.",
    )
    parser.add_argument(
        "--notes-path",
        type=Path,
        default=None,
        help="Đường dẫn file JSONL lưu SessionNote (mặc định: data/sessions/notes.jsonl).",
    )
    return parser.parse_args()


def _format_tool_kwargs(tool_kwargs: object) -> str:
    """Định dạng ngắn gọn tham số tool để in dòng `[tool] ...` trên terminal."""
    if not isinstance(tool_kwargs, dict):
        return str(tool_kwargs)
    parts = [f"{key}={json.dumps(val, ensure_ascii=False)}" for key, val in tool_kwargs.items()]
    return ", ".join(parts)


def _new_session(
    *,
    engine: RagEngine,
    llm: LLM,
    settings: Settings,
    notes_path: Path,
) -> tuple[str, FunctionAgent, ChatMemoryBuffer]:
    """Khởi tạo phiên trò chuyện mới gồm `session_id`, `FunctionAgent` và `ChatMemoryBuffer`."""
    session_id = uuid4().hex
    tools = make_tools(engine=engine, session_id=session_id, notes_path=notes_path)
    agent = build_agent(tools=tools, llm=llm, settings=settings)
    memory = ChatMemoryBuffer.from_defaults(token_limit=DEFAULT_TOKEN_LIMIT)
    return session_id, agent, memory


async def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")

    settings = get_settings()
    setup_logging(settings.log_level)
    args = parse_args()

    notes_path = args.notes_path or get_default_notes_path(settings)

    try:
        llm = build_llm(profile=args.profile, settings=settings)
        engine = build_engine(config_path=args.config, settings=settings, llm=llm)
    except MindcareError as exc:
        print(f"Lỗi khởi tạo: {exc}", file=sys.stderr)
        sys.exit(1)

    session_id, agent, memory = _new_session(
        engine=engine,
        llm=llm,
        settings=settings,
        notes_path=notes_path,
    )

    print("=" * 88)
    print(DISCLAIMER)
    print(f"Phiên: {session_id} | Model: {engine.model_name}")
    print("Lệnh hỗ trợ: /reset (tạo phiên & bộ nhớ mới) | /exit (thoát)")
    print("=" * 88)

    while True:
        try:
            user_msg = (await asyncio.to_thread(input, "\nBạn: ")).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nTạm biệt!")
            break

        if not user_msg:
            continue

        if user_msg.lower() in {"/exit", "/quit"}:
            print("Đã kết thúc phiên trò chuyện.")
            break

        if user_msg.lower() == "/reset":
            session_id, agent, memory = _new_session(
                engine=engine,
                llm=llm,
                settings=settings,
                notes_path=notes_path,
            )
            print(f"[Đã đặt lại bộ nhớ — Phiên mới: {session_id}]")
            continue

        streamed_any = False

        async for event in run_turn(agent=agent, memory=memory, message=user_msg):
            if event.type == "token":
                delta = str(event.data.get("delta", ""))
                if delta:
                    if not streamed_any:
                        print("Trợ lý: ", end="", flush=True)
                    print(delta, end="", flush=True)
                    streamed_any = True
            elif event.type == "tool_call":
                name = event.data.get("tool_name", "")
                formatted = _format_tool_kwargs(event.data.get("tool_kwargs", {}))
                prefix = "\n" if streamed_any else ""
                print(f"{prefix}[tool] {name}({formatted})", flush=True)
                streamed_any = False
            elif event.type == "tool_result":
                name = event.data.get("tool_name", "")
                status = "LỖI" if event.data.get("is_error") else "OK"
                print(f"[tool_result] {name} -> {status}", flush=True)
            elif event.type == "done":
                content = str(event.data.get("content", "")).strip()
                if not streamed_any and content:
                    print(f"Trợ lý: {content}", end="", flush=True)
                print()
            elif event.type == "error":
                print(f"\n[LỖI] {event.data.get('message', '')}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
