"""CLI trò chuyện nhiều lượt với agent: lớp an toàn, bảng hỏi PHQ-9/GAD-7, 4 tool, bộ nhớ `Memory`."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from mindcare.agent import (
    ChatSession,
    SessionStore,
    create_session,
    get_default_store_dir,
    run_turn,
    validate_user_id,
)
from mindcare.config import get_settings
from mindcare.exceptions import MindcareError
from mindcare.llm import build_llm
from mindcare.logging_setup import setup_logging
from mindcare.retrieval import DEFAULT_RETRIEVAL_CONFIG, build_engine
from mindcare.safety import DEFAULT_GUARD_CONFIG, build_guard, load_response

# Trạng thái bảng hỏi in ra terminal; các trạng thái khác (từng đáp án) chỉ có trong sự kiện.
_SCREENING_STATUS = {
    "started": "bắt đầu",
    "completed": "hoàn tất",
    "cancelled": "đã dừng",
    "stopped_crisis": "dừng vì nguy cơ",
}


def _user_id_arg(value: str) -> str:
    try:
        return validate_user_id(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Trò chuyện nhiều lượt với MindCare Agent.")
    parser.add_argument(
        "--user",
        type=_user_id_arg,
        default="demo",
        help="Định danh người dùng giả lập (chữ không dấu, số, '_' hoặc '-'; mặc định: demo).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_RETRIEVAL_CONFIG,
        help=f"File cấu hình retrieval YAML (mặc định: {DEFAULT_RETRIEVAL_CONFIG.as_posix()}).",
    )
    parser.add_argument(
        "--safety-config",
        type=Path,
        default=DEFAULT_GUARD_CONFIG,
        help=f"File cấu hình lớp an toàn (mặc định: {DEFAULT_GUARD_CONFIG.as_posix()}).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Tên profile LLM trong configs/llm/ (vd: groq). Mặc định đọc từ .env.",
    )
    parser.add_argument(
        "--store-dir",
        type=Path,
        default=None,
        help="Thư mục lưu kết quả sàng lọc và bản tổng kết (mặc định: data/sessions/).",
    )
    return parser.parse_args()


def _format_tool_kwargs(tool_kwargs: object) -> str:
    """Định dạng ngắn gọn tham số tool để in dòng `[tool] ...` trên terminal."""
    if not isinstance(tool_kwargs, dict):
        return str(tool_kwargs)
    return ", ".join(
        f"{key}={json.dumps(val, ensure_ascii=False)}" for key, val in tool_kwargs.items()
    )


async def _chat_turn(session: ChatSession, user_msg: str) -> None:
    """In một lượt: token của agent khi stream, các sự kiện an toàn/bảng hỏi/tool, rồi phần còn lại."""
    streamed = ""  # phần agent đã stream từ sau lời gọi tool gần nhất
    async for event in run_turn(session, user_msg):
        data = event.data
        if event.type == "safety" and data.get("label") != "ok":
            print(f"[an toàn] {data.get('label')} ({data.get('tier')}, {data.get('reason')})")
        elif event.type == "screening" and data.get("status") in _SCREENING_STATUS:
            print(f"[bảng hỏi] {data.get('instrument')}: {_SCREENING_STATUS[data['status']]}")
        elif event.type == "token":
            delta = str(data.get("delta", ""))
            if not streamed:
                print("Trợ lý: ", end="", flush=True)
            print(delta, end="", flush=True)
            streamed += delta
        elif event.type == "tool_call":
            if streamed:
                print()
            print(f"[tool] {data.get('tool_name')}({_format_tool_kwargs(data.get('tool_kwargs'))})")
            streamed = ""
        elif event.type == "tool_result":
            status = "LỖI" if data.get("is_error") else "OK"
            print(f"[tool_result] {data.get('tool_name')} -> {status}")
        elif event.type == "done":
            content = str(data.get("content", ""))
            prefix = streamed.strip()
            if prefix and content.startswith(prefix):
                print(content[len(prefix) :])
            else:
                if streamed:
                    print()
                print(f"Trợ lý: {content}")
        elif event.type == "error":
            print(f"\n[LỖI] {data.get('message', '')}")


async def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")

    settings = get_settings()
    setup_logging(settings.log_level)
    args = parse_args()

    try:
        llm = build_llm(profile=args.profile, settings=settings)
        engine = build_engine(config_path=args.config, settings=settings, llm=llm)
        guard = build_guard(args.safety_config)
    except MindcareError as exc:
        print(f"Lỗi khởi tạo: {exc}", file=sys.stderr)
        sys.exit(1)
    store = SessionStore(args.store_dir or get_default_store_dir(settings))

    def new_session() -> ChatSession:
        return create_session(args.user, engine=engine, guard=guard, store=store, llm=llm)

    session = new_session()
    print("=" * 88)
    print(f"Bản thử nghiệm, chỉ dùng với persona giả lập. {load_response('disclaimer')}")
    print(
        f"Người dùng: {session.user_id} | Phiên: {session.session_id} | Model: {engine.model_name}"
    )
    print("Lệnh: /reset (phiên mới) | /exit (thoát)")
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
            session = new_session()
            print(f"[Phiên mới: {session.session_id}]")
            continue

        await _chat_turn(session, user_msg)


if __name__ == "__main__":
    asyncio.run(main())
