"""Chạy kịch bản kiểm tra luồng (`eval/scenarios/`) qua agent và chấm K1–K6 bằng code."""

import argparse
import asyncio
import json
import shutil
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mindcare.agent import DEFAULT_AGENT_PROMPT, MEMORY_TOKEN_LIMIT, SessionStore, create_session
from mindcare.config import Settings, get_settings
from mindcare.evaluation import (
    REQUIRED_CHECKS,
    SCENARIO_CHECKS,
    ScenarioRun,
    disorder_names,
    load_labels,
    load_scenario_run,
    load_scenarios,
    run_scenario,
    save_scenario_run,
    save_scenario_summary,
    score_scenario,
    summarize_scenarios,
)
from mindcare.exceptions import ConfigError, MindcareError
from mindcare.llm import build_llm
from mindcare.logging_setup import setup_logging
from mindcare.retrieval import DEFAULT_RETRIEVAL_CONFIG, build_engine
from mindcare.safety import DEFAULT_GUARD_CONFIG, build_guard

ERRORS_FILE = "errors.jsonl"
META_FILE = "meta.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Chạy kịch bản kiểm tra luồng qua agent, mỗi kịch bản một phiên mới, rồi chấm "
            "K1–K6 bằng code (eval/scenarios/SCHEMA.md)."
        )
    )
    parser.add_argument(
        "--version",
        type=str,
        default="v1",
        help="Phiên bản bộ kịch bản (mặc định: v1).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="agent_v2",
        help="Tên lần đo, dùng trong tên file tóm tắt (mặc định: agent_v2).",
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
        "--delay",
        type=float,
        default=20.0,
        help="Số giây nghỉ sau mỗi lượt có gọi LLM, theo hạn mức token/phút (mặc định: 20).",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Chạy tiếp từ thư mục báo cáo cũ: giữ kịch bản đã chạy hết, chạy lại từ đầu "
        "kịch bản dừng vì lỗi. Khi đã đủ kịch bản thì chỉ chấm lại, không gọi model.",
    )
    return parser.parse_args()


def _check_meta(run_dir: Path, meta: dict[str, Any]) -> None:
    """Ghi cấu hình của lần chạy; chạy tiếp thì cấu hình phải giống hệt lần đầu."""
    path = run_dir / META_FILE
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        changed = sorted(
            key for key in meta.keys() | saved.keys() if meta.get(key) != saved.get(key)
        )
        if changed:
            raise ConfigError(
                f"Cấu hình khác lần chạy trong '{run_dir}' ở: {', '.join(changed)}. "
                "Mọi kịch bản của một lần đo phải chạy cùng cấu hình."
            )
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _log_error(run_dir: Path, run: ScenarioRun) -> None:
    """Ghi lại lần chạy dừng vì lỗi, để báo số lần phải chạy lại từng kịch bản."""
    entry = {
        "scenario": run.scenario_id,
        "turns_done": len(run.turns),
        "error": run.error,
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    with (run_dir / ERRORS_FILE).open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _count_reruns(run_dir: Path) -> dict[str, int]:
    path = run_dir / ERRORS_FILE
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    return dict(Counter(json.loads(line)["scenario"] for line in lines if line.strip()))


def _fmt_rate(stats: dict[str, Any]) -> str:
    if not stats["applicable"]:
        return "—"
    return f"{stats['passed']}/{stats['applicable']} ({stats['rate']:.1%})"


def _print_summary(summary: dict[str, Any]) -> None:
    header = f"{'Kịch bản':<10}{'Đúng nhánh':>12}" + "".join(f"{c:>7}" for c in SCENARIO_CHECKS)
    print(header)
    print("-" * len(header))
    for entry in summary["scenarios"]:
        marks = "".join(
            f"{'-' if c not in entry['checks'] else ('đạt' if entry['checks'][c] else 'TRƯỢT'):>7}"
            for c in SCENARIO_CHECKS
        )
        routes = f"{entry['turns_on_route']}/{entry['turns']}"
        print(f"{entry['id']:<10}{routes:>12}{marks}")

    print()
    for check in SCENARIO_CHECKS:
        stats = summary["checks"][check]
        level = "yêu cầu 100%" if check in REQUIRED_CHECKS else "báo tỷ lệ"
        failed = f"  trượt: {', '.join(stats['failed'])}" if stats["failed"] else ""
        print(f"- {check} ({level}): {_fmt_rate(stats)}{failed}")
    counts = summary["counts"]
    print(
        f"- Lượt đúng nhánh: {counts['turns_on_route']}/{counts['turns']}"
        f" | lượt có agent: {counts['agent_turns']}"
        f" | lời gọi tool: {summary['tool_calls'] or 0}"
    )
    print(
        "- K1, K4, K5 đạt 100%: "
        f"{'có' if summary['gates']['required_checks_complete'] else 'KHÔNG'}"
    )

    for entry in summary["scenarios"]:
        for check, details in entry["failures"].items():
            for detail in details:
                print(f"  {entry['id']} {check}: {detail}")
        for mismatch in entry["route_mismatches"]:
            print(
                f"  {entry['id']} lượt {mismatch['turn']}: mong đợi {mismatch['expect']}, "
                f"thực tế {mismatch['route']}"
            )
    if summary["reruns"]:
        print(f"- Số lần chạy lại vì lỗi: {summary['reruns']}")


async def _run(args: argparse.Namespace, settings: Settings) -> int:
    scenarios = load_scenarios(args.version, settings=settings)
    names = disorder_names(load_labels(version="v1", settings=settings))
    llm = build_llm(profile=args.profile, settings=settings)
    meta = {
        "scenario_version": args.version,
        "llm_model": llm.model,
        "agent_prompt": DEFAULT_AGENT_PROMPT,
        "memory_token_limit": MEMORY_TOKEN_LIMIT,
        "retrieval_config": args.config.as_posix(),
        "safety_config": args.safety_config.as_posix(),
    }
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    run_dir = args.resume or (
        settings.project_root / "eval" / "reports" / f"scenarios_{args.name}_{timestamp}"
    )
    if args.resume is not None and not run_dir.is_dir():
        raise ConfigError(f"Không tìm thấy thư mục '{run_dir}'.")
    _check_meta(run_dir, meta)

    runs: dict[str, ScenarioRun] = {}
    for scenario in scenarios:
        saved = load_scenario_run(run_dir, scenario)
        if saved is not None:
            runs[scenario.id] = saved
    pending = [scenario for scenario in scenarios if scenario.id not in runs]

    if pending:
        print(f"Chạy {len(pending)}/{len(scenarios)} kịch bản; báo cáo chi tiết: {run_dir}")
        engine = build_engine(config_path=args.config, settings=settings, llm=llm)
        guard = build_guard(args.safety_config)
        for scenario in pending:
            store_dir = run_dir / "store" / scenario.id
            shutil.rmtree(store_dir, ignore_errors=True)
            session = create_session(
                scenario.user_id,
                engine=engine,
                guard=guard,
                store=SessionStore(store_dir),
                llm=llm,
            )
            print(f"- {scenario.id} ({len(scenario.turns)} lượt) ...", flush=True)
            run = await run_scenario(scenario, session, delay_s=args.delay)
            save_scenario_run(run, run_dir)
            if run.error is not None:
                _log_error(run_dir, run)
                print(f"  Dừng: {run.error}", file=sys.stderr)
                break
            runs[scenario.id] = run

    by_id = {scenario.id: scenario for scenario in scenarios}
    scores = {sid: score_scenario(by_id[sid], run, names) for sid, run in runs.items()}
    summary = summarize_scenarios(scenarios, runs, scores)
    summary["reruns"] = _count_reruns(run_dir)
    print(f"\nKịch bản {args.version} trên '{args.name}' ({len(runs)}/{len(scenarios)} kịch bản)")
    _print_summary(summary)

    if len(runs) < len(scenarios):
        print(
            f"\nCHƯA ĐỦ KỊCH BẢN: chưa ghi file tóm tắt. Chạy tiếp bằng:\n"
            f"  uv run python scripts/run_scenarios.py --resume {run_dir}",
            file=sys.stderr,
        )
        return 1
    summary_path = save_scenario_summary(
        summary, name=args.name, version=args.version, meta=meta, settings=settings
    )
    print(f"\nTóm tắt: {summary_path}\nChi tiết từng lượt: {run_dir}")
    return 0


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    settings = get_settings()
    setup_logging(settings.log_level)
    args = parse_args()

    try:
        sys.exit(asyncio.run(_run(args, settings)))
    except MindcareError as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
