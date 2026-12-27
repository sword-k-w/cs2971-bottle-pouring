"""Run one bottle-pouring task. The default mode uses simulated devices."""

import argparse
import json
import sys
from math import isfinite
from pathlib import Path
from time import sleep
from typing import get_args

from robot.results import StopResult

from .adapters.mock import build_adaptive_controller
from .adapters.volume import DEFAULT_TIMEOUT_S, DEFAULT_URL, HttpVolumeReader
from .examples.volume_example import DemoReader
from .monitor import monitor_progress
from .records import result_record
from .state_machine import OperatorAction, TaskEvent, TaskLog, TaskResult, TaskState
from .types import Color, PourResult, ReadingStatus, Scenario, Task


def _sample(text: str) -> dict[str, object]:
    if text == "disconnected":
        return {"status": "error", "reason": "camera_disconnected"}
    if text in get_args(ReadingStatus) and text != "ok":
        return {"status": text}
    try:
        volume = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Unknown reading: {text}") from None
    if not 4 <= volume <= 51:
        raise argparse.ArgumentTypeError("Reading must be between 4 and 51 mL")
    return {"status": "ok", "volume_ml": volume}


def _default_records(task: Task) -> list[dict[str, object]]:
    records: list[dict[str, object]] = [{"status": "ok", "volume_ml": task.target_ml}]
    if task.target_ml > 28.5:
        return [_sample("28.5"), _sample("unreadable"), *records]
    return records


def _show(event: TaskEvent) -> None:
    print(f"  {event.progress}" if event.progress else event.state.value, flush=True)


def _prompt(pour: PourResult) -> OperatorAction:
    choices: dict[str, OperatorAction] = {
        "1": "check", "2": "resume", "3": "finish", "4": "abort",
    }
    last = "未知" if pour.last_known_ml is None else f"{pour.last_known_ml:g} mL"
    print(f"实验暂停，原因 {pour.error}，目标 {pour.target_ml:g} mL，"
          f"已倾倒 {pour.attempts} 次，上次有效读数 {last}")
    print("[1] 检查会话与持瓶状态  [2] 确认现场后补读并继续  [3] 检查后收尾  [4] 终止任务")
    while True:
        try:
            choice = input("请选择 1–4 > ").strip()
        except EOFError:
            return "abort"
        if choice in choices:
            return choices[choice]


def _save(result: TaskResult, path: Path, volume_source: str, stop: StopResult | None) -> None:
    record = result_record(result, volume_source, stop, mode="mock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["mock", "live"], default="mock")
    parser.add_argument("--config", type=Path, help="Local X1 site JSON for --mode live")
    check = parser.add_mutually_exclusive_group()
    check.add_argument("--check-bindings", action="store_true",
                       help="Load trusted local factories without starting the X1 session")
    check.add_argument("--check-config", action="store_true",
                       help="Validate live settings offline without importing the site module")
    parser.add_argument("--gpt", action="store_true",
                        help="Use paid Astra planning for staged mock grasp, transfer and reset")
    parser.add_argument("--round-trip", nargs="?", const="left_near",
                        choices=("left_near", "left_far", "right_near", "right_far"),
                        help="Rehearse both trips with volume onset search (default simulated slot: left_near)")
    parser.add_argument("--scenario", choices=get_args(Scenario), default="experiment",
                        help="Live visual pick/place confirmation: experiment uses GPT, test skips checkpoints")
    parser.add_argument("--interactive", action="store_true", help="Prompt for operator decisions")
    parser.add_argument("--warn-s", type=float, default=30, help="Idle warning threshold")
    parser.add_argument("--check-s", type=float, default=60, help="Idle operator check threshold")
    parser.add_argument("--color", choices=get_args(Color), required=True)
    parser.add_argument("--target-ml", type=float, required=True, help="5 to 50 mL")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--readings", nargs="+", type=_sample, metavar="SAMPLE",
        help="Mock mL values or below_range, above_range, unreadable, disconnected, error",
    )
    source.add_argument("--volume-url", help=f"Use a phone bridge, e.g. {DEFAULT_URL}")
    parser.add_argument("--read-timeout-s", type=float,
                        help=f"HTTP socket timeout in seconds (default: {DEFAULT_TIMEOUT_S:g})")
    parser.add_argument("--log", type=Path, help="JSONL output (logs/controller.jsonl or logs/live.jsonl)")
    args = parser.parse_args(argv)
    if args.round_trip and (args.mode != "mock" or args.gpt):
        parser.error("--round-trip requires mock mode without --gpt")
    if not 0 < args.warn_s < args.check_s or not isfinite(args.check_s):
        parser.error("Expected finite thresholds with 0 < --warn-s < --check-s")
    if args.mode == "mock" and args.volume_url is None and args.read_timeout_s is not None:
        parser.error("--read-timeout-s requires --volume-url")
    reader = None
    try:
        task = Task(args.color, args.target_ml)
        if args.mode == "mock" and args.volume_url is not None:
            timeout = DEFAULT_TIMEOUT_S if args.read_timeout_s is None else args.read_timeout_s
            reader = HttpVolumeReader(args.volume_url, timeout_s=timeout)
    except ValueError as exc:
        parser.error(str(exc))

    if args.mode == "live":
        from .live_runner import LiveConfig, check_bindings, run_live
        from .validation import validate_initial_conditions

        if args.config is None or args.gpt or args.readings is not None:
            parser.error("--mode live requires --config and does not accept --gpt or --readings")
        try:
            validate_initial_conditions(task, 0.0)
            config = LiveConfig.load(args.config)
            reader = HttpVolumeReader(
                config.volume_url if args.volume_url is None else args.volume_url,
                timeout_s=config.read_timeout_s if args.read_timeout_s is None else args.read_timeout_s,
            )
        except (OSError, TypeError, ValueError, OverflowError) as exc:
            parser.error(str(exc))
        if args.check_config:
            print(f"配置格式有效，未加载现场模块或连接设备。现场模块 {config.site_module or '尚未配置'}")
            return 0
        if not config.site_module:
            parser.error("Missing site_module for FK, IK, grasp, hold and reset")
        if args.check_bindings:
            try:
                check_bindings(config, task, scenario=args.scenario)
            except Exception as exc:  # noqa: BLE001 - report local factory failures without starting a session
                parser.error(f"现场装配失败，{type(exc).__name__} {exc}")
            print("现场模块装配通过，未启动机器人会话。")
            return 0
        return run_live(config, task, reader, scenario=args.scenario,
                        operator=_prompt if args.interactive else None,
                        path=args.log or Path("logs/live.jsonl"),
                        warn_s=args.warn_s, check_s=args.check_s)

    if args.config is not None or args.check_config or args.check_bindings:
        parser.error("--config, --check-config and --check-bindings require --mode live")
    args.log = args.log or Path("logs/controller.jsonl")
    planner = None
    if args.round_trip:
        from .examples.round_trip import build_round_trip, samples
        print("往返联调，抓放、移动、粗调和倾倒动作均为模拟。")
    if args.gpt:
        from exp.staged.demo import mock_transfer
        from exp.staged.integration import build_controller
        from exp.staged.planning import AstraProvider
        from robot.mock import MockRobot

        try:
            planner = AstraProvider()
        except ValueError as exc:
            parser.error(str(exc))
        print("将通过 OpenAI API 逐轮调用 GPT-6.3 Astra，按用量计费。机器人和头腕图像均为模拟数据。")
    records = args.readings
    volume_source = "http" if reader is not None else "mock"
    while True:
        if reader is not None:
            print("正在使用手机相机桥读数，抓取、倾倒和归位均为模拟动作。")
        elif records is None:
            records = samples(task) if args.round_trip else _default_records(task)
        log = TaskLog(on_event=_show)
        if args.round_trip:
            controller = build_round_trip(
                args.round_trip, reader if reader is not None else DemoReader(records),
                log=log, scenario=args.scenario, operator=_prompt if args.interactive else None,
                sleep_fn=sleep if reader is not None else lambda _: None,
            )
        elif planner is not None:
            transfer = mock_transfer(model=planner, color=task.color)
            transfer.progress = log.progress
            controller = build_controller(
                MockRobot(), transfer,
                reader=reader if reader is not None else DemoReader(records),
                settle_s=2.0 if reader is not None else 0.0,
                scenario=args.scenario, operator=_prompt if args.interactive else None, log=log,
            )
        else:
            controller = build_adaptive_controller(
                records, reader=reader, settle_s=2.0 if reader is not None else 0.0,
                sleep_fn=sleep if reader is not None else lambda _: None,
                scenario=args.scenario, operator=_prompt if args.interactive else None, log=log,
            )
        with monitor_progress(log, lambda msg: print(msg, file=sys.stderr, flush=True),
                              warn_s=args.warn_s, check_s=args.check_s):
            result = controller.run(task, initial_volume_ml=0.0)
        if result.pour is not None:
            print(f"attempts={result.pour.attempts} measured_ml={result.pour.measured_ml}")
            if result.completed and not result.goal_reached:
                print(f"已完成归位，目标未达成或无法确认，原因 {result.pour.error}")
        print(f"completed={result.completed} goal_reached={result.goal_reached}")
        if result.failed_at is not None:
            print(f"Failed at {result.failed_at.value}: {result.error}", file=sys.stderr)
        if result.stop_error:
            print(f"Stop request failed: {result.stop_error}", file=sys.stderr)
        try:
            _save(result, args.log, volume_source, controller.robot.stop_result)
        except OSError as exc:
            print(f"Could not save task log: {exc}", file=sys.stderr)
            return 1
        print(f"log={args.log}")
        if controller.state != TaskState.ABORTED or result.stop_error:
            return 0 if result.success else 1

        print("本次任务已终止。请人工恢复机器人、场地和设备，确认量筒已清空。")
        if not args.interactive:
            return 1
        try:
            label = "手机相机桥读数" if reader is not None else "默认模拟读数"
            answer = input(f"确认已人工复位后输入 RESTART，以{label}新建同一任务，其余输入退出 > ")
        except (EOFError, KeyboardInterrupt):
            return 1
        if answer.strip() != "RESTART":
            return 1
        records = None


if __name__ == "__main__":
    raise SystemExit(main())
