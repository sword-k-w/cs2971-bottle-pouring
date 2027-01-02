"""Run one bottle-pouring task. The default mode uses simulated devices."""

import argparse
import json
import os
import sys
from math import isfinite
from pathlib import Path
from time import sleep
from typing import get_args

from robot.results import StopResult

from .adapters.mock import build_adaptive_controller
from .adapters.volume import (
    DEFAULT_TIMEOUT_S,
    DEFAULT_URL,
    HttpVolumeReader,
    ManualVolumeReader,
)
from .examples.volume_example import DemoReader
from .interfaces import VolumeReader
from .monitor import monitor_progress
from .records import result_record
from .state_machine import OperatorAction, TaskEvent, TaskLog, TaskResult, TaskState
from .types import Color, PourResult, ReadingStatus, Scenario, Task

_POSITIONS = ("left_near", "left_far", "right_near", "right_far")
_SERIAL_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "live-round-trip"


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


def _serial(parser: argparse.ArgumentParser, args: argparse.Namespace, task: Task) -> int:
    """Hand the terminal and exit status to the same launcher used by the team."""
    from .validation import validate_initial_conditions

    if not args.position:
        parser.error("--mode serial requires --position")
    if (args.config or args.check_config or args.check_bindings or args.gpt or args.readings
            or args.interactive or args.scenario or args.log or args.read_timeout_s is not None
            or args.warn_s is not None or args.check_s is not None):
        parser.error("--mode serial accepts only --color, --target-ml, --position, "
                     "--robot-ip, --volume-url, --manual-volume, --manual-pour, --detect-spill and --execute")
    try:
        validate_initial_conditions(task, 0.0)
    except ValueError as exc:
        parser.error(str(exc))
    if args.robot_ip == "" or args.volume_url == "":
        parser.error("Empty --robot-ip or --volume-url")

    target = str(int(task.target_ml)) if task.target_ml.is_integer() else str(task.target_ml)
    env = dict(os.environ, COLOR=task.color, POSITION=args.position, TARGET_ML=target)
    if args.robot_ip is not None:
        env["ROBOT_IP"] = args.robot_ip
    if args.volume_url is not None:
        env["VOLUME_URL"] = args.volume_url
    command = [str(_SERIAL_SCRIPT)]
    if args.manual_pour:
        command.append("--manual-pour")
    if args.manual_volume:
        command.append("--manual-volume")
    if args.detect_spill:
        command.append("--detect-spill")
    if args.execute:
        command.append("--execute")
    try:
        # No parent X1 lease or Python signal handler while a stage is in control.
        os.execve(_SERIAL_SCRIPT, command, env)
    except OSError as exc:
        print(f"无法启动五步联调脚本，{exc}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=["mock", "live", "serial"], default="mock",
                        help="mock simulation, live shared session, or serial five-step launcher (preview by default)")
    parser.add_argument("--position", choices=_POSITIONS,
                        help="Original tray slot (required for serial, optional for live visual pick)")
    parser.add_argument("--manual-pour", action="store_true",
                        help="Hand the console to the operator after alignment. DONE resumes the return trip.")
    parser.add_argument("--detect-spill", action="store_true",
                        help="Enable phone image comparison and automatic spill correction (default off)")
    serial = parser.add_argument_group("serial mode")
    serial.add_argument("--robot-ip", help="Override the launcher's ROBOT_IP (host without port)")
    parser.add_argument("--resume-drive", type=Path, help="检查共享总控最新持瓶行驶或视觉粗调断点，传入原 JSONL 日志")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="只读核实续跑持瓶姿态、停稳和地图定位")
    action.add_argument("--execute", action="store_true", help="执行串行任务，或确认后续跑共享总控至放瓶结束")
    parser.add_argument("--config", type=Path, help="Local X1 site JSON for --mode live")
    check = parser.add_mutually_exclusive_group()
    check.add_argument("--check-bindings", action="store_true",
                       help="Load trusted local factories without starting the X1 session")
    check.add_argument("--check-config", action="store_true",
                       help="Validate live settings offline without importing the site module")
    parser.add_argument("--gpt", action="store_true",
                        help="Use paid Astra planning for staged mock grasp, transfer and reset")
    parser.add_argument("--round-trip", nargs="?", const="left_near",
                        choices=_POSITIONS,
                        help="Rehearse both trips with volume onset search (default simulated slot: left_near)")
    parser.add_argument("--scenario", choices=get_args(Scenario),
                        help="Live visual pick/place confirmation: experiment uses GPT, test skips checkpoints")
    parser.add_argument("--interactive", action="store_true", help="Prompt for operator decisions")
    parser.add_argument("--warn-s", type=float, help="Idle warning threshold (default: 30)")
    parser.add_argument("--check-s", type=float, help="Idle operator check threshold (default: 60)")
    parser.add_argument("--color", choices=get_args(Color), required=True)
    parser.add_argument("--target-ml", type=float, required=True, help="5 to 50 mL")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--readings", nargs="+", type=_sample, metavar="SAMPLE",
        help="Mock mL values or below_range, above_range, unreadable, disconnected, error",
    )
    source.add_argument("--volume-url", help=f"Use a phone bridge, e.g. {DEFAULT_URL}")
    source.add_argument("--manual-volume", action="store_true",
                        help="Read the current total in mL from the terminal while pouring automatically")
    parser.add_argument("--read-timeout-s", type=float,
                        help=f"HTTP socket timeout in seconds (default: {DEFAULT_TIMEOUT_S:g})")
    parser.add_argument("--log", type=Path, help="JSONL output (logs/controller.jsonl or logs/live.jsonl)")
    args = parser.parse_args(argv)
    if args.detect_spill and (args.mode == "mock" or args.manual_volume or args.manual_pour):
        parser.error("--detect-spill requires live or serial mode with automatic phone readings")
    if args.manual_pour and args.mode == "mock":
        parser.error("--manual-pour requires --mode live or serial")
    if args.manual_volume and (args.mode == "mock" or args.manual_pour or args.read_timeout_s is not None):
        parser.error("--manual-volume requires live or serial mode without --manual-pour or --read-timeout-s")
    if args.round_trip and (args.mode != "mock" or args.gpt):
        parser.error("--round-trip requires mock mode without --gpt")
    if args.resume_drive:
        if (args.mode != "live" or not args.position or args.check_config or args.check_bindings
                or (args.log and args.log.resolve() != args.resume_drive.resolve())):
            parser.error("--resume-drive 需要 --mode live、原 --position 和同一日志，不能混用配置检查")
    elif args.check or (args.execute and args.mode != "serial"):
        parser.error("--check 和共享总控的 --execute 仅适用于 --resume-drive")
    if args.mode != "serial" and args.robot_ip is not None:
        parser.error("--robot-ip requires --mode serial")
    if args.mode == "mock" and args.position:
        parser.error("--position requires --mode live or serial")
    if args.mode == "mock" and args.volume_url is None and args.read_timeout_s is not None:
        parser.error("--read-timeout-s requires --volume-url")
    reader: VolumeReader | None = None
    try:
        task = Task(args.color, args.target_ml)
        if args.mode == "mock" and args.volume_url is not None:
            timeout = DEFAULT_TIMEOUT_S if args.read_timeout_s is None else args.read_timeout_s
            reader = HttpVolumeReader(args.volume_url, timeout_s=timeout)
    except ValueError as exc:
        parser.error(str(exc))

    if args.mode == "serial":
        return _serial(parser, args, task)
    args.scenario = args.scenario or "experiment"
    args.warn_s = 30 if args.warn_s is None else args.warn_s
    args.check_s = 60 if args.check_s is None else args.check_s
    if not 0 < args.warn_s < args.check_s or not isfinite(args.check_s):
        parser.error("Expected finite thresholds with 0 < --warn-s < --check-s")

    if args.mode == "live":
        from .live_runner import LiveConfig, check_bindings, run_live
        from .validation import validate_initial_conditions

        if args.config is None or args.gpt or args.readings is not None:
            parser.error("--mode live requires --config and does not accept --gpt or --readings")
        try:
            validate_initial_conditions(task, 0.0)
            config = LiveConfig.load(args.config)
            capture = None
            if args.manual_volume:
                reader = ManualVolumeReader(task.target_ml)
                if not args.resume_drive:
                    print("自动倾倒，按提示输入量筒当前总量（mL），不连接手机液量服务。")
            elif not args.manual_pour:
                reader = HttpVolumeReader(
                    config.volume_url if args.volume_url is None else args.volume_url,
                    timeout_s=config.read_timeout_s if args.read_timeout_s is None else args.read_timeout_s,
                )
                if args.detect_spill:
                    capture = reader.capture
        except (OSError, TypeError, ValueError, OverflowError) as exc:
            parser.error(str(exc))
        if args.check_config:
            print(f"配置格式有效，未加载现场模块或连接设备。现场模块 {config.site_module or '尚未配置'}")
            return 0
        if not config.site_module:
            parser.error("Missing site_module for FK, IK, grasp, hold and reset")
        if args.check_bindings:
            try:
                check_bindings(config, task, scenario=args.scenario, expected_position=args.position,
                               manual_pour=args.manual_pour, capture=capture)
            except Exception as exc:  # noqa: BLE001 - report local factory failures without starting a session
                parser.error(f"现场装配失败，{type(exc).__name__} {exc}")
            print("现场模块装配通过，未启动机器人会话。")
            return 0
        if args.resume_drive:
            from .drive_resume import read_resume
            try:
                source = "manual" if args.manual_pour else "operator" if args.manual_volume else "http"
                resume = read_resume(args.resume_drive, config, task, position=args.position,
                                     scenario=args.scenario, source=source)
                stage = "视觉粗调 (approach)" if resume.approach else f"{resume.route} 阶段 {resume.checkpoint.stage}"
                print(f"断点 {resume.run_id}  {stage}  "
                      f"{task.color} {args.position}  目标 {task.target_ml:g} mL")
                if resume.reacquire_failed:
                    print("重新接管失败，最终停稳和控制权释放未确认。须重新核实现场停稳、控制权空闲、持瓶和地图位姿。")
                if resume.approach:
                    print("复核 40 cm 倒液准备姿态，跳过抓瓶、去程和摆姿，重新采图粗调、倒液、返程并放瓶。")
                elif resume.arrived:
                    print("终点已验收，复核后跳过本段底盘行驶，" + (
                        "降至 40 cm、准备倒液、粗调、倒液、返程并放瓶。"
                        if resume.route == "to_tray_2" else "降至 40 cm 并原位放瓶，不再倒液。"))
                else:
                    print("跳过抓瓶和移动准备，" + ("完成剩余去程、倒液、返程和放瓶。"
                          if resume.route == "to_tray_2" else "继续回程和原位放瓶，不再倒液。"))
                if not (args.check or args.execute):
                    print("离线检查通过，未连接设备。")
                    return 0
                resume = resume.preview(config, phase="check" if args.check else "before_confirm")
                if args.check:
                    return 0
                pose = "仍在倒液准备位、尚未倒液" if resume.approach else "瓶身直立"
                print(f"请现场核实整机已停稳、故障已排除、未移车、原爪持原瓶、{pose}、原瓶位空闲、"
                      "地图为 tray_map_01、导航关闭、全程净空和急停值守。")
                if not resume.reacquire_failed:
                    print("确认后若连续两轮均未收到有效地图位姿，将临时接管并启动 tray_map_01 定位，"
                          "释放控制权后重新核对断点和持瓶姿态。")
                if resume.route == "to_tray_2":
                    print("本次还将按原目标倒液，请确认量筒仍为空。")
                if input("接管后验证独立停车，随后续跑至放瓶结束。输入 RESUME 确认 > ").strip() != "RESUME":
                    print("已取消续跑，未接管。")
                    return 1
                return run_live(config, task, reader, scenario=args.scenario, expected_position=args.position,
                                capture=capture,
                                manual_pour=args.manual_pour, operator=_prompt if args.interactive else None,
                                path=args.resume_drive, warn_s=args.warn_s, check_s=args.check_s, resume=resume)
            except (Exception, KeyboardInterrupt) as exc:
                print(f"续跑中止，{type(exc).__name__} {exc}", file=sys.stderr)
                return 1
        return run_live(config, task, reader, scenario=args.scenario, expected_position=args.position,
                        capture=capture,
                        manual_pour=args.manual_pour,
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
