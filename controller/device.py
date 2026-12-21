"""Reproducible X1 equipment checks, independent of the site transfer module."""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from math import cos, hypot, isfinite, remainder, sin, tau
from pathlib import Path
from time import monotonic, sleep
from typing import Any, NoReturn, cast

from robot.errors import RobotError
from robot.feedback import RobotFeedback
from robot.interfaces import Robot
from robot.results import ExecutionResult
from robot.supervision import SupervisionPolicy
from robot.trajectory import JointPoint, JointTrajectory
from robot.types import JointPositions
from robot.x1_backend import X1Connection
from robot.x1_offline import X1OfflineAdapter, reference_pinch_pose
from robot.x1_runtime import X1Runtime
from robot.x1_sdk import X1SdkConnection

from .live_runner import LiveConfig
from .live_status import LiveOutput
from .records import stop_record
from .types import Mode

EXAMPLE = Path(__file__).with_name("live.example.json")


def _number(text: str) -> float:
    value = float(text)
    if not isfinite(value):
        raise argparse.ArgumentTypeError("Expected a finite value")
    return value


def _arguments(argv: list[str] | None) -> tuple[argparse.Namespace, LiveConfig]:
    parser = argparse.ArgumentParser(prog="scripts/x1", description=__doc__, allow_abbrev=False)
    parser.add_argument("--live", action="store_true", help="Connect to real hardware using --config")
    parser.add_argument("--config", type=Path, help="X1 site JSON. No site_module required")
    parser.add_argument("--log", type=Path, help="Append JSONL records to this file")
    parser.add_argument("--timeout-s", type=_number, default=15.0, help="Single action deadline")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Offline blue 40 mL task with a simulated reread")
    demo.add_argument("--fast", action="store_true", help="Skip simulated device delays")
    for name, help_text in (("watch", "Read feedback without taking control"),
                            ("lease", "Acquire, observe heartbeats, then release without moving")):
        check = commands.add_parser(name, help=help_text)
        check.add_argument("--seconds", type=_number, default=10.0)
    base = commands.add_parser("base", help="One relative translation or rotation")
    motion = base.add_mutually_exclusive_group(required=True)
    motion.add_argument("--distance-m", type=_number)
    motion.add_argument("--angle-rad", type=_number)
    arm = commands.add_parser("arm", help="Offset one joint from its measured position")
    arm.add_argument("side", choices=["left", "right"])
    arm.add_argument("--joint", type=int, choices=range(1, 7), required=True)
    arm.add_argument("--delta-rad", type=_number, required=True)
    grip = commands.add_parser("gripper", help="Set an absolute opening in the configured SDK units")
    grip.add_argument("side", choices=["left", "right"])
    grip.add_argument("--opening", type=_number, required=True)
    head = commands.add_parser("head", help="Set absolute yaw and pitch")
    head.add_argument("--yaw-rad", type=_number, required=True)
    head.add_argument("--pitch-rad", type=_number, required=True)
    lift = commands.add_parser("lift", help="Set absolute lift height")
    lift.add_argument("--height-m", type=_number, required=True)
    args = parser.parse_args(argv)
    if args.live and (args.config is None or args.command == "demo"):
        parser.error("--live requires --config and cannot be used with demo")
    if args.timeout_s <= 0 or getattr(args, "seconds", 1) <= 0:
        parser.error("Expected positive time limits")
    try:
        config = LiveConfig.load(args.config or EXAMPLE)
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
    if args.live and config.server.split(":")[-2].endswith(".invalid"):
        parser.error("Replace the example server with the site endpoint")
    if args.command == "gripper" and not (
        config.adapter.gripper_min_rad <= args.opening <= config.adapter.gripper_max_rad
    ):
        parser.error("Opening outside configured range")
    return args, config


def _watch(connection: X1Connection, config: LiveConfig, output: LiveOutput, seconds: float) -> None:
    # Avoid the runtime's acquire/stop path entirely. A moving robot can be observed.
    adapter = X1OfflineAdapter(reference_pinch_pose, config.adapter)
    timeout = config.supervision.io_timeout_s
    try:
        connection.connect(timeout)
        until = monotonic() + seconds
        seq = 0
        while True:
            seq += 1
            data = connection.read_state(timeout)
            report = adapter.adapt(data, output.run_id, seq, now_s=monotonic())
            output.snapshot(output.run_id, "WATCH", report)
            remaining = until - monotonic()
            if remaining <= 0:
                break
            sleep(min(config.status_interval_s, remaining))
            if monotonic() >= until:
                break
    finally:
        connection.close(timeout)


def _no_ik(*_: object) -> NoReturn:
    raise RobotError("Joint diagnostics do not implement Cartesian motion")


def _target(args: argparse.Namespace, before: RobotFeedback) -> tuple[float, ...]:
    if args.command == "arm":
        joints = list(before.arms[args.side].positions_rad)
        joints[args.joint - 1] += args.delta_rad
        return tuple(joints)
    if args.command == "head":
        return args.yaw_rad, args.pitch_rad
    if args.command == "lift":
        return (args.height_m,)
    if args.command == "gripper":
        return (args.opening,)
    return args.distance_m or 0.0, args.angle_rad or 0.0


def _measure(args: argparse.Namespace, state: RobotFeedback) -> tuple[float, ...] | None:
    if args.command == "arm":
        return state.arms[args.side].positions_rad
    if args.command == "head":
        return state.head.yaw_rad, state.head.pitch_rad
    if args.command == "lift":
        return (state.lift.height_m,)
    if args.command == "gripper":
        return (state.grippers[args.side].opening_rad,)
    return state.base.odometry


def _errors(command: str, start: tuple[float, ...] | None, target: tuple[float, ...],
            end: tuple[float, ...] | None) -> dict[str, float] | None:
    if start is None or end is None:
        return None
    if command == "base":
        x, y, yaw = start
        distance, angle = target
        return {"position_m": hypot(end[0] - x - distance * cos(yaw), end[1] - y - distance * sin(yaw)),
                "heading_rad": remainder(end[2] - yaw - angle, tau)}
    keys = {"lift": ("height_m",), "head": ("yaw_rad", "pitch_rad"), "gripper": ("opening",),
            "arm": tuple(f"joint_{i}_rad" for i in range(1, 7))}
    return {key: measured - goal for key, measured, goal in zip(keys[command], end, target)}


def _action(robot: Robot, args: argparse.Namespace, config: LiveConfig, output: LiveOutput) -> None:
    obs = robot.get_observation(required=(), timeout_s=config.supervision.io_timeout_s)
    start = _measure(args, obs.state)
    target = _target(args, obs.state)
    ctx = robot.create_action_context(observation_id=obs.observation_id,
                                      capture_seq=obs.capture_seq, timeout_s=args.timeout_s)
    output.emit("command", f"{args.command} 起点={start} 指令={target}",
                request_id=ctx.request_id, before=start, target=target)
    result: ExecutionResult[Any]
    if args.command == "arm":
        joints = obs.state.arms[args.side].positions_rad
        if any(not lo <= q <= hi for q, lo, hi in
               zip(target, config.adapter.joint_lower, config.adapter.joint_upper)):
            raise ValueError("Joint target outside configured range")
        path = JointTrajectory(args.side, (JointPoint(0, joints), JointPoint(1, cast(JointPositions, target))))
        validation = robot.arm.validate_trajectory(path, context=ctx)
        if not validation.valid:
            raise RobotError(str(validation.error))
        result = robot.arm.execute_trajectory(path, context=ctx)
    elif args.command == "head":
        result = robot.head.move_to(yaw_rad=target[0], pitch_rad=target[1], context=ctx)
    elif args.command == "lift":
        result = robot.lift.move_to(target[0], context=ctx)
    elif args.command == "gripper":
        result = robot.gripper.open(args.side, target[0], context=ctx)
    elif args.distance_m is not None:
        result = robot.base.move(target[0], context=ctx)
    else:
        result = robot.base.rotate(target[1], context=ctx)
    if result.status != "SUCCEEDED":
        output.emit("action", str(result.error), **asdict(result))
        raise RobotError(result.error.code if result.error else result.status)
    end = _measure(args, robot.get_state(timeout_s=config.supervision.io_timeout_s))
    errors = _errors(args.command, start, target, end)
    display = "未知" if errors is None else " ".join(f"{k}={v:.5f}" for k, v in errors.items())
    output.emit("action", f"{result.status} 反馈={end} 误差 {display}",
                after=end, errors=errors, **asdict(result))


def _diagnose(connection: X1Connection, args: argparse.Namespace, config: LiveConfig,
              output: LiveOutput) -> None:
    runtime = X1Runtime(connection, pinch_pose=reference_pinch_pose, ik=_no_ik,
                        config=config.runtime, adapter_limits=config.adapter,
                        supervision_limits=config.supervision, diagnostic=True,
                        policy=SupervisionPolicy(measured_only=True))
    label = args.command.upper()
    try:
        with runtime, output.monitor(runtime, label, config.status_interval_s):
            if args.command == "lease":
                stop = runtime.wait_for_stop(args.seconds)
                if stop:
                    raise RobotError(stop.reason)
            else:
                _action(runtime.grasp(), args, config, output)
            runtime.finish_diagnostic()
    finally:
        output.sample(runtime, label)
        if runtime.stop_result:
            output.emit("stop", f"停止原因 {runtime.stop_result.reason}", stop=stop_record(runtime.stop_result))


def main(argv: list[str] | None = None) -> int:
    args, config = _arguments(argv)
    mode: Mode = "live" if args.live else "mock"
    path = args.log or Path(f"logs/x1-{mode}.jsonl")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            output = LiveOutput(stream, mode=mode)
            label = "真机" if args.live else "模拟"
            title = "蓝瓶 40 mL" if args.command == "demo" else args.command
            output.emit("start", f"[{label}] {title}  日志 {path}", command=args.command,
                        argv=sys.argv[1:] if argv is None else argv, calibration_id=config.runtime.calibration_id,
                        adapter=asdict(config.adapter), supervision=asdict(config.supervision),
                        runtime=asdict(config.runtime), status_interval_s=config.status_interval_s)
            if output.write_error:
                return 1
            try:
                connection: X1Connection
                if args.live:
                    connection = X1SdkConnection(config.server, console_port=config.console_port)
                else:
                    from .examples.x1_demo import PreviewX1, preview

                    if args.command == "demo":
                        return preview(config, output, fast=args.fast) or int(output.write_error is not None)
                    connection = PreviewX1()
                if args.command == "watch":
                    _watch(connection, config, output, args.seconds)
                else:
                    _diagnose(connection, args, config, output)
            except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - preserve driver failures in the run log
                error = f"{type(exc).__name__}: {exc}"
                output.emit("result", f"调试中止 {error}", success=False, error=error)
                return 1
            output.emit("result", "调试完成，连接已关闭", success=True)
            return int(output.write_error is not None)
    except OSError as exc:
        print(f"无法写入实验日志 {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
