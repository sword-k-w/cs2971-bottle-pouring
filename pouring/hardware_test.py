"""Staged real-robot tests for the first pouring prototype.

Run ``python -m pouring.hardware_test --help`` before using this module.
Motion commands require ``--execute`` and an interactive confirmation.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .controller import DEFAULT_PROFILES, PourLevel, PourProfile
from .robot import (
    DEFAULT_X2ROBOT_SERVER,
    X2JointConfig,
    X2JointPourer,
    connect_x2robot,
    describe_x2robot,
)
from .standalone_motion import guard_motion
from .volume_client import VolumeHttpClient, VolumeReading


def _add_robot_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--server", default=DEFAULT_X2ROBOT_SERVER)
    parser.add_argument("--arm", choices=("left", "right", "both"), default="left")
    parser.add_argument("--joint-index", type=int, default=5)
    parser.add_argument("--direction", type=int, choices=(-1, 1), default=1)


def _add_motion_confirmation(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--execute",
        action="store_true",
        help="allow real robot motion; otherwise the command exits before moving",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    status = subparsers.add_parser("status", help="connect and print arm joint states")
    _add_robot_arguments(status)

    joint = subparsers.add_parser(
        "joint", help="test a small candidate pouring-joint offset and return"
    )
    _add_robot_arguments(joint)
    _add_motion_confirmation(joint)
    joint.add_argument("--delta-deg", type=float, default=2.0)
    joint.add_argument("--hold", type=float, default=0.5)
    joint.add_argument("--motion", type=float, default=1.0)

    empty = subparsers.add_parser(
        "empty", help="execute one configured pulse with an empty bottle"
    )
    _add_robot_arguments(empty)
    _add_motion_confirmation(empty)
    empty.add_argument("--level", choices=[x.value for x in PourLevel], default="fine")

    pulse = subparsers.add_parser(
        "pulse", help="measure, execute one water pulse, settle, and measure again"
    )
    _add_robot_arguments(pulse)
    _add_motion_confirmation(pulse)
    pulse.add_argument("--level", choices=[x.value for x in PourLevel], default="fine")
    pulse.add_argument("--volume-url", default="http://127.0.0.1:8444/read")
    pulse.add_argument("--settle", type=float, default=2.0)
    pulse.add_argument("--log", type=Path, default=Path("pouring/data/pulse_tests.jsonl"))

    calibrate = subparsers.add_parser(
        "calibrate", help="repeat selected pulse levels and record measured increments"
    )
    _add_robot_arguments(calibrate)
    _add_motion_confirmation(calibrate)
    calibrate.add_argument(
        "--levels",
        default="fine,medium,coarse",
        help="comma-separated levels from fine,medium,coarse",
    )
    calibrate.add_argument("--repeats", type=int, default=3)
    calibrate.add_argument("--volume-url", default="http://127.0.0.1:8444/read")
    calibrate.add_argument("--settle", type=float, default=2.0)
    calibrate.add_argument(
        "--log", type=Path, default=Path("pouring/data/profile_calibration.jsonl")
    )
    return parser


def _connect_pourer(args):
    if args.arm == "both":
        raise ValueError("motion commands require --arm left or --arm right")
    robot = connect_x2robot(args.server, enable_control=True)
    pourer = X2JointPourer(
        robot,
        X2JointConfig(
            arm=args.arm,
            joint_index=args.joint_index,
            direction=args.direction,
        ),
    )
    return robot, pourer


def _require_motion_confirmation(args, description: str) -> None:
    if not args.execute:
        raise RuntimeError(
            f"{description} requires --execute; no motion command was sent"
        )
    print("\nREAL ROBOT MOTION TEST")
    print(f"Test: {description}")
    print(f"Arm: {args.arm}; joint index: {args.joint_index}; direction: {args.direction}")
    print("Requirements: clear workspace, empty-bottle validation when applicable, and an emergency-stop operator.")
    answer = input("Type MOVE to continue: ").strip()
    if answer != "MOVE":
        raise RuntimeError("operator aborted the motion test")


def _read_required(client: VolumeHttpClient, *, attempts: int = 3) -> VolumeReading:
    last = None
    for attempt in range(1, attempts + 1):
        reading = client.read()
        last = reading
        print(f"volume attempt {attempt}: {reading}")
        if reading.status == "ok":
            return reading
        if reading.status == "above_range":
            raise RuntimeError("cylinder is above the supported range")
        time.sleep(2.0)
    raise RuntimeError(f"no valid volume reading after {attempts} attempts: {last}")


def _append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=True, sort_keys=True)
        stream.write("\n")


def _profile_record(level: PourLevel, profile: PourProfile) -> dict:
    return {"level": level.value, **asdict(profile)}


def _run_status(args) -> int:
    robot = connect_x2robot(args.server, enable_control=False)
    info = describe_x2robot(robot)
    print(f"connected to {args.server}")
    print(f"model: {info.get('model')}")
    if info.get("battery_percent") is not None:
        print(f"battery: {info['battery_percent']}%; charging: {info.get('charging')}")
    if info.get("static_info") is not None:
        print(f"static info: {info['static_info']}")
    arm_names = ("left", "right") if args.arm == "both" else (args.arm,)
    for arm_name in arm_names:
        arm = robot.left_arm if arm_name == "left" else robot.right_arm
        state = arm.get_joint_states()
        print(f"{arm_name} arm joints (SDK position; rad and deg):")
        for index, value in enumerate(state.position):
            joint_name = state.name[index] if index < len(state.name) else f"J{index + 1}"
            print(
                f"  {joint_name}: {float(value): .6f} rad"
                f" = {math.degrees(float(value)): .3f} deg"
            )
    print("No arm motion command was sent.")
    return 0


def _run_joint(args) -> int:
    _require_motion_confirmation(args, "small joint-direction test")
    _, pourer = _connect_pourer(args)
    profile = PourProfile(
        angle_deg=abs(args.delta_deg),
        hold_s=args.hold,
        motion_s=args.motion,
    )
    print(f"Executing {args.direction * abs(args.delta_deg):.2f} degree offset")
    with guard_motion(pourer):
        pourer.pour_pulse(profile)
        pourer.return_upright()
    print("Joint-direction test complete; verify observed direction before proceeding.")
    return 0


def _run_empty(args) -> int:
    level = PourLevel(args.level)
    _require_motion_confirmation(args, f"empty-bottle {level.value} pulse")
    _, pourer = _connect_pourer(args)
    profile = DEFAULT_PROFILES[level]
    with guard_motion(pourer):
        pourer.pour_pulse(profile)
        pourer.return_upright()
    print(f"Empty-bottle {level.value} pulse complete.")
    return 0


def _run_one_water_pulse(
    *,
    pourer: X2JointPourer,
    volume: VolumeHttpClient,
    level: PourLevel,
    settle_s: float,
    log_path: Path,
    metadata: dict,
) -> dict:
    before = _read_required(volume)
    profile = DEFAULT_PROFILES[level]
    with guard_motion(pourer):
        pourer.pour_pulse(profile)
        pourer.return_upright()
    time.sleep(settle_s)
    after = _read_required(volume)
    delta = after.volume_ml - before.volume_ml
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **metadata,
        "profile": _profile_record(level, profile),
        "before_ml": before.volume_ml,
        "after_ml": after.volume_ml,
        "delta_ml": delta,
    }
    _append_jsonl(log_path, record)
    print(
        f"result: {before.volume_ml:.1f} -> {after.volume_ml:.1f} mL "
        f"(delta {delta:+.1f} mL)"
    )
    print(f"logged to {log_path}")
    return record


def _run_pulse(args) -> int:
    level = PourLevel(args.level)
    _require_motion_confirmation(args, f"single water {level.value} pulse")
    _, pourer = _connect_pourer(args)
    volume = VolumeHttpClient(args.volume_url)
    _run_one_water_pulse(
        pourer=pourer,
        volume=volume,
        level=level,
        settle_s=args.settle,
        log_path=args.log,
        metadata={
            "test": "single_pulse",
            "arm": args.arm,
            "joint_index": args.joint_index,
            "direction": args.direction,
        },
    )
    return 0


def _parse_levels(value: str) -> list[PourLevel]:
    names = [item.strip() for item in value.split(",") if item.strip()]
    if not names:
        raise ValueError("at least one calibration level is required")
    levels = [PourLevel(name) for name in names]
    if len(set(levels)) != len(levels):
        raise ValueError("calibration levels must be distinct")
    return levels


def _run_calibrate(args) -> int:
    levels = _parse_levels(args.levels)
    if args.repeats <= 0:
        raise ValueError("--repeats must be positive")
    _require_motion_confirmation(
        args,
        f"water profile calibration: {', '.join(x.value for x in levels)}",
    )
    _, pourer = _connect_pourer(args)
    volume = VolumeHttpClient(args.volume_url)

    records = []
    for level in levels:
        for repeat in range(1, args.repeats + 1):
            input(
                f"Prepare bottle/cylinder for {level.value} repeat "
                f"{repeat}/{args.repeats}; press Enter when safe: "
            )
            records.append(
                _run_one_water_pulse(
                    pourer=pourer,
                    volume=volume,
                    level=level,
                    settle_s=args.settle,
                    log_path=args.log,
                    metadata={
                        "test": "profile_calibration",
                        "repeat": repeat,
                        "arm": args.arm,
                        "joint_index": args.joint_index,
                        "direction": args.direction,
                    },
                )
            )

    print("\nCalibration summary:")
    for level in levels:
        deltas = [
            row["delta_ml"]
            for row in records
            if row["profile"]["level"] == level.value
        ]
        mean = sum(deltas) / len(deltas)
        spread = max(deltas) - min(deltas)
        print(
            f"  {level.value}: mean={mean:.2f} mL, "
            f"min={min(deltas):.2f}, max={max(deltas):.2f}, range={spread:.2f}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {
        "status": _run_status,
        "joint": _run_joint,
        "empty": _run_empty,
        "pulse": _run_pulse,
        "calibrate": _run_calibrate,
    }
    try:
        return handlers[args.command](args)
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        print(f"hardware test failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
