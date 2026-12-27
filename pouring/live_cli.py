"""Unified, safety-gated CLI for the pre-positioned real-robot pouring flow."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

from controller.interfaces import PourStopError
from controller.models.wall_oss import EMBODIMENT, MODEL_VERSION, load_api_key
from controller.types import (
    BottleState,
    CylinderState,
    PourReady,
    RobotState,
    Task,
)

from .controller import DEFAULT_PROFILES, PourProfile
from .flow_alignment import FlowAlignmentConfig, FlowHttpClient
from .integration import (
    AdaptivePourConfig, AdaptivePourController, AlignmentRequest,
    ExecutorFlowAligner, VolumeAngleSearchConfig, VolumeAngleSearcher,
    VlaAlignmentCorrector, X2PourExecutor,
)
from .robot import (
    DEFAULT_X2ROBOT_SERVER,
    X2_RPC_TIMEOUT_S,
    X2JointConfig,
    X2JointPourer,
    connect_x2robot,
    pour_direction,
)
from .source_level import FixedStartAnglePlanner
from .standalone_motion import describe_failure
from .vla_wall_oss import WallOssApiClient, WallOssVlaBackend
from .volume_client import VolumeHttpClient
from .x2_wall_oss import X2WallOssRuntime


@dataclass
class _LiveSession:
    ready: PourReady
    phase: str = "pour"
    control_epoch: int = 1

    @property
    def session_id(self) -> str:
        return self.ready.robot.session_id

    @property
    def handoff_id(self) -> str:
        return self.ready.robot.handoff_id

    @property
    def observation_id(self) -> str:
        return self.ready.robot.observation_id

    @property
    def mode(self) -> str:
        return "live"

    def stop(self) -> None:
        self.phase = "stopped"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default=DEFAULT_X2ROBOT_SERVER)
    parser.add_argument("--arm", choices=("left", "right"), required=True)
    parser.add_argument("--output", type=Path, default=Path("pouring/data/live-result.json"))
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("observe", help="capture real observations; no model and no motion")

    infer = sub.add_parser("infer", help="capture and infer; save action without motion")
    _add_vla_args(infer)

    adjust = sub.add_parser("adjust", help="execute one bounded VLA correction")
    _add_vla_args(adjust)
    adjust.add_argument("--action-hz", type=float, default=5.0)
    adjust.add_argument("--execute-steps", type=int, default=1)

    pour = sub.add_parser("pour", help="align the stream and run volume feedback")
    _add_vla_args(pour)
    pour.add_argument("--target-ml", type=float, required=True)
    pour.add_argument("--color", choices=("red", "green", "blue", "yellow"), required=True)
    pour.add_argument("--onset-mode", choices=("flow", "volume"), default="flow")
    pour.add_argument("--flow-url")
    pour.add_argument("--volume-url", required=True)
    pour.add_argument("--joint-index", type=int, default=5)
    pour.add_argument("--direction", type=int, choices=(-1, 1), help="default -1 for right J6, +1 otherwise")
    pour.add_argument("--start-angle", type=float, default=20.0)
    pour.add_argument("--angle-step", type=float, default=1.0)
    pour.add_argument("--max-angle", type=float, default=35.0)
    pour.add_argument("--probe-hold", type=float, default=0.2)
    pour.add_argument("--probe-settle", type=float, default=2.0)
    pour.add_argument("--no-change-angle-step", type=float, default=0.1)
    pour.add_argument("--no-change-delta-ml", type=float, default=0.0)
    pour.add_argument("--volume-delta-ml", type=float, default=0.5)
    pour.add_argument(
        "--empty-baseline-zero", action="store_true",
        help="treat below_range or unreadable/meniscus_not_visible as 0 mL at empty baseline",
    )
    pour.add_argument("--volume-read-retries", type=int, default=2)
    pour.add_argument("--volume-poll-interval", type=float, default=0.5)
    pour.add_argument(
        "--motion-time", type=float, default=3.0,
        help="seconds for each tilt and return trajectory",
    )
    pour.add_argument("--trajectory-hz", type=float, default=20.0)
    pour.add_argument("--action-hz", type=float, default=5.0)
    pour.add_argument("--execute-steps", type=int, default=1)
    pour.add_argument("--max-attempts", type=int, default=8)
    pour.add_argument("--max-pour-attempts", type=int, default=40)
    pour.add_argument("--gripper-drift", type=float, default=0.1)
    return parser


def _add_vla_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--error-x-mm", type=float, default=0.0)
    parser.add_argument("--error-y-mm", type=float, default=0.0)
    parser.add_argument("--max-translation-mm", type=float, default=3.0)
    parser.add_argument(
        "--vla-trace", type=Path,
        help="append VLA request metadata and raw/filtered actions to this JSONL file",
    )


def _ready(arm: str, color: str = "blue") -> PourReady:
    session = uuid4().hex
    return PourReady(
        arm=arm,
        bottle=BottleState(color, 0.20, 0.035, 0.10, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        cylinder=CylinderState((0.0, 0.0, 0.0), 0.016),
        robot=RobotState("live", session, uuid4().hex, uuid4().hex, True, True, True, True),
    )


def _instruction(args: argparse.Namespace) -> str:
    return (
        "Keep the bottle upright and keep the current gripper opening. Do not pour. "
        "Make one small holding-hand adjustment toward the graduated-cylinder opening. "
        "Keep the other arm, base, lift and head still. Stop and hold. "
        f"Measured stream offset: x={args.error_x_mm:.1f} mm, "
        f"y={args.error_y_mm:.1f} mm."
    )


def _request(args: argparse.Namespace, ready: PourReady) -> AlignmentRequest:
    return AlignmentRequest(
        ready, args.error_x_mm, args.error_y_mm,
        args.max_translation_mm, _instruction(args),
    )


def _api() -> WallOssApiClient:
    return WallOssApiClient(load_api_key(), model_version=os.environ.get("WALL_OSS_MODEL", MODEL_VERSION))


def _save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved: {path}")


def _confirm(word: str) -> None:
    answer = input(f"REAL ROBOT MOTION. Empty/capped bottle and emergency-stop operator required. Type {word}: ")
    if answer.strip() != word:
        raise RuntimeError("operator confirmation rejected")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "observe":
            robot = connect_x2robot(args.server, enable_control=False)
            runtime = X2WallOssRuntime(robot, args.arm)
            observation = runtime.observe()
            summary = observation["observation"]
            summary = {
                "state": summary["state"],
                "image_base64_lengths": {k: len(v) for k, v in summary["images"].items()},
            }
            _save(args.output, summary)
            return 0

        ready = _ready(args.arm, getattr(args, "color", "blue"))
        if args.command == "infer":
            robot = connect_x2robot(args.server, enable_control=False)
            runtime = X2WallOssRuntime(robot, args.arm)
            chunks: list[dict] = []
            backend = WallOssVlaBackend(
                _api(), runtime.observe, lambda chunk: chunks.append(chunk) or True,
                embodiment=os.environ.get("WALL_OSS_EMBODIMENT", EMBODIMENT),
                execute_steps=1,
                trace_path=args.vla_trace,
            )
            backend.adjust_pour_pose(request=_request(args, ready))
            _save(args.output, chunks[0])
            return 0

        _confirm("MOVE")
        robot = connect_x2robot(args.server, enable_control=True)
        backend = None
        if args.command == "adjust":
            runtime = X2WallOssRuntime(robot, args.arm, action_hz=args.action_hz)
            backend = WallOssVlaBackend(
                _api(), runtime.observe, runtime.execute, execute_steps=args.execute_steps,
                embodiment=os.environ.get("WALL_OSS_EMBODIMENT", EMBODIMENT),
                trace_path=args.vla_trace,
            )
            moved = backend.adjust_pour_pose(request=_request(args, ready))
            _save(args.output, {"success": moved, "mode": "adjust"})
            return 0 if moved else 1

        gripper = getattr(robot, f"{args.arm}_gripper")
        baseline = float(gripper.get_position(timeout=X2_RPC_TIMEOUT_S).position)
        session = _LiveSession(ready)
        direction = pour_direction(args.arm, args.joint_index, args.direction)
        pourer = X2JointPourer(
            robot,
            X2JointConfig(args.arm, args.joint_index, direction),
            trajectory_hz=args.trajectory_hz,
            return_motion_s=args.motion_time,
        )

        def hold_probe() -> tuple[bool, bool]:
            current = float(gripper.get_position(timeout=X2_RPC_TIMEOUT_S).position)
            odometry = robot.chassis.get_odometry(timeout=X2_RPC_TIMEOUT_S)
            twist = getattr(getattr(odometry, "twist", None), "twist", None)
            linear = getattr(twist, "linear", None)
            angular = getattr(twist, "angular", None)
            if linear is None or angular is None:
                raise RuntimeError("missing chassis velocity feedback")
            velocity = (float(linear.x), float(linear.y), float(angular.z))
            base_stopped = all(abs(value) <= 1e-3 for value in velocity)
            return abs(current - baseline) <= args.gripper_drift, base_stopped

        executor = X2PourExecutor(session, ready, pourer, hold_probe=hold_probe)
        planner = FixedStartAnglePlanner(args.start_angle, args.angle_step, args.max_angle)
        probe = PourProfile(args.start_angle, args.probe_hold, args.motion_time)
        aligner = None
        onset_searcher = None
        if args.onset_mode == "flow":
            if not args.flow_url:
                raise ValueError("flow onset mode requires --flow-url")
            runtime = X2WallOssRuntime(robot, args.arm, action_hz=args.action_hz)
            backend = WallOssVlaBackend(
                _api(), runtime.observe, runtime.execute, execute_steps=args.execute_steps,
                embodiment=os.environ.get("WALL_OSS_EMBODIMENT", EMBODIMENT),
                trace_path=args.vla_trace,
            )
            aligner = ExecutorFlowAligner(
                FlowHttpClient(args.flow_url), probe,
                corrector=VlaAlignmentCorrector(backend),
                angle_planner=planner,
                config=FlowAlignmentConfig(
                    max_attempts=args.max_attempts, settle_s=args.probe_settle,
                ),
                progress=print,
            )
        else:
            onset_searcher = VolumeAngleSearcher(
                planner, probe,
                VolumeAngleSearchConfig(
                    detectable_delta_ml=args.volume_delta_ml,
                    max_attempts=args.max_attempts,
                    read_retries=args.volume_read_retries,
                    settle_s=args.probe_settle,
                    poll_interval_s=args.volume_poll_interval,
                    empty_baseline_zero=args.empty_baseline_zero,
                ),
                progress=print,
            )
        controller = AdaptivePourController(
            AdaptivePourConfig(
                profiles=planner.formal_profiles({
                    level: replace(profile, motion_s=args.motion_time)
                    for level, profile in DEFAULT_PROFILES.items()
                }),
                no_change_angle_step_deg=args.no_change_angle_step,
                no_change_delta_ml=args.no_change_delta_ml,
                max_angle_deg=args.max_angle,
                max_attempts=args.max_pour_attempts,
                tolerate_pulse_regression=args.onset_mode == "volume",
            ),
            aligner=aligner, onset_searcher=onset_searcher, progress=print,
        )
        task = Task(args.color, args.target_ml)
        reader = VolumeHttpClient(args.volume_url)
        stop_error = None
        try:
            result = controller.run(task, ready, executor, reader)
            report = vars(result).copy()
        except PourStopError as exc:
            # The controller already requested a stop. Do not dispatch a second hold.
            report = vars(exc.result).copy()
            stop_error = describe_failure(exc.stop_error)
        except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - last chance to request a stop
            # This standalone entry point has no TaskController to catch interruptions
            # between actions (for example while settling or reading the volume).
            try:
                executor.stop()
            except (Exception, KeyboardInterrupt) as stop_exc:  # noqa: BLE001 - preserve both errors
                stop_error = describe_failure(stop_exc)
            report = {"success": False, "target_ml": task.target_ml, "error": describe_failure(exc)}

        if executor.stopped or stop_error is not None:
            report["stop_status"] = "unconfirmed" if stop_error else "hold_requested"
            report["stop_error"] = stop_error
            print(f"pour failed: {report['error']}")
            print(f"stop unconfirmed: {stop_error}" if stop_error else "hold requested")
        _save(args.output, report)
        return 0 if report["success"] else 1
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - CLI reports SDK failures
        print(f"live pouring failed: {describe_failure(exc)}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
