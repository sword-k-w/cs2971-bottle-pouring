"""Unified, safety-gated CLI for the pre-positioned real-robot pouring flow."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from controller.adapters.volume import ManualVolumeReader
from controller.interfaces import PourStopError
from controller.validation import validate_hold
from controller.models.wall_oss import EMBODIMENT, MODEL_VERSION, load_api_key
from controller.types import (
    BottleState,
    CylinderState,
    PourReady,
    RobotState,
    Task,
)

from .controller import PourProfile
from .flow_alignment import FlowAlignmentConfig, FlowHttpClient
from .integration import (
    AdaptivePourController,
    AlignmentRequest,
    ExecutorFlowAligner,
    VlaAlignmentCorrector,
    X2HoldSample,
    X2PourExecutor,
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
from .volume_policy import (
    VolumePlan,
    add_policy_arguments,
    formal_config,
    policy_config,
)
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
    pour.add_argument("--spill-approach", type=Path, help="Current visual handoff for phone spill correction")
    volume = pour.add_mutually_exclusive_group(required=True)
    volume.add_argument("--volume-url")
    volume.add_argument("--manual-volume", action="store_true",
                        help="Enter the current total in mL on the terminal at each reading")
    pour.add_argument("--joint-index", type=int, default=5)
    pour.add_argument("--direction", type=int, choices=(-1, 1), help="default -1 for right J6, +1 otherwise")
    add_policy_arguments(pour)
    pour.add_argument("--trajectory-hz", type=float, default=20.0)
    pour.add_argument("--action-hz", type=float, default=5.0)
    pour.add_argument("--execute-steps", type=int, default=1)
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


def _serial_spill(args):
    from .serial_spill import serial_spill

    return serial_spill(args)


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

        spill = _serial_spill(args) if args.command == "pour" and args.spill_approach else None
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

        def hold_probe() -> X2HoldSample:
            current = float(gripper.get_position(timeout=X2_RPC_TIMEOUT_S).position)
            odometry = robot.chassis.get_odometry(timeout=X2_RPC_TIMEOUT_S)
            twist = getattr(getattr(odometry, "twist", None), "twist", None)
            linear = getattr(twist, "linear", None)
            angular = getattr(twist, "angular", None)
            if linear is None or angular is None:
                raise RuntimeError("missing chassis velocity feedback")
            velocity = (float(linear.x), float(linear.y), float(angular.z))
            return X2HoldSample(baseline, current, args.gripper_drift, velocity)

        executor = X2PourExecutor(session, ready, pourer, hold_probe=hold_probe)
        if args.onset_mode == "flow":
            planner = FixedStartAnglePlanner(args.start_angle, args.angle_step, args.max_angle)
            probe = PourProfile(args.start_angle, args.probe_hold, args.motion_time)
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
            controller = AdaptivePourController(
                formal_config(planner, probe, policy_config(args)), aligner=aligner, progress=print,
            )
        else:
            controller = VolumePlan.from_args(args).build(progress=print)
            controller.spill = spill
        task = Task(args.color, args.target_ml)
        reader = ManualVolumeReader(task.target_ml) if args.manual_volume else VolumeHttpClient(args.volume_url)
        stop_error = None
        exit_code = 1
        report = {}
        try:
            result = controller.run(task, ready, executor, reader)
            report = vars(result).copy()
            if not executor.stopped and (result.success or result.issue == "goal_unreached"):
                # A volume outcome alone cannot authorize a serial handoff.
                validate_hold(executor.get_state())
                exit_code = 0 if result.success else 3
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
            if report:
                report["handoff_error"] = describe_failure(exc)
                report["success"] = False
            else:
                report = {"success": False, "target_ml": task.target_ml, "error": describe_failure(exc)}

        if executor.stopped or stop_error is not None:
            exit_code = 1
            report["stop_status"] = "unconfirmed" if stop_error else "hold_requested"
            report["stop_error"] = stop_error
            print(f"pour failed: {report.get('handoff_error') or report['error']}")
            if report.get("last_known_ml") is not None:
                print(f"last_known_ml={report['last_known_ml']:g} (最后有效读数，非最终液量)")
            print(f"stop unconfirmed: {stop_error}" if stop_error else "hold requested")
        report["exit_code"] = exit_code
        if args.manual_volume:
            report["volume_source"] = "operator"
        _save(args.output, report)
        return exit_code
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - CLI reports SDK failures
        print(f"live pouring failed: {describe_failure(exc)}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
