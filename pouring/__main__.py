"""Command-line entry point for the first closed-loop pouring prototype."""

from __future__ import annotations

import argparse
import sys

from .controller import PourLevel, PourProfile, PouringConfig, PouringController, PouringError
from .flow_alignment import (
    FlowAlignmentConfig,
    FlowAlignmentController,
    FlowAlignmentError,
    FlowHttpClient,
)
from .robot import (
    DEFAULT_X2ROBOT_SERVER,
    SimulatedRobotPourer,
    X2JointConfig,
    X2JointPourer,
    connect_x2robot,
    pour_direction,
    describe_x2robot,
)
from .source_level import (
    SourceLevelAnglePlanner,
    SourceLevelHttpClient,
    SourceLevelReading,
)
from .volume_client import VolumeHttpClient


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=float, required=True, help="target volume in mL")
    parser.add_argument("--volume-url", default="http://127.0.0.1:8444/read")
    parser.add_argument("--settle", type=float, default=2.0)
    parser.add_argument("--stop-margin", type=float, help="override the 95%% stop threshold with a margin in mL")
    parser.add_argument("--max-pulses", type=int, default=20)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="enable real X2Robot motion; default is simulation",
    )
    parser.add_argument("--server", default=DEFAULT_X2ROBOT_SERVER)
    parser.add_argument("--arm", choices=("left", "right"), default="left")
    parser.add_argument(
        "--joint-index",
        type=int,
        default=5,
        help="zero-based pouring joint index; verify on empty bottle first",
    )
    parser.add_argument("--direction", type=int, choices=(-1, 1), help="default -1 for right J6, +1 otherwise")
    parser.add_argument("--coarse-angle", type=float, default=12.0)
    parser.add_argument("--coarse-hold", type=float, default=0.8)
    parser.add_argument("--medium-angle", type=float, default=8.0)
    parser.add_argument("--medium-hold", type=float, default=0.4)
    parser.add_argument("--fine-angle", type=float, default=4.0)
    parser.add_argument("--fine-hold", type=float, default=0.2)
    parser.add_argument("--motion-time", type=float, default=1.0)
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--source-fill-ratio",
        type=float,
        help="source-container fill ratio in 0..1; enables adaptive angle search",
    )
    source_group.add_argument(
        "--source-level-url",
        help="HTTP endpoint returning fill_ratio and confidence",
    )
    parser.add_argument("--source-min-confidence", type=float, default=0.5)
    parser.add_argument("--angle-safety-margin", type=float, default=3.0)
    parser.add_argument("--angle-search-step", type=float, default=1.0)
    parser.add_argument("--max-pour-angle", type=float, default=35.0)
    parser.add_argument("--detectable-delta", type=float, default=0.5)
    parser.add_argument("--flow-url", help="enable pre-pour stream alignment using this endpoint")
    parser.add_argument("--flow-probe-angle", type=float)
    parser.add_argument("--flow-probe-hold", type=float, default=0.2)
    parser.add_argument("--flow-min-confidence", type=float, default=0.65)
    parser.add_argument("--flow-max-attempts", type=int, default=8)
    parser.add_argument("--flow-max-step-mm", type=float, default=3.0)
    parser.add_argument("--flow-max-total-mm", type=float, default=15.0)
    parser.add_argument("--align-x-joint", type=int)
    parser.add_argument("--align-y-joint", type=int)
    parser.add_argument("--align-x-deg-per-mm", type=float)
    parser.add_argument("--align-y-deg-per-mm", type=float)
    return parser


def profiles_from_args(args) -> dict[PourLevel, PourProfile]:
    return {
        PourLevel.COARSE: PourProfile(args.coarse_angle, args.coarse_hold, args.motion_time),
        PourLevel.MEDIUM: PourProfile(args.medium_angle, args.medium_hold, args.motion_time),
        PourLevel.FINE: PourProfile(args.fine_angle, args.fine_hold, args.motion_time),
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    volume = VolumeHttpClient(args.volume_url)
    try:
        profiles = profiles_from_args(args)
        config = PouringConfig(
            settle_s=args.settle,
            stop_margin_ml=args.stop_margin,
            max_pulses=args.max_pulses,
            profiles=profiles,
        )
        planner = None
        if args.source_fill_ratio is not None or args.source_level_url:
            reading = (
                SourceLevelReading(args.source_fill_ratio)
                if args.source_fill_ratio is not None
                else SourceLevelHttpClient(args.source_level_url).read()
            )
            planner = SourceLevelAnglePlanner(
                reading,
                profiles,
                safety_margin_deg=args.angle_safety_margin,
                search_step_deg=args.angle_search_step,
                max_angle_deg=args.max_pour_angle,
                detectable_delta_ml=args.detectable_delta,
                min_confidence=args.source_min_confidence,
            )
            print(
                f"source fill={reading.fill_ratio:.1%}, confidence={reading.confidence:.2f}, "
                f"estimated onset={planner.estimated_start_deg:.1f} deg, "
                f"search base={planner.search_base_deg:.1f} deg"
            )
    except (OSError, TimeoutError, ValueError) as exc:
        print(f"invalid pouring configuration: {exc}", file=sys.stderr)
        return 2

    if args.execute:
        confirmation = input(
            "REAL MOTION ENABLED. Confirm empty-bottle testing, clear workspace, "
            "and emergency-stop operator present [type POUR]: "
        )
        if confirmation.strip() != "POUR":
            print("aborted")
            return 2
        try:
            robot = connect_x2robot(args.server, enable_control=True)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            print(f"robot connection failed: {exc}", file=sys.stderr)
            return 1
        info = describe_x2robot(robot)
        print(f"connected to {args.server}; model={info.get('model')}")
        pourer = X2JointPourer(
            robot,
            X2JointConfig(
                arm=args.arm,
                joint_index=args.joint_index,
                direction=pour_direction(args.arm, args.joint_index, args.direction),
                align_x_joint_index=args.align_x_joint,
                align_y_joint_index=args.align_y_joint,
                align_x_deg_per_mm=args.align_x_deg_per_mm,
                align_y_deg_per_mm=args.align_y_deg_per_mm,
            ),
        )
    else:
        pourer = SimulatedRobotPourer()

    if args.flow_url:
        probe_angle = args.flow_probe_angle
        if probe_angle is None:
            if planner is None:
                print(
                    "flow alignment requires --flow-probe-angle or a source fill ratio",
                    file=sys.stderr,
                )
                return 2
            probe_angle = planner.estimated_start_deg
        flow_controller = FlowAlignmentController(
            pourer,
            FlowHttpClient(args.flow_url),
            PourProfile(probe_angle, args.flow_probe_hold, args.motion_time),
            FlowAlignmentConfig(
                min_confidence=args.flow_min_confidence,
                max_attempts=args.flow_max_attempts,
                max_step_mm=args.flow_max_step_mm,
                max_total_correction_mm=args.flow_max_total_mm,
            ),
        )
        try:
            alignment = flow_controller.run()
        except (FlowAlignmentError, RuntimeError, ValueError) as exc:
            print(f"flow alignment failed: {exc}", file=sys.stderr)
            return 1
        print(
            f"flow aligned after {alignment.attempts} probes; "
            f"total correction=({alignment.total_x_mm:.1f}, "
            f"{alignment.total_y_mm:.1f}) mm"
        )

    controller = PouringController(
        pourer,
        volume,
        config,
        profile_planner=planner,
    )
    try:
        result = controller.run(args.target)
    except (PouringError, ValueError) as exc:
        print(f"pouring failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"pouring complete: target={result.target_ml:.1f} mL, "
        f"measured={result.final_volume_ml:.1f} mL, pulses={result.pulse_count}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
