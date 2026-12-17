"""Command-line entry point for the first closed-loop pouring prototype."""

from __future__ import annotations

import argparse
import sys

from .controller import PouringConfig, PouringController, PouringError
from .robot import SimulatedRobotPourer, X2JointConfig, X2JointPourer, connect_x2robot
from .volume_client import VolumeHttpClient


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=float, required=True, help="target volume in mL")
    parser.add_argument("--volume-url", default="http://127.0.0.1:8444/read")
    parser.add_argument("--settle", type=float, default=2.0)
    parser.add_argument("--stop-margin", type=float, default=0.7)
    parser.add_argument("--max-pulses", type=int, default=20)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="enable real X2Robot motion; default is simulation",
    )
    parser.add_argument("--server", default="192.168.10.1:50051")
    parser.add_argument("--arm", choices=("left", "right"), default="left")
    parser.add_argument(
        "--joint-index",
        type=int,
        default=5,
        help="zero-based pouring joint index; verify on empty bottle first",
    )
    parser.add_argument("--direction", type=int, choices=(-1, 1), default=1)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    volume = VolumeHttpClient(args.volume_url)
    config = PouringConfig(
        settle_s=args.settle,
        stop_margin_ml=args.stop_margin,
        max_pulses=args.max_pulses,
    )

    if args.execute:
        confirmation = input(
            "REAL MOTION ENABLED. Confirm empty-bottle testing, clear workspace, "
            "and emergency-stop operator present [type POUR]: "
        )
        if confirmation.strip() != "POUR":
            print("aborted")
            return 2
        robot = connect_x2robot(args.server)
        pourer = X2JointPourer(
            robot,
            X2JointConfig(
                arm=args.arm,
                joint_index=args.joint_index,
                direction=args.direction,
            ),
        )
    else:
        pourer = SimulatedRobotPourer()

    controller = PouringController(pourer, volume, config)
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
