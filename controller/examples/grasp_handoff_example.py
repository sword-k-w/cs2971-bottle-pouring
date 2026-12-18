"""Inspect a synthetic post-hold report and the resulting GraspResult. No hardware."""

import argparse
from dataclasses import asdict
import json
import sys

from controller.adapters.grasp import GraspAdapter
from controller.examples.grasp_example import DemoGraspBackend, DemoSession
from controller.interfaces import GraspFailure, HoldReport, RobotSession
from controller.types import Color, Task


class ExampleBackend(DemoGraspBackend):
    def __init__(self, fault: str | None) -> None:
        super().__init__()
        self.fault = fault

    def grasp_and_transfer(self, color: Color, robot: RobotSession) -> HoldReport | GraspFailure:
        report = super().grasp_and_transfer(color, robot)
        if "error" not in report:
            if self.fault == "color":
                report["measurements"]["bottle_color"] = "red"
            elif self.fault == "stale":
                report["measurements"]["observation_id"] = report["hold_observation_id"]
            elif self.fault == "grip":
                report["measurements"]["grip_verified"] = False
        print(json.dumps({"backend": report}, indent=2))
        return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fault", choices=["color", "stale", "grip"])
    args = parser.parse_args(argv)
    robot = DemoSession()
    grasp = GraspAdapter(ExampleBackend(args.fault))
    result = grasp.run(Task("blue", 40), robot)
    print(json.dumps({"grasp": asdict(result)}, indent=2))
    if not result.success:
        print(result.error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
