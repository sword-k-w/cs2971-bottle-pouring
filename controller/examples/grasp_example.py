"""A fixed, synthetic hold observation, independent of any grasp planner."""

from collections.abc import Callable
from dataclasses import dataclass
from uuid import uuid4

from robot.types import Arm
from controller.adapters.grasp import GraspAdapter
from controller.adapters.session import MockSession
from controller.interfaces import GraspController, GraspFailure, HoldReport, RobotSession
from controller.types import Color, Task

DemoSession = MockSession


@dataclass
class DemoGraspBackend:
    """Produce a synthetic hold and its next observation in one Python call."""

    progress: Callable[[str], None] | None = None

    def grasp_and_transfer(self, color: Color, robot: RobotSession) -> HoldReport | GraspFailure:
        if robot.mode != "mock":
            return {"error": "mock_session_required"}
        if robot.phase != "grasp":
            return {"error": "grasp_control_required"}
        if self.progress:
            self.progress("grip_verified")
        # Only the legacy MockSession needs manual publication. See robot_grasp.py for device views.
        hold_request_id = uuid4().hex
        hold_observation_id = uuid4().hex
        observation_id = uuid4().hex
        robot.publish_observation(observation_id, phase="grasp", handoff_id=None)
        if self.progress:
            self.progress("holding_at_cylinder")

        return sample_hold_report(robot.session_id, color, hold_request_id,
                                  hold_observation_id, observation_id)


def sample_hold_report(
    session_id: str, color: Color, hold_request_id: str,
    hold_observation_id: str, observation_id: str, arm: Arm = "left",
) -> HoldReport:
    """Synthetic verified single-arm hold shared by both offline execution paths."""
    return {
        "session_id": session_id,
        "hold_request_id": hold_request_id,
        "hold_observation_id": hold_observation_id,
        "request": {
            "environment": "mock",
            "request_id": uuid4().hex,
            "previous": {
                "command": {"cmd": "hold", "request_id": hold_request_id, "tag": "hold"},
                "result": {"status": "feedback_verified", "feedback": {"holding": True}},
                "executed": True,
            },
            "context": {
                "target": color, "arm": "auto", "frame": "chassis_base_link",
                "observation_id": observation_id,
                "robot_status": {"motion": {"is_moving": False, "is_navigating": False}},
                "scene": {
                    "holding": True,
                    "payload": {
                        "arm": arm, "height": 0.12, "radius": 0.03, "offset": 0.04,
                        "axis_local": [0.0, 0.0, 1.0], "trial_verified": True,
                    },
                },
            },
        },
        # 此处为合成数据。分阶段后端使用 hold 后同一帧的测量和反馈。
        "measurements": {
            "observation_id": observation_id, "bottle_color": color,
            "mouth_xyz_m": [0.5, 0.1 if arm == "left" else -0.1, 1.0], "rim_xyz_m": [0.5, 0.0, 0.97],
            "outer_radius_m": 0.02, "grip_verified": True, "upright": True,
        },
    }


class DemoGrasp(GraspAdapter):
    def __init__(self, progress: Callable[[str], None] | None = None) -> None:
        super().__init__(DemoGraspBackend(progress))


if __name__ == "__main__":
    controller: GraspController = DemoGrasp()
    print(controller.run(Task("blue", 40.0), DemoSession()))
