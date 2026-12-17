"""A fixed, synthetic hold observation, independent of any grasp planner."""

from collections.abc import Callable
from dataclasses import dataclass
from uuid import uuid4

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
        # TODO(李文桢) 抓取后端应记录发出 hold 时的请求和观测编号，
        # 从下一次 ready 读取 request.json 并更新会话观测编号。此示例保留模拟数据。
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
    hold_observation_id: str, observation_id: str,
) -> HoldReport:
    """Synthetic verified left-arm hold shared by both offline execution paths."""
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
                        "arm": "left", "height": 0.12, "radius": 0.03, "offset": 0.04,
                        "axis_local": [0.0, 0.0, 1.0], "trial_verified": True,
                    },
                },
            },
        },
        # TODO(李文桢) 用同一帧观测核实瓶色、瓶口与量筒口位置、量筒外半径、
        # 夹持稳定性和瓶身姿态。无法核实时返回 GraspFailure。
        "measurements": {
            "observation_id": observation_id, "bottle_color": color,
            "mouth_xyz_m": [0.5, 0.1, 1.0], "rim_xyz_m": [0.5, 0.0, 0.97],
            "outer_radius_m": 0.02, "grip_verified": True, "upright": True,
        },
    }


class DemoGrasp(GraspAdapter):
    def __init__(self, progress: Callable[[str], None] | None = None) -> None:
        super().__init__(DemoGraspBackend(progress))


if __name__ == "__main__":
    controller: GraspController = DemoGrasp()
    print(controller.run(Task("blue", 40.0), DemoSession()))
