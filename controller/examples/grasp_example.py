"""A fixed, synthetic hold observation, independent of any grasp planner."""

from collections.abc import Callable
from dataclasses import dataclass
from uuid import uuid4

from controller.interfaces import GraspController, RobotSession
from controller.types import (
    BottleState, CylinderState, GraspResult, Mode, PourReady, RobotState, Task,
)


@dataclass
class DemoSession:
    session_id: str = "offline-demo"
    mode: Mode = "mock"
    stopped: bool = False
    observation_id: str | None = None

    def stop(self) -> None:
        self.stopped = True
        self.observation_id = None  # The previous hold can no longer authorize actions.


@dataclass
class DemoGrasp:
    progress: Callable[[str], None] | None = None

    def run(self, task: Task, robot: RobotSession) -> GraspResult:
        if robot.mode != "mock":
            return GraspResult(False, error="mock_session_required")
        if isinstance(robot, DemoSession) and robot.stopped:
            return GraspResult(False, error="stopped")
        if self.progress:
            self.progress("grip_verified")
        observation_id = uuid4().hex
        ready = PourReady(
            arm="left",
            bottle=BottleState(
                color=task.color, height_m=0.12, radius_m=0.03, grasp_offset_m=0.04,
                mouth_xyz_m=(0.5, 0.1, 1.0), axis_local=(0.0, 0.0, 1.0),
            ),
            cylinder=CylinderState(rim_xyz_m=(0.5, 0.0, 0.97), outer_radius_m=0.02),
            robot=RobotState(
                mode=robot.mode, session_id=robot.session_id, observation_id=observation_id,
                holding=True, base_stopped=True, grip_verified=True, upright=True,
            ),
        )
        if isinstance(robot, DemoSession):
            robot.observation_id = observation_id
        if self.progress:
            self.progress("holding_at_cylinder")
        return GraspResult(True, ready=ready)


if __name__ == "__main__":
    controller: GraspController = DemoGrasp()
    print(controller.run(Task("blue", 40.0), DemoSession()))
