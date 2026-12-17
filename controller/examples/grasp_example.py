"""A fixed, synthetic hold observation, independent of any grasp planner."""

from dataclasses import dataclass

from controller.interfaces import GraspController, RobotSession
from controller.types import (
    BottleState, CylinderState, GraspResult, Mode, PourReady, RobotState, Task,
)


@dataclass
class DemoSession:
    session_id: str = "offline-demo"
    mode: Mode = "mock"
    stopped: bool = False

    def stop(self) -> None:
        self.stopped = True


class DemoGrasp:
    def run(self, task: Task, robot: RobotSession) -> GraspResult:
        if robot.mode != "mock":
            return GraspResult(False, error="mock_session_required")
        ready = PourReady(
            arm="left",
            bottle=BottleState(
                color=task.color, height_m=0.12, radius_m=0.03, grasp_offset_m=0.04,
                mouth_xyz_m=(0.5, 0.1, 1.0), axis_local=(0.0, 0.0, 1.0),
            ),
            cylinder=CylinderState(rim_xyz_m=(0.5, 0.0, 0.97), outer_radius_m=0.02),
            robot=RobotState(
                mode=robot.mode, session_id=robot.session_id, observation_id="demo-frame-1",
                holding=True, base_stopped=True, grip_verified=True, upright=True,
            ),
        )
        return GraspResult(True, ready=ready)


if __name__ == "__main__":
    controller: GraspController = DemoGrasp()
    print(controller.run(Task("blue", 40.0), DemoSession()))
