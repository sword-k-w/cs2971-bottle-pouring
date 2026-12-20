"""Wire the staged task to the shared controller and adaptive pouring policy."""
from dataclasses import dataclass
from math import atan2, degrees, hypot

from scipy.spatial.transform import Rotation

from controller.adapters.runtime_session import RuntimeSession
from controller.adapters.stage import StageSession
from controller.interfaces import VolumeReader
from controller.state_machine import TaskController
from controller.types import PourReady, PourState, Scenario
from controller.validation import validate_binding
from pouring.arm_executor import ArmRobotPourExecutor
from pouring.integration import AdaptivePourConfig, AdaptivePourController
from robot.interfaces import RobotView, StagedRuntime

from .cycle import Transfer


@dataclass(frozen=True)
class PausedHoldMonitor:
    """Read the actual holding arm through the paused grant, without an executor."""

    view: RobotView
    ready: PourReady

    def get_state(self) -> PourState:
        validate_binding(StageSession(self.view), self.ready, "paused")
        state = self.view.get_state(timeout_s=1)
        if state.session_id != self.ready.robot.session_id or state.health != "OK" or not state.stationary:
            raise ValueError("unverified_hold")
        arm = self.ready.arm
        pose = state.arms[arm].tcp_pose
        # Measure inclination from gravity, independent of tool yaw and quaternion sign.
        x, y, z = Rotation.from_quat(pose.quaternion_xyzw).apply(self.ready.bottle.axis_local)
        tilt = degrees(atan2(hypot(x, y), z))
        upright = tilt <= ArmRobotPourExecutor.upright_tolerance_deg
        return PourState(angle_deg=0.0 if upright else tilt, upright=upright,
                         grip_verified=state.grippers[arm].contact == "CANDIDATE", base_stopped=True)


def build_controller(runtime: StagedRuntime, transfer: Transfer, *, reader: VolumeReader,
                     settle_s: float = 0., scenario: Scenario = "experiment", **kwargs) -> TaskController:
    """Use one task's transfer for both factories, including early return from pause."""
    return TaskController(
        robot=RuntimeSession(runtime),
        grasp_factory=transfer.grasp_factory,
        reset_factory=transfer.reset_factory,
        executor_factory=ArmRobotPourExecutor,
        hold_factory=PausedHoldMonitor,
        pour=AdaptivePourController(AdaptivePourConfig(
            settle_s=settle_s, retry_read_errors=scenario != "test",
        )),
        scenario=scenario,
        reader=reader,
        **kwargs,
    )
