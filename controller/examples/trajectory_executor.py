"""Mock-only PourExecutor for the fixed single-arm fixture. No physical pour model."""

from dataclasses import dataclass, replace
from math import atan2, cos, degrees, isfinite, radians, sin

from controller.adapters.stage import StageSession
from controller.types import MotionResult, PourReady, PourState
from controller.validation import validate_binding
from robot.feedback import RobotFeedback
from robot.interfaces import ArmRobot, RobotView
from robot.trajectory import CartesianPoint, CartesianTrajectory


@dataclass(frozen=True)
class MockHoldMonitor:
    """Read the fixed single-arm fixture through the current read-only view."""

    devices: RobotView
    ready: PourReady

    def __post_init__(self) -> None:
        validate_binding(StageSession(self.devices), self.ready, "paused")
        self._check_geometry()

    def _check_geometry(self) -> None:
        if self.ready.bottle.axis_local != (0, 0, 1):
            raise ValueError("unsupported_mock_geometry")

    def _state(self, state: RobotFeedback) -> PourState:
        if state.session_id != self.ready.robot.session_id or state.health != "OK":
            raise ValueError("unverified_mock_feedback")
        if state.arms[self.ready.arm].is_moving is not False or state.grippers[self.ready.arm].is_moving is not False:
            raise ValueError("mock_hold_not_stationary")
        # Only the mock's X rotation about the pinch center is modeled.
        pose = state.arms[self.ready.arm].tcp_pose
        x, y, z, w = pose.quaternion_xyzw
        if y != 0 or z != 0:
            raise ValueError("unsupported_mock_orientation")
        angle = degrees(2 * atan2(x, w)) * (1 if self.ready.arm == "left" else -1)
        return PourState(angle, angle == 0, state.grippers[self.ready.arm].contact == "CANDIDATE",
                         state.base.is_moving is False and state.base.is_navigating is False)

    def get_state(self) -> PourState:
        return self._state(self.devices.get_state(timeout_s=1))


@dataclass(frozen=True)
class TrajectoryExecutor(MockHoldMonitor):
    devices: ArmRobot

    def __post_init__(self) -> None:
        validate_binding(StageSession(self.devices), self.ready, "pour")
        self._check_geometry()

    def tilt_to(self, angle_deg: float, speed_deg_s: float) -> MotionResult:
        if (not isfinite(angle_deg) or not 0 <= angle_deg <= 180
                or not isfinite(speed_deg_s) or speed_deg_s <= 0):
            return MotionResult(False, error="invalid_mock_tilt")
        obs = self.devices.get_observation(required=(), timeout_s=1)
        state = self._state(obs.state)
        if not state.grip_verified or not state.base_stopped:
            return MotionResult(False, error="mock_hold_changed")
        ctx = self.devices.create_action_context(
            observation_id=obs.observation_id, capture_seq=obs.capture_seq, timeout_s=30,
        )
        start = obs.state.arms[self.ready.arm].tcp_pose
        half = radians(angle_deg) / 2 * (1 if self.ready.arm == "left" else -1)
        end = replace(start, quaternion_xyzw=(sin(half), 0, 0, cos(half)))
        duration = abs(angle_deg - state.angle_deg) / speed_deg_s
        if duration == 0:
            return MotionResult(True, state)
        path = CartesianTrajectory(self.ready.arm, (CartesianPoint(0, start), CartesianPoint(duration, end)))
        check = self.devices.arm.validate_trajectory(path, context=ctx)
        if not check.valid:
            return MotionResult(False, error=check.error.code if check.error else "invalid_path")
        result = self.devices.arm.execute_trajectory(path, context=ctx)
        if result.status != "SUCCEEDED":
            return MotionResult(False, error=result.error.code if result.error else result.status)
        return MotionResult(True, self.get_state())

    def return_upright(self) -> MotionResult:
        return self.tilt_to(0, 1)

    def stop(self) -> None:
        self.devices.stop()
