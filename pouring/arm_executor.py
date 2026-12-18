"""Controller PourExecutor implemented on the public ArmRobot trajectory API."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, degrees, isfinite, radians, sin, sqrt

from controller.adapters.stage import StageSession
from controller.types import MotionResult, PourReady, PourState
from controller.validation import validate_binding
from robot.interfaces import ArmRobot
from robot.trajectory import CartesianPoint, CartesianTrajectory
from robot.types import Pose


@dataclass
class ArmRobotPourExecutor:
    """Tilt around the bottle mouth while preserving the shared handoff."""

    devices: ArmRobot
    ready: PourReady
    complete_cycle_trajectory: bool = False
    timeout_s: float = 30.0
    upright_tolerance_deg: float = 0.5

    def __post_init__(self) -> None:
        validate_binding(StageSession(self.devices), self.ready, "pour")
        if self.timeout_s <= 0 or self.upright_tolerance_deg <= 0:
            raise ValueError("invalid_executor_limits")
        state = self.devices.get_state(timeout_s=1)
        self._reference = state.arms[self.ready.arm].tcp_pose
        self._cycle_already_upright = False

    def get_state(self) -> PourState:
        feedback = self.devices.get_state(timeout_s=1)
        arm = feedback.arms[self.ready.arm]
        gripper = feedback.grippers[self.ready.arm]
        angle = self._angle(arm.tcp_pose)
        if abs(angle) <= self.upright_tolerance_deg:
            angle = 0.0
        return PourState(
            angle,
            angle == 0.0,
            gripper.contact == "CANDIDATE" and gripper.is_moving is False,
            feedback.base.is_moving is False and feedback.base.is_navigating is False,
        )

    def tilt_to(self, angle_deg: float, speed_deg_s: float) -> MotionResult:
        if (not isfinite(angle_deg) or not 0 <= angle_deg <= 180
                or not isfinite(speed_deg_s) or speed_deg_s <= 0):
            return MotionResult(False, error="invalid_tilt")
        observation = self.devices.get_observation(required=(), timeout_s=1)
        before = self._state_from_feedback(observation.state)
        if not before.grip_verified or not before.base_stopped:
            return MotionResult(False, error="hold_changed")
        start = observation.state.arms[self.ready.arm].tcp_pose
        duration = abs(angle_deg - before.angle_deg) / speed_deg_s
        if duration == 0:
            return MotionResult(True, before)
        tilted = self._pose_at_angle(start, angle_deg)
        points = [CartesianPoint(0, start), CartesianPoint(duration, tilted)]
        if self.complete_cycle_trajectory and angle_deg > 0:
            points.append(CartesianPoint(duration * 2, self._reference))
        trajectory = CartesianTrajectory(self.ready.arm, tuple(points))
        context = self.devices.create_action_context(
            observation_id=observation.observation_id,
            capture_seq=observation.capture_seq,
            timeout_s=self.timeout_s,
        )
        check = self.devices.arm.validate_trajectory(trajectory, context=context)
        if not check.valid:
            return MotionResult(False, error=check.error.code if check.error else "invalid_path")
        result = self.devices.arm.execute_trajectory(trajectory, context=context)
        if result.status != "SUCCEEDED":
            return MotionResult(False, error=result.error.code if result.error else result.status)
        self._cycle_already_upright = self.complete_cycle_trajectory and angle_deg > 0
        return MotionResult(True, self.get_state())

    def return_upright(self) -> MotionResult:
        if self._cycle_already_upright:
            self._cycle_already_upright = False
            state = self.get_state()
            if not state.upright:
                return MotionResult(False, error="cycle_return_unverified")
            return MotionResult(True, state)
        return self.tilt_to(0.0, 30.0)

    def update_upright_reference(self) -> MotionResult:
        state = self.get_state()
        if not state.grip_verified or not state.base_stopped:
            return MotionResult(False, error="hold_changed")
        feedback = self.devices.get_state(timeout_s=1)
        self._reference = feedback.arms[self.ready.arm].tcp_pose
        self._cycle_already_upright = False
        return MotionResult(True, PourState(0.0, True, True, True))

    def stop(self) -> None:
        self.devices.stop()

    def _state_from_feedback(self, feedback) -> PourState:
        arm = feedback.arms[self.ready.arm]
        gripper = feedback.grippers[self.ready.arm]
        angle = self._angle(arm.tcp_pose)
        if abs(angle) <= self.upright_tolerance_deg:
            angle = 0.0
        return PourState(
            angle, angle == 0.0,
            gripper.contact == "CANDIDATE" and gripper.is_moving is False,
            feedback.base.is_moving is False and feedback.base.is_navigating is False,
        )

    def _angle(self, pose: Pose) -> float:
        relative = _multiply(_conjugate(self._reference.quaternion_xyzw), pose.quaternion_xyzw)
        x, y, z, w = relative
        if abs(y) > 1e-5 or abs(z) > 1e-5:
            raise ValueError("unsupported_tilt_axis")
        return degrees(2 * atan2(x, w))

    def _pose_at_angle(self, start: Pose, angle_deg: float) -> Pose:
        half = radians(angle_deg) / 2
        target_q = _normalize(_multiply(self._reference.quaternion_xyzw,
                                       (sin(half), 0.0, 0.0, cos(half))))
        offset_local = tuple(
            value * (self.ready.bottle.height_m - self.ready.bottle.grasp_offset_m)
            for value in self.ready.bottle.axis_local
        )
        mouth = _add(start.position_m, _rotate(start.quaternion_xyzw, offset_local))
        target_position = _subtract(mouth, _rotate(target_q, offset_local))
        return Pose(target_position, target_q)


def _multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
        aw*bw - ax*bx - ay*by - az*bz,
    )


def _conjugate(q):
    return (-q[0], -q[1], -q[2], q[3])


def _normalize(q):
    length = sqrt(sum(value * value for value in q))
    return tuple(value / length for value in q)


def _rotate(q, vector):
    rotated = _multiply(_multiply(q, (*vector, 0.0)), _conjugate(q))
    return rotated[:3]


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def _subtract(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))
