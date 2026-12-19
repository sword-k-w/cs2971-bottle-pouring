"""X2Robot observation and bounded action runtime for WALL-OSS."""

from __future__ import annotations

import base64
from math import asin, atan2, copysign, cos, isfinite, pi, sin, sqrt
from time import sleep
from typing import Any


class X2WallOssRuntime:
    """Capture public-v2 observations and execute only the selected holding arm."""

    def __init__(
        self, robot: Any, holding_arm: str, *, action_hz: float = 10.0,
        feedback_tolerance_m: float = 0.015, stationary_tolerance_m: float = 0.005,
        gripper_tolerance: float = 0.1,
    ) -> None:
        if holding_arm not in ("left", "right"):
            raise ValueError("holding_arm must be left or right")
        if not all(isfinite(v) and v > 0 for v in (
            action_hz, feedback_tolerance_m, stationary_tolerance_m, gripper_tolerance
        )):
            raise ValueError("invalid X2 WALL-OSS runtime limits")
        self.robot = robot
        self.holding_arm = holding_arm
        self.action_hz = action_hz
        self.feedback_tolerance_m = feedback_tolerance_m
        self.stationary_tolerance_m = stationary_tolerance_m
        self.gripper_tolerance = gripper_tolerance

    def observe(self) -> dict[str, Any]:
        return {
            "observation": {
                "images": {
                    "front": self._jpeg(self.robot.head_camera.get_rgb_image(timeout=5)),
                    "left_wrist": self._jpeg(
                        self.robot.left_arm_camera.get_raw_image(timeout=5)
                    ),
                    "right_wrist": self._jpeg(
                        self.robot.right_arm_camera.get_raw_image(timeout=5)
                    ),
                },
                "state": {
                    "left_ee": self._arm_state("left"),
                    "right_ee": self._arm_state("right"),
                },
            }
        }

    def execute(self, chunk: dict[str, Any]) -> bool:
        actions = chunk.get("actions", {})
        key = f"{self.holding_arm}_ee"
        block = actions.get(key)
        if not isinstance(block, dict):
            raise RuntimeError(f"missing {key} action")
        other = "right" if self.holding_arm == "left" else "left"
        other_before = self._arm_state(other)
        grip_before = self._arm_state(self.holding_arm)["gripper"]
        positions = block["position"]
        rotations = block["rotation_rpy"]
        if not positions or len(positions) != len(rotations):
            raise RuntimeError("invalid action chunk")

        self._set_mode(end_pose=True)
        try:
            arm = getattr(self.robot, f"{self.holding_arm}_arm")
            for position, rpy in zip(positions, rotations, strict=True):
                result = arm.set_end_pose(self._pose(position, rpy), timeout=5)
                if not result.is_success:
                    raise RuntimeError(result.error_message or "set_end_pose failed")
                sleep(1.0 / self.action_hz)
        finally:
            self._set_mode(end_pose=False)

        final = self._arm_state(self.holding_arm)
        if _distance(final["position"], positions[-1]) > self.feedback_tolerance_m:
            raise RuntimeError("holding arm did not reach bounded VLA target")
        if abs(final["gripper"] - grip_before) > self.gripper_tolerance:
            raise RuntimeError("gripper changed during VLA adjustment")
        other_after = self._arm_state(other)
        if _distance(other_before["position"], other_after["position"]) > self.stationary_tolerance_m:
            raise RuntimeError("non-holding arm moved during VLA adjustment")
        return True

    def _arm_state(self, side: str) -> dict[str, Any]:
        stamped = getattr(self.robot, f"{side}_arm").get_end_pose(timeout=5)
        pose = stamped.pose
        if pose is None or pose.position is None or pose.orientation is None:
            raise RuntimeError(f"missing {side} end pose")
        q = pose.orientation
        return {
            "position": [pose.position.x, pose.position.y, pose.position.z],
            "rotation_rpy": list(_quaternion_to_rpy(q.x, q.y, q.z, q.w)),
            "gripper": float(getattr(self.robot, f"{side}_gripper").get_position(
                timeout=5
            ).position),
        }

    def _set_mode(self, *, end_pose: bool) -> None:
        from x2robot.sdk import ManipulatorControlMode, ManipulatorControlModeParam
        mode = (ManipulatorControlMode.MANIPULATOR_END_POSE if end_pose
                else ManipulatorControlMode.MANIPULATOR_JOINT_POSITIONS)
        result = self.robot.robot_control.set_manipulator_control_mode(
            ManipulatorControlModeParam(mode=mode), timeout=5
        )
        if not result.is_success:
            raise RuntimeError(result.error_message or "failed to switch manipulator mode")

    @staticmethod
    def _jpeg(image: Any) -> str:
        data = bytes(getattr(image, "data", b""))
        if len(data) < 4 or not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
            raise RuntimeError("camera did not return a valid JPEG")
        return base64.b64encode(data).decode("ascii")

    @staticmethod
    def _pose(position: list[float], rpy: list[float]) -> Any:
        from x2robot.geometry_msgs import Point, Pose, Quaternion
        if len(position) != 3 or len(rpy) != 3:
            raise RuntimeError("invalid pose target")
        q = _rpy_to_quaternion(*map(float, rpy))
        return Pose(Point(*map(float, position)), Quaternion(*q))


def _distance(a: list[float], b: list[float]) -> float:
    return sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b, strict=True)))


def _quaternion_to_rpy(x: float, y: float, z: float, w: float) -> tuple[float, float, float]:
    roll = atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y))
    value = 2 * (w*y - z*x)
    pitch = copysign(pi / 2, value) if abs(value) >= 1 else asin(value)
    yaw = atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    return roll, pitch, yaw


def _rpy_to_quaternion(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = cos(roll/2), sin(roll/2)
    cp, sp = cos(pitch/2), sin(pitch/2)
    cy, sy = cos(yaw/2), sin(yaw/2)
    return (sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy,
            cr*cp*sy - sr*sp*cy, cr*cp*cy + sr*sp*sy)
