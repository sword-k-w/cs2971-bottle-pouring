"""Robot adapters for the first pouring prototype."""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass

from .controller import PourProfile


JOINT_LOWER = (-2.792, 0.0, -3.14, -1.57, -1.4, -1.745)
JOINT_UPPER = (2.792, 3.44, 0.0, 1.57, 1.4, 1.745)
MAX_JOINT_STEP_DEG = 20.0
DEFAULT_TRAJECTORY_HZ = 20.0
DEFAULT_MAX_COMMAND_STEP_DEG = 2.0
DEFAULT_X2ROBOT_SERVER = "192.168.31.124:50051"


def normalize_server(server: str) -> str:
    """Validate a remote X2Robot endpoint and return ``host:port``."""
    value = server.strip()
    if value.startswith("x2://"):
        value = value[5:]
    match = re.fullmatch(r"([^:/\s]+):(\d{1,5})", value)
    if not match:
        raise ValueError("server must use host:port, for example 192.168.31.124:50051")
    port = int(match.group(2))
    if not 1 <= port <= 65535:
        raise ValueError("server port must be in 1..65535")
    return value


class SimulatedRobotPourer:
    """Safe adapter used by default; records commands without moving hardware."""

    def __init__(self, log=print) -> None:
        self.log = log
        self.pulses: list[PourProfile] = []

    def pour_pulse(self, profile: PourProfile) -> None:
        self.pulses.append(profile)
        self.log(
            f"[simulate] tilt {profile.angle_deg:.1f} deg, "
            f"hold {profile.hold_s:.2f} s"
        )

    def return_upright(self) -> None:
        self.log("[simulate] return upright")

    def hold(self) -> None:
        self.log("[simulate] hold")

    def clear_action_queue(self) -> None:
        self.log("[simulate] clear action queue")

    def apply_alignment_correction(self, x_mm: float, y_mm: float) -> None:
        self.log(f"[simulate] alignment correction x={x_mm:.1f} mm, y={y_mm:.1f} mm")


@dataclass(frozen=True)
class X2JointConfig:
    arm: str = "left"
    joint_index: int = 5
    direction: int = 1
    align_x_joint_index: int | None = None
    align_y_joint_index: int | None = None
    align_x_deg_per_mm: float | None = None
    align_y_deg_per_mm: float | None = None

    def __post_init__(self) -> None:
        if self.arm not in {"left", "right"}:
            raise ValueError("arm must be 'left' or 'right'")
        if not 0 <= self.joint_index < 6:
            raise ValueError("joint_index must be in 0..5")
        if self.direction not in {-1, 1}:
            raise ValueError("direction must be -1 or 1")
        for value in (self.align_x_joint_index, self.align_y_joint_index):
            if value is not None and not 0 <= value < 6:
                raise ValueError("alignment joint indices must be in 0..5")
        pairs = (
            (self.align_x_joint_index, self.align_x_deg_per_mm),
            (self.align_y_joint_index, self.align_y_deg_per_mm),
        )
        for joint_index, gain in pairs:
            if (joint_index is None) != (gain is None):
                raise ValueError("each alignment axis requires both joint index and gain")
            if gain is not None and (not math.isfinite(gain) or gain == 0):
                raise ValueError("alignment gains must be finite and non-zero")


class X2JointPourer:
    """Joint-position prototype for X2Robot.

    The pose at construction time becomes the upright pose. The configured
    joint is moved to an absolute offset for each pulse, then restored. This is
    deliberately conservative and must be validated with an empty bottle first.
    """

    def __init__(
        self,
        robot,
        config: X2JointConfig,
        *,
        log=print,
        trajectory_hz: float = DEFAULT_TRAJECTORY_HZ,
        max_command_step_deg: float = DEFAULT_MAX_COMMAND_STEP_DEG,
        return_motion_s: float = 1.5,
        clock=time.monotonic,
        sleep=time.sleep,
    ) -> None:
        from x2robot.sdk import JointPositions

        if not math.isfinite(trajectory_hz) or trajectory_hz <= 0:
            raise ValueError("trajectory_hz must be finite and positive")
        if (
            not math.isfinite(max_command_step_deg)
            or max_command_step_deg <= 0
            or max_command_step_deg > MAX_JOINT_STEP_DEG
        ):
            raise ValueError(
                f"max_command_step_deg must be in (0, {MAX_JOINT_STEP_DEG}]"
            )
        if not math.isfinite(return_motion_s) or return_motion_s <= 0:
            raise ValueError("return_motion_s must be finite and positive")
        self._JointPositions = JointPositions
        self.robot = robot
        self.config = config
        self.log = log
        self.trajectory_hz = trajectory_hz
        self.max_command_step_deg = max_command_step_deg
        self.return_motion_s = return_motion_s
        self._clock = clock
        self._sleep = sleep
        self.arm = robot.left_arm if config.arm == "left" else robot.right_arm
        self.upright = tuple(self._read_joint_positions("read initial upright pose"))
        self.log(f"recorded {config.arm} arm upright joints: {self.upright}")

    def pour_pulse(self, profile: PourProfile) -> None:
        idx = self.config.joint_index
        measured = self._read_joint_positions("read joints before tilt")
        start = measured[idx]
        target_value = self.upright[idx] + self.config.direction * math.radians(
            profile.angle_deg
        )
        target_value = max(JOINT_LOWER[idx], min(JOINT_UPPER[idx], target_value))
        self._move_joint_in_steps(
            start,
            target_value,
            profile.motion_s,
            label=f"pour joint {idx + 1}",
            initial_positions=measured,
        )
        self._sleep(profile.hold_s)

    def return_upright(self) -> None:
        idx = self.config.joint_index
        measured = self._read_joint_positions("read joints before return")
        current = measured[idx]
        self._move_joint_in_steps(
            current,
            self.upright[idx],
            self.return_motion_s,
            label="return upright",
            initial_positions=measured,
        )

    def _move_joint_in_steps(
        self,
        start: float,
        target: float,
        duration_s: float,
        *,
        label: str,
        initial_positions: list[float] | tuple[float, ...] | None = None,
    ) -> None:
        delta = target - start
        if not math.isfinite(duration_s) or duration_s <= 0:
            raise ValueError("trajectory duration must be finite and positive")
        step_limit = math.radians(self.max_command_step_deg)
        count = max(
            1,
            math.ceil(duration_s * self.trajectory_hz),
            math.ceil(abs(delta) / (step_limit * 0.8)),
        )
        if initial_positions is None:
            initial_positions = self._read_joint_positions(f"{label}: read feedback")
        if len(initial_positions) != 6:
            raise RuntimeError(f"{label}: expected 6 measured joints")
        started = self._clock()
        for step in range(1, count + 1):
            fraction = self._trapezoid_fraction(step / count)
            value = start + delta * fraction
            target_joints = list(initial_positions)
            target_joints[self.config.joint_index] = value
            self.log(
                f"{label} step {step}/{count}: "
                f"joint {self.config.joint_index + 1}={value:.4f} rad"
            )
            try:
                result = self.arm.set_joint_positions(
                    self._JointPositions(positions=target_joints)
                )
            except Exception as exc:
                raise RuntimeError(
                    f"{label} RPC disconnected at step {step}/{count}; "
                    f"motion state is unknown, do not retry automatically: {exc}"
                ) from exc
            if not result.is_success:
                raise RuntimeError(
                    f"{label} command failed at step {step}/{count}: "
                    f"{result.error_message}"
                )
            deadline = started + duration_s * step / count
            remaining = deadline - self._clock()
            if remaining > 0:
                self._sleep(remaining)

    def _read_joint_positions(self, context: str) -> list[float]:
        try:
            positions = [float(value) for value in self.arm.get_joint_states().position]
        except Exception as exc:
            raise RuntimeError(
                f"{context}: joint feedback RPC failed; motion state is unknown: {exc}"
            ) from exc
        if len(positions) != 6 or not all(math.isfinite(value) for value in positions):
            raise RuntimeError(f"{context}: invalid six-joint feedback")
        return positions

    @staticmethod
    def _trapezoid_fraction(progress: float, *, ramp_fraction: float = 0.2) -> float:
        """Distance fraction for a symmetric ramp-up / constant / ramp-down profile."""
        if not 0.0 <= progress <= 1.0:
            raise ValueError("trajectory progress must be in 0..1")
        if not 0.0 < ramp_fraction < 0.5:
            raise ValueError("ramp_fraction must be in 0..0.5")
        peak_velocity = 1.0 / (1.0 - ramp_fraction)
        if progress < ramp_fraction:
            return 0.5 * peak_velocity * progress * progress / ramp_fraction
        if progress <= 1.0 - ramp_fraction:
            return (
                0.5 * peak_velocity * ramp_fraction
                + peak_velocity * (progress - ramp_fraction)
            )
        remaining = 1.0 - progress
        return 1.0 - 0.5 * peak_velocity * remaining * remaining / ramp_fraction

    def hold(self) -> None:
        current = self._read_joint_positions("read joints before hold")
        self.arm.set_joint_positions(self._JointPositions(positions=current))

    def clear_action_queue(self) -> None:
        # Joint-position commands are issued synchronously in this prototype.
        # Keep this method for compatibility with a future queued executor.
        return None

    def apply_alignment_correction(self, x_mm: float, y_mm: float) -> None:
        axes = (
            (x_mm, self.config.align_x_joint_index, self.config.align_x_deg_per_mm),
            (y_mm, self.config.align_y_joint_index, self.config.align_y_deg_per_mm),
        )
        if any(joint_index is None for _, joint_index, _ in axes):
            raise RuntimeError(
                "real flow alignment requires calibrated X/Y joint indices and deg/mm gains"
            )
        for correction_mm, joint_index, gain in axes:
            assert joint_index is not None and gain is not None
            updated = list(self.upright)
            updated[joint_index] += math.radians(correction_mm * gain)
            updated[joint_index] = max(
                JOINT_LOWER[joint_index], min(JOINT_UPPER[joint_index], updated[joint_index])
            )
            self.upright = tuple(updated)
        self.log(f"updated reference pose by x={x_mm:.1f} mm, y={y_mm:.1f} mm")
        self.return_upright()

    def update_upright_reference(self) -> None:
        """Record the current measured pose after an externally controlled adjustment."""
        measured = tuple(self._read_joint_positions("read upright reference"))
        if len(measured) != 6 or not all(math.isfinite(value) for value in measured):
            raise RuntimeError("invalid measured joints for upright reference")
        if any(value < lower or value > upper for value, lower, upper in zip(
            measured, JOINT_LOWER, JOINT_UPPER, strict=True
        )):
            raise RuntimeError("measured upright reference exceeds joint limits")
        self.upright = measured
        self.log(f"updated measured {self.config.arm} arm upright joints: {self.upright}")


def connect_x2robot(server: str, *, enable_control: bool = True):
    """Connect to a local or remote X2Robot SDK 1.1.x server.

    Read-only diagnostics should pass ``enable_control=False`` so the robot's
    work and manipulator modes are not changed.
    """
    from x2robot import connect
    from x2robot.sdk import (
        ManipulatorControlMode,
        ManipulatorControlModeParam,
        RobotModeParam,
        RobotWorkMode,
    )

    endpoint = normalize_server(server)
    robot = connect(f"x2://{endpoint}")
    if not enable_control:
        return robot
    mode_result = robot.system.set_work_mode(
        RobotModeParam(mode=RobotWorkMode.SDK)
    )
    if not mode_result.is_success:
        raise RuntimeError(f"failed to enter SDK mode: {mode_result.error_message}")
    control_result = robot.robot_control.set_manipulator_control_mode(
        ManipulatorControlModeParam(
            mode=ManipulatorControlMode.MANIPULATOR_JOINT_POSITIONS
        )
    )
    if not control_result.is_success:
        raise RuntimeError(
            "failed to enter joint-position mode: "
            f"{control_result.error_message}"
        )
    return robot


def describe_x2robot(robot) -> dict[str, object]:
    """Collect connection diagnostics without requiring every optional RPC."""
    details: dict[str, object] = {"model": robot.get_robot_model()}
    try:
        status = robot.get_robot_status()
        details["battery_percent"] = getattr(status, "battery_level", None)
        details["charging"] = getattr(status, "is_charging", None)
    except Exception as exc:  # SDK/firmware combinations expose different fields.
        details["status_error"] = str(exc)
    try:
        details["static_info"] = robot.system.get_static_info()
    except Exception as exc:
        details["static_info_error"] = str(exc)
    return details
