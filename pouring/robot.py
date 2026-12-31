"""Robot adapters for the first pouring prototype."""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from robot.j6_limits import J6_RETURN_TOL_DEG, warn_pulse_drift, within_j6_return

from .controller import PourProfile

if TYPE_CHECKING:
    from .pulse import VolumePulse

JOINT_LOWER = (-2.792, 0.0, -3.14, -1.57, -1.4, -1.745)
JOINT_UPPER = (2.792, 3.44, 0.0, 1.57, 1.4, 1.745)
MAX_JOINT_STEP_DEG = 20.0
DEFAULT_TRAJECTORY_HZ = 20.0
DEFAULT_MAX_COMMAND_STEP_DEG = 2.0
X2_RPC_TIMEOUT_S = 5.0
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


def pour_direction(arm: str, joint_index: int, direction: int | None) -> int:
    """Mirror the inward J6 rotation unless an explicit direction was requested."""
    if direction is not None:
        return direction
    return -1 if arm == "right" and joint_index == 5 else 1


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
        self.upright = self._measured_joints()
        self.pulse_returned = False
        self.log(f"recorded {config.arm} arm upright joints: {self.upright}")

    @staticmethod
    def _check_joints(joints) -> None:
        if (len(joints) != 6 or any(
            not lower <= value <= upper
            for value, lower, upper in zip(joints, JOINT_LOWER, JOINT_UPPER, strict=True)
        )):
            raise ValueError("invalid or out-of-range arm joints")

    def _measured_joints(self) -> tuple[float, ...]:
        try:
            sample = self.arm.get_joint_states(timeout=X2_RPC_TIMEOUT_S)
        except Exception as exc:
            raise RuntimeError(f"joint feedback failed; motion state is unknown: {exc}") from exc
        measured = tuple(float(v) for v in sample.position)
        self._check_joints(measured)
        return measured

    def _command(self, target) -> None:
        self._check_joints(target)
        result = self.arm.set_joint_positions(
            self._JointPositions(positions=list(target)), timeout=X2_RPC_TIMEOUT_S,
        )
        if result is False or getattr(result, "is_success", True) is False:
            raise RuntimeError(f"joint_command_rejected: {getattr(result, 'error_message', '')}")

    def _move(self, target, motion_s: float, hold_s: float = 0.0, *,
              pulse: VolumePulse | None = None) -> tuple[float, ...]:
        self._check_joints(target)
        outbound = pulse is not None and target[5] != self.upright[5]
        previously_returned = self.pulse_returned
        self.pulse_returned = False
        if pulse is None:
            self._move_joint_in_steps(target, motion_s)
        else:
            if self.config.joint_index != 5:
                raise ValueError("expected_j6_pulse")
            start = self._measured_joints()
            self._verify_joints(self.upright, start, defer_j6=not outbound, pulse=True,
                                stage="before_tilt" if outbound else "before_return",
                                pulse_home=previously_returned and outbound)
            # Read at reversal as well as at the end of each trajectory.
            # Do not block the interpolator with additional feedback RPCs.
            displacement = self.config.direction * math.degrees(start[5] - self.upright[5])
            if outbound:
                pulse.start_deg = displacement
            pulse.observe(displacement)
            self._move_joint_in_steps(target, motion_s, start=start)
        # Standalone pulses include the feedback round trip in their hold.
        deadline = self._clock() + hold_s
        measured = self._measured_joints()
        stage = "after_tilt" if outbound else "after_return" if pulse is not None else "after_move"
        self._verify_joints(target, measured, defer_j6=outbound, stage=stage, pulse=pulse is not None,
                            pulse_home=stage == "after_return")
        if pulse is not None:
            pulse.observe(self.config.direction * math.degrees(measured[5] - self.upright[5]))
            self.pulse_returned = not outbound
        if hold_s:
            remaining = deadline - self._clock()
            if remaining > 0:
                self._sleep(remaining)
        return measured

    @staticmethod
    def _verify_joints(target, measured, *, defer_j6: bool, stage: str, pulse_home: bool = False,
                       pulse: bool = False) -> None:
        if pulse:
            warn_pulse_drift(tuple(map(math.degrees, measured)), tuple(map(math.degrees, target)), stage=stage)
        count = 5 if defer_j6 else 6
        failures = []
        for i in range(5 if pulse else 0, count):
            error = math.degrees(measured[i] - target[i])
            returning = i == 5 and pulse_home
            allowed = within_j6_return(error) if returning else abs(error) <= .5
            if allowed:
                continue
            tolerance = J6_RETURN_TOL_DEG if returning else .5
            failures.append(
                f"J{i+1} target={math.degrees(target[i]):.4f}° actual={math.degrees(measured[i]):.4f}° "
                f"error={error:+.4f}° tolerance={tolerance:g}°"
            )
        if failures:
            raise RuntimeError(f"joint_target_unverified stage={stage} " + ", ".join(failures))

    def pour_pulse(self, profile: PourProfile, *, pulse: VolumePulse | None = None) -> tuple[float, ...]:
        target = list(self.upright)
        idx = self.config.joint_index
        target[idx] += self.config.direction * math.radians(profile.angle_deg)
        self.log(f"pour target joint {idx + 1}: {target[idx]:.4f} rad")
        return self._move(target, profile.motion_s, profile.hold_s, pulse=pulse)

    def return_upright(self, *, pulse: VolumePulse | None = None) -> tuple[float, ...]:
        return self._move(self.upright, self.return_motion_s, pulse=pulse)

    def _move_joint_in_steps(self, target, duration_s: float, *, start=None) -> None:
        if not math.isfinite(duration_s) or duration_s <= 0:
            raise ValueError("trajectory duration must be finite and positive")
        if start is None:
            start = self._measured_joints()
        delta = [b - a for a, b in zip(start, target, strict=True)]
        # A 20% ramp at either end raises peak speed to 1.25 times average.
        count = max(
            1, math.ceil(duration_s * self.trajectory_hz),
            math.ceil(max(map(abs, delta)) / (math.radians(self.max_command_step_deg) * 0.8)),
        )
        started = self._clock()
        for step in range(1, count + 1):
            fraction = self._trapezoid_fraction(step / count)
            self._command([a + d * fraction for a, d in zip(start, delta, strict=True)])
            remaining = started + duration_s * step / count - self._clock()
            if remaining > 0:
                self._sleep(remaining)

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
        self._command(self._measured_joints())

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
        updated = list(self.upright)
        for correction_mm, joint_index, gain in axes:
            assert joint_index is not None and gain is not None
            updated[joint_index] += math.radians(correction_mm * gain)
        self._move(updated, 1.5)
        self.upright = tuple(updated)
        self.log(f"updated reference pose by x={x_mm:.1f} mm, y={y_mm:.1f} mm")

    def update_upright_reference(self, measured: tuple[float, ...]) -> None:
        """Record the joint sample verified by the handoff-bound executor."""
        self._check_joints(measured)
        self.upright = measured
        self.pulse_returned = False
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
