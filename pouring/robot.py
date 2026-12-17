"""Robot adapters for the first pouring prototype."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from .controller import PourProfile


JOINT_LOWER = (-2.792, 0.0, -3.14, -1.57, -1.4, -1.745)
JOINT_UPPER = (2.792, 3.44, 0.0, 1.57, 1.4, 1.745)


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


@dataclass(frozen=True)
class X2JointConfig:
    arm: str = "left"
    joint_index: int = 5
    direction: int = 1

    def __post_init__(self) -> None:
        if self.arm not in {"left", "right"}:
            raise ValueError("arm must be 'left' or 'right'")
        if not 0 <= self.joint_index < 6:
            raise ValueError("joint_index must be in 0..5")
        if self.direction not in {-1, 1}:
            raise ValueError("direction must be -1 or 1")


class X2JointPourer:
    """Joint-position prototype for X2Robot.

    The pose at construction time becomes the upright pose. The configured
    joint is moved to an absolute offset for each pulse, then restored. This is
    deliberately conservative and must be validated with an empty bottle first.
    """

    def __init__(self, robot, config: X2JointConfig, *, log=print) -> None:
        from x2robot.sdk import JointPositions

        self._JointPositions = JointPositions
        self.robot = robot
        self.config = config
        self.log = log
        self.arm = robot.left_arm if config.arm == "left" else robot.right_arm
        self.upright = tuple(float(v) for v in self.arm.get_joint_states().position)
        if len(self.upright) != 6:
            raise RuntimeError(f"expected 6 arm joints, got {len(self.upright)}")
        self.log(f"recorded {config.arm} arm upright joints: {self.upright}")

    def pour_pulse(self, profile: PourProfile) -> None:
        target = list(self.upright)
        idx = self.config.joint_index
        target[idx] += self.config.direction * math.radians(profile.angle_deg)
        target[idx] = max(JOINT_LOWER[idx], min(JOINT_UPPER[idx], target[idx]))
        self.log(f"pour target joint {idx + 1}: {target[idx]:.4f} rad")
        self.arm.set_joint_positions(self._JointPositions(positions=target))
        time.sleep(profile.motion_s + profile.hold_s)

    def return_upright(self) -> None:
        self.arm.set_joint_positions(self._JointPositions(positions=list(self.upright)))
        time.sleep(1.5)

    def hold(self) -> None:
        current = list(self.arm.get_joint_states().position)
        self.arm.set_joint_positions(self._JointPositions(positions=current))

    def clear_action_queue(self) -> None:
        # Joint-position commands are issued synchronously in this prototype.
        # Keep this method for compatibility with a future queued executor.
        return None


def connect_x2robot(server: str):
    from x2robot import connect
    from x2robot.sdk import (
        ManipulatorControlMode,
        ManipulatorControlModeParam,
        RobotModeParam,
        RobotWorkMode,
    )

    robot = connect(f"x2://{server}")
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
