"""Bind grab_and_move's movement and pour poses to an existing live stage."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from grab_and_move.pour_console import JointJobConflict, PourConsole
from robot.errors import ConsoleJointConflict, RobotError
from robot.interfaces import ArmRobot, Robot
from robot.types import Arm, JointPositions
from robot.x1_console import X1ArmConsole, X1J6Console


class _RuntimeConsole(PourConsole):
    """Keep PourConsole.ready/status checks and delegate ownership to X1Runtime."""

    _console: X1ArmConsole | X1J6Console

    def _call(self, path: str, body: object = None, *, timeout_s: float = 1.0) -> dict[str, Any]:
        if path not in ("status?page=arms", "status?page=lift-head") or body is not None:
            raise RobotError("unsupported_console_request")
        return self._console.status(lift=path == "status?page=lift-head", timeout_s=timeout_s)

    @contextmanager
    def control(self, *, motion: bool = True, lease_timeout_s: float | None = None) -> Iterator[None]:
        if not motion or lease_timeout_s is not None:
            raise RobotError("unsupported_console_lease_options")
        with self._console.control():
            yield

    def joints(self, side: Arm, target: JointPositions, speed: float) -> object:
        try:
            return self._console.joints(side, target, speed)
        except ConsoleJointConflict as exc:
            raise JointJobConflict("控制台关节任务冲突 HTTP 409") from exc


class RuntimeConsoleAdapter(_RuntimeConsole):
    """Arm, home and lift commands for grasp and reset."""

    _console: X1ArmConsole

    def __init__(self, devices: Robot, *, timeout_s: float = 180.0) -> None:
        # No independent HTTP client, token or polling heartbeat.
        self._token = None
        self._console = X1ArmConsole(devices, timeout_s=timeout_s)

    def lift(self, height_m: float) -> object:
        return self._console.lift(height_m)

    def joint_home(self, side: Arm) -> object:
        try:
            return self._console.joint_home(side)
        except ConsoleJointConflict as exc:
            raise JointJobConflict("控制台关节任务冲突 HTTP 409") from exc


class RuntimeJ6Adapter(_RuntimeConsole):
    """Borrow the holding-arm grant from the active pour stage."""

    _console: X1J6Console

    @property
    def holding_arm(self) -> Arm:
        return self._console.arm

    def __init__(self, devices: ArmRobot, *, timeout_s: float = 60.) -> None:
        self._token = None
        self._console = X1J6Console(devices, timeout_s=timeout_s)

    def lift(self, height_m: float) -> object:
        raise RobotError("wrong_device")

    def joint_home(self, side: Arm) -> object:
        raise RobotError("wrong_device")
