"""Bind grab_and_move's pour-pose client to an existing live stage."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from grab_and_move.pour_console import JointJobConflict, PourConsole
from robot.errors import ConsoleJointConflict, RobotError
from robot.interfaces import Robot
from robot.types import Arm, JointPositions
from robot.x1_console import X1ArmConsole


class RuntimeConsoleAdapter(PourConsole):
    """Keep PourConsole.ready/status checks and delegate ownership to X1Runtime."""

    def __init__(self, devices: Robot, *, timeout_s: float = 180.0) -> None:
        # No independent HTTP client, token or polling heartbeat.
        self._token = None
        self._arms = X1ArmConsole(devices, timeout_s=timeout_s)

    def _call(self, path: str, body: object = None) -> dict[str, Any]:
        if path != "status?page=arms" or body is not None:
            raise RobotError("unsupported_console_request")
        return self._arms.status()

    @contextmanager
    def control(self) -> Iterator[None]:
        with self._arms.control():
            yield

    def joints(self, side: Arm, target: JointPositions, speed: float) -> object:
        try:
            return self._arms.joints(side, target, speed)
        except ConsoleJointConflict as exc:
            raise JointJobConflict("控制台关节任务冲突 HTTP 409") from exc
