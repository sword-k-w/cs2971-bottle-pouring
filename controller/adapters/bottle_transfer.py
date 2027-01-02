"""Keep the original tray position between grasp and reset in one task."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from grab_and_move import HeldBottle
from grab_and_move.pick_gpt import POSITION_SIDES
from robot.interfaces import Robot

from ..interfaces import GraspBackend, GraspController, ResetController, RobotSession
from ..types import Color, GraspResult, PourReady, Task
from ..validation import validate_binding
from .grasp import GraspAdapter
from .stage import StageSession


class BottleGraspBackend(GraspBackend, Protocol):
    @property
    def held(self) -> HeldBottle | None:
        """The result of pick_bottle for this grasp, independent of the hold report."""
        ...


@dataclass
class BottleTransfer:
    """Create once per task. Only immutable data survives the change of device grants."""

    make_backend: Callable[[Robot], BottleGraspBackend]
    make_reset: Callable[[Robot, PourReady, HeldBottle], ResetController]
    _record: tuple[PourReady, HeldBottle] | None = field(default=None, init=False)

    def grasp_factory(self, devices: Robot) -> GraspController:
        self._record = None
        return _Grasp(self.make_backend(devices), self)

    def reset_factory(self, devices: Robot, ready: PourReady) -> ResetController:
        validate_binding(StageSession(devices), ready, "reset")
        if self._record is None or self._record[0] != ready:
            raise ValueError("missing_original_slot")
        _, held = self._record
        self._record = None
        return self.make_reset(devices, ready, held)


@dataclass
class _Grasp:
    backend: BottleGraspBackend
    transfer: BottleTransfer

    def run(self, task: Task, robot: RobotSession) -> GraspResult:
        result = GraspAdapter(self.backend).run(task, robot)
        ready = result.ready
        if ready is None:
            return result
        held = self.backend.held
        if held is None:
            return GraspResult(False, error="missing_original_slot")
        try:
            validate_pick(held, ready.robot.session_id, ready.bottle.color)
        except ValueError as exc:
            return GraspResult(False, error=str(exc))
        if held.arm != ready.arm:
            return GraspResult(False, error="held_bottle_mismatch")
        self.transfer._record = (ready, held)
        return result


def validate_pick(held: HeldBottle, session_id: str, color: Color) -> str:
    """Reject a conflicting pick before transporting it and again at handoff."""
    detection = held.initial_detection
    if detection is None:
        raise ValueError("missing_original_slot")
    if (held.session_id != session_id or held.arm != detection.side
            or held.color != color or detection.target_color != color):
        raise ValueError("held_bottle_mismatch")
    if not detection.position:
        raise ValueError("missing_original_slot")
    if detection.position not in POSITION_SIDES or POSITION_SIDES[detection.position] != detection.side:
        raise ValueError("original_slot_mismatch")
    return detection.position
