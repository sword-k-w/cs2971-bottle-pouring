"""Keep the original tray position between grasp and reset in one task."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from grab_and_move import HeldBottle
from grab_and_move.pick_gpt import POSITION_SIDES
from robot.interfaces import Robot

from ..interfaces import GraspBackend, GraspController, ResetController, RobotSession
from ..types import GraspResult, PourReady, Task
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
        if held is None or held.initial_detection is None:
            return GraspResult(False, error="missing_original_slot")
        detection = held.initial_detection
        if (held.session_id != ready.robot.session_id or held.arm != ready.arm or held.arm != "left"
                or held.color != ready.bottle.color or detection.target_color != held.color):
            return GraspResult(False, error="held_bottle_mismatch")
        if not detection.position:
            return GraspResult(False, error="missing_original_slot")
        if detection.position not in POSITION_SIDES or POSITION_SIDES[detection.position] != detection.side:
            return GraspResult(False, error="original_slot_mismatch")
        self.transfer._record = (ready, held)
        return result
