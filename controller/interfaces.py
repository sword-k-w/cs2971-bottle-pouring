"""Synchronous skill boundaries. Implementations need not inherit these protocols."""

from typing import Protocol, runtime_checkable

from .models import ModelProvider as ModelProvider
from .types import (
    GraspResult, Mode, MotionResult, PourReady, PourResult, PourState, ResetResult, Task,
    VolumeReading,
)


class RobotSession(Protocol):
    """Shared session identity and stop request. Adapters own the SDK/JSON details."""

    @property
    def session_id(self) -> str: ...

    @property
    def mode(self) -> Mode: ...

    def stop(self) -> None:
        """Request a stop without releasing the grasp."""
        ...


class TaskSession(RobotSession, Protocol):
    """The supervisor can also query the session's latest observation."""

    @property
    def observation_id(self) -> str | None: ...


class ResetController(Protocol):
    def run(self, robot: RobotSession) -> ResetResult:
        """Finish the task in the existing session after the upright hold is verified."""
        ...


class GraspController(Protocol):
    def run(self, task: Task, robot: RobotSession) -> GraspResult:
        """Select, grasp, transfer, hold and verify the next observation."""
        ...


class PourExecutor(Protocol):
    """Bound to one handoff and its existing robot session."""

    @property
    def ready(self) -> PourReady: ...

    def tilt_to(self, angle_deg: float, speed_deg_s: float) -> MotionResult:
        """Absolute inclination from upright toward the cylinder, in degrees."""
        ...

    def return_upright(self) -> MotionResult:
        """Return to the verified reference and check the measured state."""
        ...

    def get_state(self) -> PourState: ...

    def stop(self) -> None:
        """Request a stop. This does not imply a return to upright."""
        ...


class VolumeReader(Protocol):
    def read(self) -> VolumeReading:
        """Read a new sample, mapping transport failures to status 'error'."""
        ...


class PourController(Protocol):
    def run(
        self, task: Task, ready: PourReady, executor: PourExecutor, reader: VolumeReader
    ) -> PourResult:
        """Own the complete tilt, return, settle, read and decide loop."""
        ...


@runtime_checkable
class ResumablePour(PourController, Protocol):
    def resume_from_hold(
        self, task: Task, ready: PourReady, executor: PourExecutor, reader: VolumeReader,
        previous: PourResult,
    ) -> PourResult:
        """Read again before any motion and keep the original attempt count."""
        ...
