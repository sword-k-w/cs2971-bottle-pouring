"""Synchronous structural interfaces. Each view is bound to one authorization epoch.

Backends must enforce ownership, phase, timeouts and single-use requests at dispatch.
Protocol conformance alone does not authorize a motion.
"""

from collections.abc import Callable, Collection
from typing import Protocol, runtime_checkable

from .base_velocity import VelocityBase, VelocityGuard
from .feedback import (
    ArmState,
    BaseState,
    GripperState,
    HeadState,
    LiftState,
    Observation,
    RobotFeedback,
)
from .results import ExecutionResult, StopResult, TrajectoryResult, ValidationResult
from .trajectory import Trajectory
from .types import ActionContext, Arm, JointPositions, Mode, MotionState, SessionPhase, Vector3


class ArmReader(Protocol):
    def get_state(self, arm: Arm) -> ArmState: ...


class ArmControl(ArmReader, Protocol):
    def move_joints(
        self, arm: Arm, target: JointPositions, *, speed_rad_s: float, context: ActionContext,
        monitor: Callable[[RobotFeedback], None],
    ) -> ExecutionResult[ArmState]:
        """Run one speed-controlled target. Monitor feedback until measured arrival."""
        ...

    def validate_trajectory(
        self, trajectory: Trajectory, *, context: ActionContext,
    ) -> ValidationResult:
        """Check without moving, reserving the arm or consuming the request."""
        ...

    def execute_trajectory(
        self, trajectory: Trajectory, *, context: ActionContext,
    ) -> TrajectoryResult:
        """Recheck at dispatch and consume the request even if rejected."""
        ...


class GripperReader(Protocol):
    def get_state(self, arm: Arm) -> GripperState: ...


class GripperControl(GripperReader, Protocol):
    def open(
        self, arm: Arm, opening_rad: float, *, context: ActionContext,
    ) -> ExecutionResult[GripperState]: ...

    def close(self, arm: Arm, *, context: ActionContext) -> ExecutionResult[GripperState]: ...


class LiftReader(Protocol):
    def get_state(self) -> LiftState: ...


class LiftControl(LiftReader, Protocol):
    def move_to(self, height_m: float, *, context: ActionContext) -> ExecutionResult[LiftState]: ...


class BaseReader(Protocol):
    def get_state(self) -> BaseState: ...


@runtime_checkable
class VelocityControl(Protocol):
    """Optional X1 capability. The runtime owns authorization and the stop path."""

    def follow_velocity(
        self, *, context: ActionContext, validate: Callable[[RobotFeedback], None],
        follow: Callable[[VelocityBase, VelocityGuard], None],
    ) -> ExecutionResult[BaseState]: ...


class BaseControl(BaseReader, Protocol):
    def follow_route(
        self, points: tuple[Vector3, ...], *, context: ActionContext,
        arrived: Callable[[RobotFeedback], bool],
    ) -> ExecutionResult[BaseState]:
        """Follow (x_m, y_m, yaw_rad) in the starting base frame. Check feedback until arrival."""
        ...

    def move(self, distance_m: float, *, context: ActionContext) -> ExecutionResult[BaseState]:
        """Travel along the initial forward axis, positive forward."""
        ...

    def rotate(self, angle_rad: float, *, context: ActionContext) -> ExecutionResult[BaseState]:
        """Relative rotation about the chassis +Z axis."""
        ...

    def stop(self) -> StopResult:
        """Stop the base only, with scope='base'."""
        ...


class HeadReader(Protocol):
    def get_state(self) -> HeadState: ...


class HeadControl(HeadReader, Protocol):
    def move_to(
        self, *, yaw_rad: float, pitch_rad: float, context: ActionContext,
    ) -> ExecutionResult[HeadState]: ...


class RobotView(Protocol):
    """Read-only device access and a session stop request, including during pause."""

    @property
    def session_id(self) -> str: ...

    @property
    def mode(self) -> Mode: ...

    @property
    def phase(self) -> SessionPhase: ...

    @property
    def handoff_id(self) -> str | None: ...

    @property
    def observation_id(self) -> str | None: ...

    def confirms_observation(self, observation_id: str) -> bool:
        """True only for the latest capture made under this active grant."""
        ...

    @property
    def arm(self) -> ArmReader: ...

    @property
    def gripper(self) -> GripperReader: ...

    @property
    def lift(self) -> LiftReader: ...

    @property
    def base(self) -> BaseReader: ...

    @property
    def head(self) -> HeadReader: ...

    def get_state(self, *, timeout_s: float) -> RobotFeedback:
        """Sample feedback without capturing images or publishing an observation."""
        ...

    def get_observation(
        self, *, required: Collection[str], optional: Collection[str] = (), timeout_s: float,
    ) -> Observation:
        """Publish one coherent capture within a single timeout or raise RobotError."""
        ...

    def stop(self) -> None:
        """Request a session stop. Raise StopUnconfirmed if confirmation fails."""
        ...


class ArmRobot(RobotView, Protocol):
    """During pouring only the bound arm can move. Other devices remain read-only."""

    @property
    def arm(self) -> ArmControl: ...

    def create_action_context(
        self, *, observation_id: str, timeout_s: float, capture_seq: int | None = None,
    ) -> ActionContext:
        """Bind to the current capture before planning. Repeated IDs require capture_seq."""
        ...


class Robot(ArmRobot, Protocol):
    """Device capabilities for grasp and reset, subject to backend authorization."""

    @property
    def gripper(self) -> GripperControl: ...

    @property
    def lift(self) -> LiftControl: ...

    @property
    def base(self) -> BaseControl: ...

    @property
    def head(self) -> HeadControl: ...


class RobotRuntime(Protocol):
    """Management surface for the session owner and supervisor only."""

    @property
    def motion_state(self) -> MotionState: ...

    def stop(self, *, reason: str) -> StopResult:
        """Revoke motion authority and collect whole-robot stop evidence independently."""
        ...


class StagedRuntime(RobotRuntime, Protocol):
    """Session owner only. Each transition revokes the previous device view."""

    @property
    def session_id(self) -> str: ...

    @property
    def mode(self) -> Mode: ...

    @property
    def phase(self) -> SessionPhase: ...

    @property
    def handoff_id(self) -> str | None: ...

    def grasp(self) -> Robot: ...

    def handoff(self, *, arm: Arm, handoff_id: str, observation_id: str) -> ArmRobot: ...

    def pause(self) -> RobotView: ...

    def resume(self) -> ArmRobot: ...

    def reset(self) -> Robot: ...

    def finish(self) -> None: ...
