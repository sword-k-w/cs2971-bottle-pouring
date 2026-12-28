"""Synchronous skill boundaries. Implementations need not inherit these protocols."""

from typing import Any, Protocol, TypedDict, runtime_checkable

from .models import ModelProvider as ModelProvider
from .types import (
    Color,
    GraspResult,
    J6Preparation,
    Mode,
    MotionResult,
    PourReady,
    PourResult,
    PourState,
    ResetResult,
    SessionPhase,
    Task,
    Vector3,
    VolumeReading,
)


@runtime_checkable
class RobotSession(Protocol):
    """Shared session identity and stop request. Adapters own the SDK/JSON details."""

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

    def publish_observation(
        self, observation_id: str, *, phase: SessionPhase, handoff_id: str | None,
    ) -> None:
        """Confirm the latest frame in a staged session. Legacy examples publish it here."""
        ...

    def stop(self) -> None:
        """Revoke the handoff and request a stop without releasing the grasp."""
        ...


@runtime_checkable
class TaskSession(RobotSession, Protocol):
    """Only the task controller transfers command authority between skills."""

    def transfer(self, ready: PourReady, phase: SessionPhase) -> None:
        """Accept a verified hold or transition the same hold to the next phase."""
        ...


class ResetController(Protocol):
    # 归位工厂注入原 PourReady 和 reset 阶段的 Robot，参见 exp/staged/cycle.py。
    # 复核最新位姿、夹持与放置条件，执行归位并核验最终反馈。
    def run(self, robot: RobotSession) -> ResetResult:
        """Finish the task in the existing session after the upright hold is verified."""
        ...


class GraspController(Protocol):
    def run(self, task: Task, robot: RobotSession) -> GraspResult:
        """Select, grasp, transfer, hold and verify the next observation."""
        ...


class _PreparationMeasurement(TypedDict, total=False):
    preparation: J6Preparation


class HoldMeasurements(_PreparationMeasurement):
    """Verified measurements for the post-hold observation, in chassis_base_link."""

    observation_id: str
    bottle_color: Color
    mouth_xyz_m: list[float] | Vector3
    rim_xyz_m: list[float] | Vector3
    outer_radius_m: float
    grip_verified: bool
    upright: bool


class HoldReport(TypedDict):
    """The hold request identifiers and the following ready event's request.json."""

    session_id: str
    hold_request_id: str
    hold_observation_id: str
    request: dict[str, Any]
    measurements: HoldMeasurements


class GraspFailure(TypedDict):
    error: str


class GraspBackend(Protocol):
    # 分阶段实现见 exp/staged/cycle.py。复用抓取会话，按 docs/interfaces.md
    # 约定用 hold 后的新观测生成 HoldReport，交接后停止提交抓取指令。
    def grasp_and_transfer(self, color: Color, robot: RobotSession) -> HoldReport | GraspFailure:
        """Keep the existing session open and publish the latest observation before returning."""
        ...


class HoldMonitor(Protocol):
    """Read current hold feedback for one handoff without requesting motion."""

    @property
    def ready(self) -> PourReady: ...

    def get_state(self) -> PourState: ...


class PourExecutor(HoldMonitor, Protocol):
    """Bound to one handoff and its existing robot session."""

    def tilt_to(self, angle_deg: float, speed_deg_s: float) -> MotionResult:
        """Target from the reference in degrees, toward the cylinder.

        The X1 trip policy uses J6 displacement from the coarse pose. General
        bottle-tilt executors use inclination from vertical.
        """
        ...

    def return_upright(self) -> MotionResult:
        """Return to the verified reference and check the measured state."""
        ...

    def stop(self) -> None:
        """Request a stop. This does not imply a return to upright."""
        ...


class VolumeReader(Protocol):
    def read(self) -> VolumeReading:
        """Read a new sample, mapping transport failures to status 'error'."""
        ...


class PourStopError(RuntimeError):
    """A failed pour whose immediate stop request also failed."""

    def __init__(self, result: PourResult, stop_error: Exception) -> None:
        if result.success or result.issue is not None:
            raise ValueError("Expected a terminal pour failure")
        super().__init__(result.error)
        self.result = result
        self.stop_error = stop_error


class PourController(Protocol):
    # TODO(张恩同) 实现分次倾倒、静置、有限补读和结果分类，分别判断停止加液与液量达标。
    def run(
        self, task: Task, ready: PourReady, executor: PourExecutor, reader: VolumeReader
    ) -> PourResult:
        """Own the complete tilt, return, settle, read and decide loop."""
        ...


@runtime_checkable
class ResumablePour(PourController, Protocol):
    # TODO(张恩同) 接入实验暂停恢复时使用新绑定的执行器，先补读并保留 previous.attempts。
    def resume_from_hold(
        self, task: Task, ready: PourReady, executor: PourExecutor, reader: VolumeReader,
        previous: PourResult,
    ) -> PourResult:
        """Read again before any motion and keep the original attempt count."""
        ...
