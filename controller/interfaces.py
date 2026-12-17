"""Synchronous skill boundaries. Implementations need not inherit these protocols."""

from typing import Any, Protocol, TypedDict, runtime_checkable

from .models import ModelProvider as ModelProvider
from .types import (
    Color, GraspResult, Mode, MotionResult, PourReady, PourResult, PourState, ResetResult,
    SessionPhase, Task, Vector3, VolumeReading,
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
        """Publish a new frame from the current phase and handoff only."""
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
    # TODO(李文桢) 在归位模块中复用抓取会话执行归位，核验动作反馈后返回 ResetResult。
    # TODO(李文桢) 仅在 reset 阶段接管原交接，确认回正后由执行层受控退出 hold。
    def run(self, robot: RobotSession) -> ResetResult:
        """Finish the task in the existing session after the upright hold is verified."""
        ...


class GraspController(Protocol):
    def run(self, task: Task, robot: RobotSession) -> GraspResult:
        """Select, grasp, transfer, hold and verify the next observation."""
        ...


class HoldMeasurements(TypedDict):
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
    # TODO(李文桢) 在抓取模块中实现此方法，复用原会话完成选瓶、抓取、转运和悬停。
    # 交接字段见 docs/interfaces.md「抓取后端接入」，保留此处的协议定义。
    # TODO(李文桢) 构造抓取后端时注入 ModelProvider，在规划循环中复用模型会话生成候选指令。
    # 多轮调用参考 controller/examples/grasp_model_example.py 的 propose() 和 run_demo()。
    # TODO(李文桢) 在 grasp 阶段发布观测，交接后保持执行通道可用，停止提交抓取指令。
    def grasp_and_transfer(self, color: Color, robot: RobotSession) -> HoldReport | GraspFailure:
        """Keep the existing session open and publish the latest observation before returning."""
        ...


class PourExecutor(Protocol):
    """Bound to one handoff and its existing robot session."""

    @property
    def ready(self) -> PourReady: ...

    # TODO(李文桢) 在执行层为持瓶臂提供受监督的倾倒、回正和状态查询，见 docs/execution-handoff.md。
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
