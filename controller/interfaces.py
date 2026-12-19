"""Synchronous skill boundaries. Implementations need not inherit these protocols."""

from typing import Any, Protocol, TypedDict, runtime_checkable

from .models import ModelProvider as ModelProvider
from .types import (
    Color,
    GraspResult,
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
    # TODO(李文桢) 在归位模块注入原 PourReady 和 reset 阶段的 Robot。
    # 复核最新位姿、夹持与放置条件，执行归位并核验最终反馈。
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
    # TODO(李文桢) 通过 Robot.get_observation() 取得 hold 后的新帧，沿用其编号组装 HoldReport。
    # 公共执行模块已发布该帧。交接后停止提交抓取指令，保留原会话。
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

    # TODO(张恩同) 在倾倒模块注入 ArmRobot 与 PourReady，完成对准、瓶口补偿和轨迹规划。
    # 将瓶身绝对倾角转换为持瓶臂轨迹，依据实测反馈报告姿态，每轮只回正一次。
    def tilt_to(self, angle_deg: float, speed_deg_s: float) -> MotionResult:
        """Absolute inclination from upright toward the cylinder, in degrees."""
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
