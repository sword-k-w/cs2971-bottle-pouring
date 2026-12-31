"""Live task assembly over one X1 connection.

``build_live_controller`` wires the public [X1Runtime](../../robot/x1_runtime.py)
into the same ``TaskController`` the mock assembly builds, so the controller
machinery (stages, validation, stop handling) is identical offline and live.

Business modules keep their own entries: the defaults remain the offline
examples, which reject live sessions explicitly. The live grasp, hold monitor
and reset modules plug in through the same factories; the pour executor runs
on the public ``ArmRobot`` interface with the measured-only site policy.

Usage::

    runtime, controller = build_live_controller(connection, ...)
    with runtime:  # connect, preflight, acquire; stop and release on exit
        result = controller.run(task, initial_volume_ml=0)
"""

from collections.abc import Callable, Iterable, Mapping
from math import degrees
from time import monotonic, sleep

from pouring.arm_executor import ArmRobotPourExecutor
from pouring.integration import (
    AdaptivePourConfig,
    AdaptivePourController,
    ExecutorFlowAligner,
)
from robot.interfaces import ArmRobot, Robot, RobotView
from robot.supervision import SupervisionLimits, SupervisionPolicy
from robot.x1_backend import X1Connection
from robot.x1_offline import AdapterLimits, PinchPose
from robot.x1_runtime import InverseKinematics, X1Runtime, X1RuntimeConfig

from ..examples.robot_grasp import ExampleGrasp, mock_selection
from ..examples.robot_reset import ExampleReset
from ..examples.trajectory_executor import MockHoldMonitor
from ..examples.volume_example import DemoReader
from ..interfaces import (
    GraspController,
    HoldMonitor,
    PourController,
    PourExecutor,
    ResetController,
    VolumeReader,
)
from ..models import MockProvider
from ..state_machine import Operator, TaskAbort, TaskController, TaskLog
from ..types import PourReady, Scenario
from .grasp import GraspAdapter
from .runtime_session import RuntimeSession

# The live grasp module is the grasp owner's adapter; the defaults below stay
# the offline examples so a live session fails fast instead of pretending.
GraspFactory = Callable[[Robot], GraspController]
HoldFactory = Callable[[RobotView, PourReady], HoldMonitor]
ResetFactory = Callable[[Robot, PourReady], ResetController]
PourFactory = Callable[[AdaptivePourConfig, Callable[[str], None]], PourController]


def build_live_controller(
    connection: X1Connection, *, pinch_pose: PinchPose, ik: InverseKinematics,
    adapter_limits: AdapterLimits, supervision_limits: SupervisionLimits,
    policy: SupervisionPolicy, config: X1RuntimeConfig,
    records: Iterable[Mapping[str, object]] | None = None,
    reader: VolumeReader | None = None, settle_s: float = 0.0, manual_pour: bool = False,
    scenario: Scenario = "experiment", operator: Operator | None = None,
    log: TaskLog | None = None, model: MockProvider | None = None,
    aligner: ExecutorFlowAligner | None = None,
    sleep_fn: Callable[[float], None] = sleep,
    grasp_factory: GraspFactory | None = None,
    hold_factory: HoldFactory | None = None,
    reset_factory: ResetFactory | None = None,
    pour_factory: PourFactory | None = None,
    confirm_no_flow: Callable[[], bool] | None = None,
    max_attempts: int = AdaptivePourConfig.max_attempts,
    clock: Callable[[], float] = monotonic,
) -> tuple[X1Runtime, TaskController]:
    """Return the runtime and controller. The caller owns the runtime context."""
    log = log or TaskLog()
    if records is not None:
        if reader is not None:
            raise ValueError("Choose either records or a volume reader")
        reader = DemoReader(records)
    if reader is None and not manual_pour:
        raise ValueError("Missing volume reader or records")
    provider = model or MockProvider([mock_selection])
    runtime = X1Runtime(
        connection, pinch_pose=pinch_pose, ik=ik, adapter_limits=adapter_limits,
        supervision_limits=supervision_limits, policy=policy, config=config, clock=clock,
    )

    def hand_over(devices: ArmRobot, ready: PourReady) -> None:
        from robot.x1_route import manual_pour_control

        pose = ready.preparation
        if pose is None:
            raise ValueError("missing_j6_preparation")
        with manual_pour_control(devices):
            log.progress(f"manual_pour_released 已释放控制权，持瓶侧 {ready.arm}，"
                         f"粗调 J6 起点 {degrees(pose.joints_rad[5]):.2f}°")
            print("请在网页接管并手动试倒。确认停流、持瓶臂回到粗调起点并停稳后，释放网页控制权。")
            try:
                answer = input("输入 DONE 继续返程，ABORT 结束任务 > ").strip()
            except EOFError:
                answer = ""
            if answer != "DONE":
                raise TaskAbort("已取消手动试倒，不会返程或松爪，请现场接管处理")
            log.progress("manual_pour_done")

    def pour_executor(devices: ArmRobot, ready: PourReady) -> PourExecutor:
        if manual_pour:
            from .vision import J6Hold

            if ready.preparation is None or not policy.measured_only:
                raise ValueError("manual_pour_requires_visual_handoff")
            return J6Hold(devices, ready)
        if ready.preparation is not None:
            from .approach import ApproachPour
            from .vision import J6Hold

            if not policy.measured_only or not isinstance(pour, ApproachPour):
                raise ValueError("j6_approach_required")
            return J6Hold(devices, ready, pour.reference)
        return ArmRobotPourExecutor(devices, ready, measured_only=policy.measured_only)

    pour_config = AdaptivePourConfig(settle_s=settle_s, max_attempts=max_attempts, retry_read_errors=False)
    pour: PourController | None
    if manual_pour:
        pour = None
    elif pour_factory is not None:
        if aligner is not None:
            raise ValueError("Choose either a pour factory or a flow aligner")
        pour = pour_factory(pour_config, log.progress)
        if not callable(getattr(pour, "run", None)):
            raise TypeError("Invalid pour controller")
    else:
        pour = AdaptivePourController(pour_config, aligner=aligner, sleep_fn=sleep_fn, progress=log.progress)
    controller = TaskController(
        robot=RuntimeSession(runtime, measured_only=policy.measured_only),
        grasp_factory=grasp_factory or (lambda devices: GraspAdapter(
            ExampleGrasp(devices, provider, progress=log.progress))),
        executor_factory=pour_executor,
        hold_factory=hold_factory or MockHoldMonitor,
        reset_factory=reset_factory or ExampleReset,
        pour=pour, reader=reader, log=log, scenario=scenario, operator=operator,
        confirm_no_flow=confirm_no_flow, manual_pour=hand_over if manual_pour else None,
    )
    return runtime, controller
