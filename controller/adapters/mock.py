"""Simulated robot actions with scripted readings or an injected volume reader."""

from collections.abc import Callable, Iterable, Mapping
from time import sleep

from pouring.arm_executor import ArmRobotPourExecutor
from pouring.integration import (
    AdaptivePourConfig,
    AdaptivePourController,
    ExecutorFlowAligner,
)
from robot.interfaces import ArmRobot
from robot.mock import MockRobot

from ..examples.pour_example import DemoPour
from ..examples.robot_grasp import ExampleGrasp, mock_selection
from ..examples.robot_reset import ExampleReset
from ..examples.trajectory_executor import MockHoldMonitor, TrajectoryExecutor
from ..examples.volume_example import DemoReader
from ..interfaces import PourController, PourExecutor, VolumeReader
from ..models import MockProvider
from ..state_machine import Operator, TaskController, TaskLog
from ..types import PourReady, Scenario
from .grasp import GraspAdapter
from .runtime_session import RuntimeSession


def build_mock_controller(
    records: Iterable[Mapping[str, object]] | None = None, *,
    reader: VolumeReader | None = None, settle_s: float = 0.0, scenario: Scenario = "experiment",
    operator: Operator | None = None, log: TaskLog | None = None,
    runtime: MockRobot | None = None, model: MockProvider | None = None,
) -> TaskController:
    """Keep the scripted two-pour demo for isolated controller tests."""
    log = log or TaskLog()
    return _assemble(
        records, reader=reader, scenario=scenario, operator=operator, log=log,
        runtime=runtime, model=model, pour=DemoPour(progress=log.progress, settle_s=settle_s),
        executor_factory=TrajectoryExecutor,
    )


def build_adaptive_controller(
    records: Iterable[Mapping[str, object]] | None = None, *,
    reader: VolumeReader | None = None, settle_s: float = 0.0, scenario: Scenario = "experiment",
    operator: Operator | None = None, log: TaskLog | None = None,
    runtime: MockRobot | None = None, model: MockProvider | None = None,
    max_attempts: int = AdaptivePourConfig.max_attempts,
    aligner: ExecutorFlowAligner | None = None, sleep_fn: Callable[[float], None] = sleep,
) -> TaskController:
    """Run the adaptive policy on staged mock devices with optional flow alignment."""
    log = log or TaskLog()
    # Reader errors go to the supervisor for abort or operator intervention.
    config = AdaptivePourConfig(settle_s=settle_s, max_attempts=max_attempts, retry_read_errors=False)
    return _assemble(
        records, reader=reader, scenario=scenario, operator=operator, log=log,
        runtime=runtime, model=model,
        pour=AdaptivePourController(config, aligner=aligner, sleep_fn=sleep_fn, progress=log.progress),
        executor_factory=ArmRobotPourExecutor,
    )


def _assemble(
    records: Iterable[Mapping[str, object]] | None, *,
    reader: VolumeReader | None, scenario: Scenario, operator: Operator | None, log: TaskLog,
    runtime: MockRobot | None, model: MockProvider | None, pour: PourController,
    executor_factory: Callable[[ArmRobot, PourReady], PourExecutor],
) -> TaskController:
    if records is not None:
        if reader is not None:
            raise ValueError("Choose either records or a volume reader")
        reader = DemoReader(records)
    if reader is None:
        raise ValueError("Missing volume reader or records")
    provider = model or MockProvider([mock_selection])
    return TaskController(
        robot=RuntimeSession(runtime or MockRobot()),
        grasp_factory=lambda devices: GraspAdapter(ExampleGrasp(devices, provider, progress=log.progress)),
        executor_factory=executor_factory,
        hold_factory=MockHoldMonitor,
        reset_factory=ExampleReset,
        pour=pour, reader=reader, log=log, scenario=scenario, operator=operator,
    )
