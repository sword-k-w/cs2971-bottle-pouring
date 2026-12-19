"""Simulated robot actions with scripted readings or an injected volume reader."""

from collections.abc import Iterable, Mapping

from robot.mock import MockRobot

from ..examples.pour_example import DemoPour
from ..examples.robot_grasp import ExampleGrasp, mock_selection
from ..examples.robot_reset import ExampleReset
from ..examples.trajectory_executor import MockHoldMonitor, TrajectoryExecutor
from ..examples.volume_example import DemoReader
from ..interfaces import VolumeReader
from ..models import MockProvider
from ..state_machine import Operator, TaskController, TaskLog
from ..types import Scenario
from .grasp import GraspAdapter
from .runtime_session import RuntimeSession


def build_mock_controller(
    records: Iterable[Mapping[str, object]] | None = None, *,
    reader: VolumeReader | None = None, settle_s: float = 0.0, scenario: Scenario = "experiment",
    operator: Operator | None = None, log: TaskLog | None = None,
    runtime: MockRobot | None = None, model: MockProvider | None = None,
) -> TaskController:
    """Assemble one task using the shared left-arm mock fixtures."""
    if records is not None:
        if reader is not None:
            raise ValueError("Choose either records or a volume reader")
        reader = DemoReader(records)
    if reader is None:
        raise ValueError("Missing volume reader or records")
    log = log or TaskLog()
    provider = model or MockProvider([mock_selection])
    return TaskController(
        robot=RuntimeSession(runtime or MockRobot()),
        grasp_factory=lambda devices: GraspAdapter(ExampleGrasp(devices, provider, progress=log.progress)),
        executor_factory=TrajectoryExecutor,
        hold_factory=MockHoldMonitor,
        reset_factory=ExampleReset,
        pour=DemoPour(progress=log.progress, settle_s=settle_s),
        reader=reader, log=log, scenario=scenario, operator=operator,
    )
