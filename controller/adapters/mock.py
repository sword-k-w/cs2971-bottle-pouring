"""Simulated robot actions with scripted readings or an injected volume reader."""

from collections.abc import Iterable, Mapping
from uuid import uuid4

from ..examples.grasp_example import DemoGrasp
from ..examples.pour_example import DemoExecutor, DemoPour
from ..examples.volume_example import DemoReader
from ..interfaces import RobotSession, VolumeReader
from ..state_machine import Operator, TaskController, TaskLog
from ..types import PourReady, PourState, ResetResult, Scenario
from ..validation import validate_hold
from .session import MockSession


class MockReset:
    def run(self, robot: RobotSession) -> ResetResult:
        if not isinstance(robot, MockSession) or robot.mode != "mock":
            return ResetResult(False, "mock_session_required")
        if robot.phase != "reset" or robot.handoff_id is None:
            return ResetResult(False, "reset_control_required")
        validate_hold(robot.state)
        robot.publish_observation(uuid4().hex, phase="reset", handoff_id=robot.handoff_id)
        robot.state = PourState(0.0, upright=True, grip_verified=False, base_stopped=True)
        return ResetResult(True)


def bind_executor(robot: RobotSession, ready: PourReady) -> DemoExecutor:
    if (robot.mode != "mock" or robot.session_id != ready.robot.session_id
            or not isinstance(robot, MockSession) or robot.stopped):
        raise ValueError("invalid_mock_session")
    return DemoExecutor(ready, robot)


def build_mock_controller(
    records: Iterable[Mapping[str, object]] | None = None, *,
    reader: VolumeReader | None = None, settle_s: float = 0.0, scenario: Scenario = "experiment",
    operator: Operator | None = None, log: TaskLog | None = None,
) -> TaskController:
    if records is not None:
        if reader is not None:
            raise ValueError("Choose either records or a volume reader")
        reader = DemoReader(records)
    if reader is None:
        raise ValueError("Missing volume reader or records")
    log = log or TaskLog()
    return TaskController(
        robot=MockSession(),
        grasp=DemoGrasp(progress=log.progress),
        pour=DemoPour(progress=log.progress, settle_s=settle_s),
        reader=reader,
        executor_factory=bind_executor,
        reset=MockReset(),
        log=log, scenario=scenario, operator=operator,
    )
