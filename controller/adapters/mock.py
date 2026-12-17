"""Offline bindings using the synthetic grasp, pour and reading examples."""

from collections.abc import Iterable, Mapping
from uuid import uuid4

from ..examples.grasp_example import DemoGrasp, DemoSession
from ..examples.pour_example import DemoExecutor, DemoPour
from ..examples.volume_example import DemoReader
from ..interfaces import RobotSession
from ..state_machine import Operator, TaskController, TaskLog
from ..types import PourReady, ResetResult, Scenario


class MockReset:
    def run(self, robot: RobotSession) -> ResetResult:
        if not isinstance(robot, DemoSession) or robot.mode != "mock":
            return ResetResult(False, "mock_session_required")
        if robot.stopped or robot.observation_id is None:
            return ResetResult(False, "no_active_hold")
        robot.observation_id = None
        return ResetResult(True)


def bind_executor(robot: RobotSession, ready: PourReady) -> DemoExecutor:
    if (robot.mode != "mock" or robot.session_id != ready.robot.session_id
            or not isinstance(robot, DemoSession) or robot.stopped):
        raise ValueError("invalid_mock_session")
    return DemoExecutor(ready)


def build_mock_controller(
    records: Iterable[Mapping[str, object]], *, scenario: Scenario = "experiment",
    operator: Operator | None = None, log: TaskLog | None = None,
) -> TaskController:
    log = log or TaskLog()
    return TaskController(
        robot=DemoSession(session_id=uuid4().hex),
        grasp=DemoGrasp(progress=log.progress),
        pour=DemoPour(progress=log.progress),
        reader=DemoReader(records),
        executor_factory=bind_executor,
        reset=MockReset(),
        log=log, scenario=scenario, operator=operator,
    )
