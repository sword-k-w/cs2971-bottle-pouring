"""Single-task, synchronous supervision for offline integration."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from time import monotonic
from typing import Literal, get_args

from .interfaces import (
    GraspController, PourController, PourExecutor, ResetController, RobotSession,
    ResumablePour, TaskSession, VolumeReader,
)
from .types import PourReady, PourResult, PourState, ResetResult, Scenario, SessionPhase, Task
from .validation import (
    validate_binding, validate_grasp_session, validate_handoff, validate_hold,
    validate_initial_conditions, validate_session,
)


class TaskState(str, Enum):
    IDLE = "IDLE"
    INITIALIZING = "INITIALIZING"
    GRASPING = "GRASPING"
    VALIDATING = "VALIDATING"
    POURING = "POURING"
    RETURNING = "RETURNING"
    COMPLETED = "COMPLETED"
    PAUSED = "PAUSED"
    ABORTED = "ABORTED"
    ERROR = "ERROR"


_NEXT = {
    TaskState.IDLE: (TaskState.INITIALIZING,),
    TaskState.INITIALIZING: (TaskState.GRASPING,),
    TaskState.GRASPING: (TaskState.VALIDATING,),
    TaskState.VALIDATING: (TaskState.POURING,),
    TaskState.POURING: (TaskState.RETURNING, TaskState.PAUSED, TaskState.ABORTED),
    TaskState.PAUSED: (TaskState.VALIDATING, TaskState.RETURNING, TaskState.ABORTED),
    TaskState.RETURNING: (TaskState.COMPLETED,),
}

OperatorAction = Literal["check", "resume", "finish", "abort"]
Operator = Callable[[PourResult], OperatorAction]


class _Abort(Exception):
    """Stop this run without attempting to restore the initial scene."""


@dataclass(frozen=True)
class TaskEvent:
    timestamp: str
    state: TaskState
    progress: str | None = None


class TaskLog:
    """Adapters can report progress without controlling task transitions."""

    def __init__(self, on_event: Callable[[TaskEvent], None] | None = None) -> None:
        self.on_event = on_event
        self._events: list[TaskEvent] = []
        self.last_progress_at = monotonic()
        self._record(TaskState.IDLE)

    @property
    def state(self) -> TaskState:
        return self._events[-1].state

    @property
    def events(self) -> tuple[TaskEvent, ...]:
        return tuple(self._events)

    def _record(self, state: TaskState, progress: str | None = None) -> None:
        if progress is None or progress != self._events[-1].progress:
            self.last_progress_at = monotonic()
        event = TaskEvent(datetime.now(timezone.utc).isoformat(), state, progress)
        self._events.append(event)
        if self.on_event:
            try:
                self.on_event(event)
            except Exception:
                # Losing console output must not prevent a stop request.
                self.on_event = None

    def transition(self, state: TaskState) -> None:
        if self.state not in _NEXT or (state != TaskState.ERROR and state not in _NEXT[self.state]):
            raise RuntimeError(f"Invalid transition {self.state.value} -> {state.value}")
        self._record(state)

    def progress(self, message: str) -> None:
        if self.state not in _NEXT or self.state == TaskState.IDLE:
            raise RuntimeError("No active task")
        self._record(self.state, message)


@dataclass(frozen=True)
class TaskResult:
    task: Task
    session_id: str | None
    events: tuple[TaskEvent, ...]
    ready: PourReady | None
    before_pour: PourState | None
    after_pour: PourState | None
    pour: PourResult | None
    reset: ResetResult | None
    scenario: Scenario
    failed_at: TaskState | None = None
    error: str | None = None
    stop_error: str | None = None

    @property
    def completed(self) -> bool:
        return self.events[-1].state == TaskState.COMPLETED

    @property
    def goal_reached(self) -> bool:
        return (self.pour is not None and self.pour.success and self.pour.attempts > 0
                and self.pour.target_ml == self.task.target_ml == self.pour.measured_ml)

    @property
    def success(self) -> bool:
        return self.completed and self.goal_reached


class TaskController:
    """Run once with one session. Errors are terminal and never imply a reset."""

    def __init__(
        self, *, robot: TaskSession, grasp: GraspController, pour: PourController,
        reader: VolumeReader, executor_factory: Callable[[RobotSession, PourReady], PourExecutor],
        reset: ResetController, log: TaskLog | None = None,
        scenario: Scenario = "experiment", operator: Operator | None = None,
    ) -> None:
        self.robot = robot
        self.grasp = grasp
        self.pour = pour
        self.reader = reader
        self.executor_factory = executor_factory
        self.reset = reset
        self.log = log or TaskLog()
        if scenario not in get_args(Scenario):
            raise ValueError("unknown_scenario")
        self.scenario = scenario
        self.operator = operator

    @property
    def state(self) -> TaskState:
        return self.log.state

    def _check_binding(
        self, executor: PourExecutor, ready: PourReady, phase: SessionPhase,
    ) -> None:
        if executor.ready != ready:
            raise ValueError("executor_handoff_mismatch")
        validate_binding(self.robot, ready, phase)

    def _verify_hold(
        self, executor: PourExecutor, ready: PourReady, phase: SessionPhase,
    ) -> None:
        self._check_binding(executor, ready, phase)
        validate_hold(executor.get_state())
        self._check_binding(executor, ready, phase)

    def _intervene(
        self, ready: PourReady, executor: PourExecutor, pour: PourResult,
    ) -> Literal["resume", "finish"]:
        # A session or hold failure takes priority over a missing reading in every scenario.
        self._verify_hold(executor, ready, "pour")
        if self.scenario == "test" or self.operator is None:
            raise _Abort(pour.error)
        # TODO(王健豪) 迁移到分阶段授权时，暂停改用只读绑定，恢复后将新执行器传回主流程。
        self.robot.transfer(ready, "paused")
        self.log.transition(TaskState.PAUSED)
        self.log.progress(f"reading_unavailable reason={pour.error} attempts={pour.attempts}")
        while True:
            action = self.operator(pour)
            self.log.progress(f"operator={action}")
            if action == "abort":
                raise _Abort(pour.error)
            if action not in ("check", "resume", "finish"):
                raise ValueError("invalid_operator_action")
            if action == "resume":
                self.log.transition(TaskState.VALIDATING)
            self._verify_hold(executor, ready, "paused")
            if action == "resume":
                self.robot.transfer(ready, "pour")
                self._check_binding(executor, ready, "pour")
            if action != "check":
                return action
            self.log.progress("hold_verified")

    def run(self, task: Task, *, initial_volume_ml: float | None) -> TaskResult:
        if self.log.state != TaskState.IDLE:
            raise RuntimeError("Create a new controller for each task")

        session_id = None
        ready = None
        before_pour = None
        after_pour = None
        pour = None
        reset = None
        self.log.transition(TaskState.INITIALIZING)
        try:
            session_id = self.robot.session_id
            validate_grasp_session(self.robot, session_id)
            validate_initial_conditions(task, initial_volume_ml)
            previous_observation = self.robot.observation_id

            self.log.transition(TaskState.GRASPING)
            # TODO(王健豪) 由总控保留 TaskSession，业务模块按阶段接收设备接口和 StageSession。
            grasp = self.grasp.run(task, self.robot)
            if not grasp.success or grasp.ready is None:
                raise RuntimeError(grasp.error or "missing_handoff")

            self.log.transition(TaskState.VALIDATING)
            ready = grasp.ready
            validate_grasp_session(self.robot, session_id)
            validate_handoff(task, ready, self.robot, previous_observation)
            self.robot.transfer(ready, "pour")
            validate_binding(self.robot, ready, "pour")
            executor = self.executor_factory(self.robot, ready)
            self._check_binding(executor, ready, "pour")
            before_pour = executor.get_state()
            validate_hold(before_pour)
            self._check_binding(executor, ready, "pour")

            self.log.transition(TaskState.POURING)
            pour = self.pour.run(task, ready, executor, self.reader)
            while pour.issue == "reading_unavailable":
                if pour.target_ml != task.target_ml:
                    raise ValueError("inconsistent_pour_result")
                action = self._intervene(ready, executor, pour)
                if action == "finish":
                    break
                if not isinstance(self.pour, ResumablePour):
                    raise RuntimeError("resume_not_supported")
                self.log.transition(TaskState.POURING)
                previous_attempts = pour.attempts
                pour = self.pour.resume_from_hold(task, ready, executor, self.reader, pour)
                if pour.attempts < previous_attempts:
                    raise ValueError("attempt_count_regressed")

            if not pour.success and pour.issue is None:
                raise RuntimeError(pour.error)
            if (pour.target_ml != task.target_ml or pour.attempts == 0
                    or pour.success != (pour.measured_ml == task.target_ml)):
                raise ValueError("inconsistent_pour_result")
            phase: SessionPhase = "paused" if self.state == TaskState.PAUSED else "pour"
            self._check_binding(executor, ready, phase)
            after_pour = executor.get_state()
            validate_hold(after_pour)
            self._check_binding(executor, ready, phase)

            self.robot.transfer(ready, "reset")
            self.log.transition(TaskState.RETURNING)
            validate_binding(self.robot, ready, "reset")
            # TODO(王健豪) 切入 reset 后绑定当前设备接口和原 ready，保留 reset.run(robot) 签名。
            reset = self.reset.run(self.robot)
            if not reset.success:
                raise RuntimeError(reset.error)
            validate_binding(self.robot, ready, "reset")
            self.robot.transfer(ready, "finished")
            validate_session(self.robot, session_id)
            if self.robot.phase != "finished" or self.robot.handoff_id is not None:
                raise ValueError("handoff_not_released")
            self.log.transition(TaskState.COMPLETED)
        except (Exception, KeyboardInterrupt) as exc:
            failed_at = self.state
            aborted = isinstance(exc, _Abort) or (
                isinstance(exc, KeyboardInterrupt) and failed_at == TaskState.PAUSED
            )
            self.log.transition(TaskState.ABORTED if aborted else TaskState.ERROR)
            stop_error = None
            # Initialization never issues actions, especially on a rejected live session.
            if failed_at != TaskState.INITIALIZING:
                try:
                    self.robot.stop()
                except Exception as stop_exc:
                    stop_error = f"{type(stop_exc).__name__}: {stop_exc}"
            return TaskResult(
                task, session_id, self.log.events, ready, before_pour, after_pour, pour, reset,
                scenario=self.scenario,
                failed_at=failed_at, error=str(exc) or type(exc).__name__, stop_error=stop_error,
            )
        return TaskResult(
            task, session_id, self.log.events, ready, before_pour, after_pour, pour, reset,
            scenario=self.scenario,
        )
