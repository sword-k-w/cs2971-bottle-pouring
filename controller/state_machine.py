"""Single-task, synchronous supervision for offline integration."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from time import monotonic
from typing import Literal, get_args

from robot.interfaces import ArmRobot, Robot, RobotView

from .adapters.runtime_session import RuntimeSession
from .interfaces import (
    GraspController,
    HoldMonitor,
    PourController,
    PourExecutor,
    PourStopError,
    ResetController,
    ResumablePour,
    VolumeReader,
)
from .types import (
    PourReady,
    PourResult,
    PourState,
    ResetResult,
    Scenario,
    SessionPhase,
    Task,
    volume_status,
)
from .validation import (
    validate_binding,
    validate_session,
    validate_start,
    validate_stationary_hold,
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
    TaskState.INITIALIZING: (TaskState.GRASPING, TaskState.RETURNING),
    TaskState.GRASPING: (TaskState.VALIDATING,),
    TaskState.VALIDATING: (TaskState.POURING,),
    TaskState.POURING: (TaskState.RETURNING, TaskState.PAUSED, TaskState.ABORTED),
    TaskState.PAUSED: (TaskState.VALIDATING, TaskState.RETURNING, TaskState.ABORTED),
    TaskState.RETURNING: (TaskState.COMPLETED,),
}

OperatorAction = Literal["check", "resume", "finish", "abort"]
Operator = Callable[[PourResult], OperatorAction]
ManualPour = Callable[[ArmRobot, PourReady], None]


def _error_message(exc: BaseException) -> str:
    """A module's exception formatter must not prevent a stop request."""
    try:
        message = str(exc).strip()
    except Exception:  # noqa: BLE001 - third-party formatters may raise arbitrary errors
        message = ""
    return message or type(exc).__name__


def _stop_failure(exc: Exception) -> str:
    message = _error_message(exc)
    kind = type(exc).__name__
    return kind if message == kind else f"{kind}: {message}"


class TaskAbort(Exception):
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
    manual_pour: bool = False

    @property
    def completed(self) -> bool:
        return self.events[-1].state == TaskState.COMPLETED

    @property
    def goal_reached(self) -> bool:
        return (self.pour is not None and self.pour.success and self.pour.attempts > 0
                and self.pour.target_ml == self.task.target_ml
                and volume_status(self.task.target_ml, self.pour.measured_ml) == "reached")

    @property
    def success(self) -> bool:
        return self.completed and (self.manual_pour or self.goal_reached)


class TaskController:
    """Supervise one task. Only stage-specific device views go to the skill factories."""

    def __init__(
        self, *, robot: RuntimeSession, pour: PourController | None, reader: VolumeReader | None,
        grasp_factory: Callable[[Robot], GraspController],
        executor_factory: Callable[[ArmRobot, PourReady], PourExecutor],
        hold_factory: Callable[[RobotView, PourReady], HoldMonitor],
        reset_factory: Callable[[Robot, PourReady], ResetController],
        log: TaskLog | None = None, scenario: Scenario = "experiment",
        operator: Operator | None = None,
        confirm_no_flow: Callable[[], bool] | None = None,
        manual_pour: ManualPour | None = None,
    ) -> None:
        self.robot = robot
        self.grasp_factory = grasp_factory
        self.executor_factory = executor_factory
        self.hold_factory = hold_factory
        self.reset_factory = reset_factory
        self.pour = pour
        self.reader = reader
        self.log = log or TaskLog()
        if scenario not in get_args(Scenario):
            raise ValueError("unknown_scenario")
        self.scenario = scenario
        self.operator = operator
        self.confirm_no_flow = confirm_no_flow
        self.manual_pour = manual_pour

    @property
    def state(self) -> TaskState:
        return self.log.state

    def _check_binding(
        self, monitor: HoldMonitor, ready: PourReady, phase: SessionPhase,
    ) -> None:
        if monitor.ready != ready:
            raise ValueError("executor_handoff_mismatch")
        validate_binding(self.robot, ready, phase)

    def _verify_hold(
        self, monitor: HoldMonitor, ready: PourReady, phase: SessionPhase,
    ) -> PourState:
        self._check_binding(monitor, ready, phase)
        state = monitor.get_state()
        validate_stationary_hold(ready, state)
        self._check_binding(monitor, ready, phase)
        return state

    def _intervene(
        self, ready: PourReady, executor: PourExecutor, pour: PourResult,
    ) -> PourState | None:
        """Return verified feedback for early reset, or None to request a reread."""
        # A session or hold failure takes priority over a missing reading in every scenario.
        self._verify_hold(executor, ready, "pour")
        if self.scenario == "test" or self.operator is None:
            raise TaskAbort(pour.error)
        view = self.robot.pause()
        self.log.transition(TaskState.PAUSED)
        monitor = self.hold_factory(view, ready)
        self._verify_hold(monitor, ready, "paused")
        self.log.progress(f"reading_unavailable reason={pour.error} attempts={pour.attempts}")
        while True:
            action = self.operator(pour)
            self.log.progress(f"operator={action}")
            if action == "abort":
                raise TaskAbort(pour.error)
            if action not in ("check", "resume", "finish"):
                raise ValueError("invalid_operator_action")
            if action == "resume":
                self.log.transition(TaskState.VALIDATING)
            state = self._verify_hold(monitor, ready, "paused")
            if action == "resume":
                return None
            if action == "finish":
                return state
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
            grasp_devices = self.robot.start_grasp(task, initial_volume_ml=initial_volume_ml)

            self.log.transition(TaskState.GRASPING)
            grasp = self.grasp_factory(grasp_devices).run(task, self.robot.stage)
            if not grasp.success or grasp.ready is None:
                raise RuntimeError(grasp.error or "missing_handoff")

            self.log.transition(TaskState.VALIDATING)
            ready = grasp.ready
            pour_devices = self.robot.start_pour(ready)
            executor = self.executor_factory(pour_devices, ready)
            self._check_binding(executor, ready, "pour")
            before_pour = executor.get_state()
            validate_start(ready, before_pour)
            self._check_binding(executor, ready, "pour")

            self.log.transition(TaskState.POURING)
            if self.manual_pour is not None:
                self.log.transition(TaskState.PAUSED)
                self.manual_pour(pour_devices, ready)
                self.log.progress("manual_pour_reclaimed")
            else:
                if self.pour is None or self.reader is None:
                    raise ValueError("missing_pour_policy_or_reader")
                pour = self.pour.run(task, ready, executor, self.reader)
                while pour.issue == "reading_unavailable":
                    if pour.target_ml != task.target_ml:
                        raise ValueError("inconsistent_pour_result")
                    after_pour = self._intervene(ready, executor, pour)
                    if after_pour is not None:
                        break
                    if not isinstance(self.pour, ResumablePour):
                        raise RuntimeError("resume_not_supported")
                    executor = self.executor_factory(self.robot.resume(), ready)
                    self._verify_hold(executor, ready, "pour")
                    self.log.transition(TaskState.POURING)
                    resumed = self.pour.resume_from_hold(task, ready, executor, self.reader, pour)
                    if resumed.attempts < pour.attempts:
                        raise ValueError("attempt_count_regressed")
                    pour = resumed

                if not pour.success and pour.issue is None:
                    raise RuntimeError(pour.error)
                if (pour.target_ml != task.target_ml or pour.attempts == 0
                        or pour.success != (volume_status(task.target_ml, pour.measured_ml) == "reached")):
                    raise ValueError("inconsistent_pour_result")
            if after_pour is None:
                # Retain the actual feedback in the result even if validation fails.
                self._check_binding(executor, ready, "pour")
                after_pour = executor.get_state()
                validate_stationary_hold(ready, after_pour)
                self._check_binding(executor, ready, "pour")

            if ready.preparation is not None:
                if self.confirm_no_flow is not None:
                    self.log.progress("checking_no_flow")
                    if self.confirm_no_flow() is not True:
                        raise ValueError("flow_stop_unverified")
                    # Re-sample after the camera wait using the current stage grant.
                    if self.robot.phase == "paused":
                        monitor = self.hold_factory(self.robot.stage.view, ready)
                        after_pour = self._verify_hold(monitor, ready, "paused")
                    else:
                        after_pour = self._verify_hold(executor, ready, "pour")
                no_flow = "unchecked" if self.confirm_no_flow is None else "true"
                self.log.progress(f"reset_handoff no_flow={no_flow} tilt_deg={after_pour.angle_deg:.2f}")

            reset_devices = self.robot.start_reset()
            self.log.transition(TaskState.RETURNING)
            reset_controller = self.reset_factory(reset_devices, ready)
            validate_binding(self.robot, ready, "reset")
            reset = reset_controller.run(self.robot.stage)
            if not reset.success:
                raise RuntimeError(reset.error)
            validate_binding(self.robot, ready, "reset")
            self.robot.finish()
            validate_session(self.robot, session_id)
            if self.robot.phase != "finished" or self.robot.handoff_id is not None:
                raise ValueError("handoff_not_released")
            self.log.transition(TaskState.COMPLETED)
        except (Exception, KeyboardInterrupt) as exc:
            failed_at = self.state
            aborted = isinstance(exc, TaskAbort) or (
                isinstance(exc, KeyboardInterrupt) and failed_at == TaskState.PAUSED
            )
            self.log.transition(TaskState.ABORTED if aborted else TaskState.ERROR)
            error = _error_message(exc)
            stop_error = None
            if isinstance(exc, PourStopError):
                pour = exc.result
                stop_error = _stop_failure(exc.stop_error)
            # Initialization never issues actions, especially on a rejected live session.
            if failed_at != TaskState.INITIALIZING:
                try:
                    self.robot.stop(reason=error)
                except Exception as stop_exc:
                    detail = _stop_failure(stop_exc)
                    if stop_error is None:
                        stop_error = detail
                    elif stop_error != detail:
                        stop_error = f"{stop_error} | {detail}"
            return TaskResult(
                task, session_id, self.log.events, ready, before_pour, after_pour, pour, reset,
                scenario=self.scenario, manual_pour=self.manual_pour is not None,
                failed_at=failed_at, error=error, stop_error=stop_error,
            )
        return TaskResult(
            task, session_id, self.log.events, ready, before_pour, after_pour, pour, reset,
            scenario=self.scenario, manual_pour=self.manual_pour is not None,
        )
