"""Task-side ownership of one staged robot runtime for offline integration."""

from typing import TypeVar

from robot.errors import StopUnconfirmed
from robot.interfaces import ArmRobot, Robot, RobotView, StagedRuntime
from robot.results import StopResult

from ..types import Mode, PourReady, SessionPhase, Task
from ..validation import (
    validate_binding,
    validate_grasp_session,
    validate_handoff,
    validate_initial_conditions,
)
from .stage import StageSession

_View = TypeVar("_View", bound=RobotView)


class RuntimeSession:
    """Keep management with the controller. Give modules only the returned view and stage."""

    def __init__(self, runtime: StagedRuntime, *, measured_only: bool = False) -> None:
        self._runtime = runtime
        self._measured_only = measured_only
        self._session_id = runtime.session_id
        self._stage: StageSession | None = None
        self._task: Task | None = None
        self._previous_observation: str | None = None
        self._ready: PourReady | None = None
        self.stop_result: StopResult | None = None

    @property
    def session_id(self) -> str:
        return self._runtime.session_id

    @property
    def mode(self) -> Mode:
        return self._runtime.mode

    @property
    def phase(self) -> SessionPhase:
        # A module or the backend can stop the session without going through us.
        return self._runtime.phase

    @property
    def handoff_id(self) -> str | None:
        return self._runtime.handoff_id

    @property
    def stage(self) -> StageSession:
        if self._stage is None or self._stage.phase != self.phase:
            raise ValueError("no_active_stage")
        return self._stage

    @property
    def observation_id(self) -> str | None:
        if self._stage is None or self.phase in ("finished", "stopped"):
            return None
        return self.stage.observation_id

    def publish_observation(
        self, observation_id: str, *, phase: SessionPhase, handoff_id: str | None,
    ) -> None:
        self.stage.publish_observation(observation_id, phase=phase, handoff_id=handoff_id)

    def start_grasp(self, task: Task, *, initial_volume_ml: float | None) -> Robot:
        """Issue the first module view only after the task and runtime pass preflight."""
        if self._task is not None:
            raise ValueError("grasp_already_started")
        validate_initial_conditions(task, initial_volume_ml)
        validate_grasp_session(self, self._session_id)
        devices = self._runtime.grasp()
        stage = StageSession(devices)
        validate_grasp_session(stage, self._session_id)
        state = devices.get_state(timeout_s=1)
        if state.session_id != self._session_id or state.health != "OK":
            raise ValueError("unverified_initial_feedback")
        if self._runtime.motion_state != "IDLE":
            raise ValueError("stationary_robot_required")
        if self._measured_only:
            # Only measured bad states block; unknown standstill and contact pass.
            all_devices = (*state.arms.values(), *state.grippers.values(), state.base,
                           state.lift, state.head)
            if state.base.is_navigating is True or any(d.is_moving is True for d in all_devices):
                raise ValueError("stationary_robot_required")
        elif not state.stationary:
            raise ValueError("stationary_robot_required")
        if not self._measured_only and not state.empty_grippers:
            raise ValueError("empty_grippers_required")
        self._previous_observation = stage.observation_id
        self._task = task
        self._stage = stage
        return devices

    def _bind(self, devices: _View, ready: PourReady, phase: SessionPhase) -> _View:
        stage = StageSession(devices)
        validate_binding(stage, ready, phase)
        self._stage = stage
        return devices

    def start_pour(self, ready: PourReady) -> ArmRobot:
        if self._task is None:
            raise ValueError("grasp_not_started")
        validate_grasp_session(self, self._session_id)
        validate_grasp_session(self.stage, self._session_id)
        validate_handoff(self._task, ready, self.stage, self._previous_observation)
        devices = self._runtime.handoff(
            arm=ready.arm, handoff_id=ready.robot.handoff_id,
            observation_id=ready.robot.observation_id,
        )
        self._bind(devices, ready, "pour")
        self._ready = ready
        return devices

    def _require_binding(self, *phases: SessionPhase) -> PourReady:
        if self._ready is None:
            raise ValueError("missing_handoff")
        validate_binding(self.stage, self._ready, *phases)
        return self._ready

    def pause(self) -> RobotView:
        ready = self._require_binding("pour")
        return self._bind(self._runtime.pause(), ready, "paused")

    def resume(self) -> ArmRobot:
        ready = self._require_binding("paused")
        return self._bind(self._runtime.resume(), ready, "pour")

    def start_reset(self) -> Robot:
        ready = self._require_binding("pour", "paused")
        return self._bind(self._runtime.reset(), ready, "reset")

    def finish(self) -> None:
        """Called after successful reset. The runtime independently checks release."""
        self._require_binding("reset")
        self._runtime.finish()
        if self.phase != "finished" or self.handoff_id is not None:
            raise ValueError("handoff_not_released")
        self._stage = None
        self._ready = None

    def transfer(self, ready: PourReady, phase: SessionPhase) -> None:
        """Support the existing TaskSession API without rebinding an altered snapshot."""
        if self.phase == "grasp" and phase == "pour":
            self.start_pour(ready)
            return
        if ready != self._ready:
            raise ValueError("handoff_mismatch")
        if phase == "paused":
            self.pause()
        elif phase == "pour":
            self.resume()
        elif phase == "reset":
            self.start_reset()
        elif phase == "finished":
            self.finish()
        else:
            raise ValueError("invalid_control_transfer")

    def stop(self, *, reason: str = "task_stop") -> None:
        """Recover the same evidence even when a module requested the stop first."""
        result = self._runtime.stop(reason=reason)
        self.stop_result = result
        self._stage = None
        self._ready = None
        if (result.session_id != self._session_id or result.scope != "robot"
                or not result.confirmed or self.phase != "stopped" or self.handoff_id is not None):
            raise StopUnconfirmed("stop_unconfirmed")
