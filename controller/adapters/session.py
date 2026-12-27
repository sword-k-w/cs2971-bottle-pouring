"""Legacy session for standalone examples. Full tasks use RuntimeSession."""

from uuid import uuid4

from ..types import Mode, PourReady, PourState, SessionPhase
from ..validation import validate_binding, validate_grasp_session, validate_hold


class MockSession:
    """Keep one hold and one simulated robot state across all task stages."""

    def __init__(self, session_id: str | None = None, mode: Mode = "mock") -> None:
        self.session_id = uuid4().hex if session_id is None else session_id
        self.mode = mode
        self._phase: SessionPhase = "grasp"
        self._control_epoch = 1
        self._ready: PourReady | None = None
        self._observation_id: str | None = None
        self.state = PourState(0.0, upright=True, grip_verified=False, base_stopped=True)

    @property
    def phase(self) -> SessionPhase:
        return self._phase

    @property
    def control_epoch(self) -> int:
        return self._control_epoch

    @property
    def stopped(self) -> bool:
        return self.phase == "stopped"

    @property
    def handoff_id(self) -> str | None:
        return self._ready.robot.handoff_id if self._ready else None

    @property
    def observation_id(self) -> str | None:
        return self._observation_id

    def publish_observation(
        self, observation_id: str, *, phase: SessionPhase, handoff_id: str | None,
    ) -> None:
        if self._ready is None:
            validate_grasp_session(self, self.session_id)
        else:
            validate_binding(self, self._ready, phase)
        if phase != self.phase or handoff_id != self.handoff_id:
            raise ValueError("observation_source_mismatch")
        if not isinstance(observation_id, str) or not observation_id.strip():
            raise ValueError("missing_observation")
        self._observation_id = observation_id

    def check_control(self, ready: PourReady, *phases: SessionPhase) -> None:
        validate_binding(self, ready, *phases)
        if ready != self._ready:
            raise ValueError("executor_handoff_mismatch")

    def transfer(self, ready: PourReady, phase: SessionPhase) -> None:
        """The caller validates the initial report and feedback before transferring."""
        if self.phase == "grasp":
            validate_grasp_session(self, ready.robot.session_id)
            if phase != "pour" or ready.robot.mode != self.mode:
                raise ValueError("invalid_control_transfer")
            if ready.robot.observation_id != self.observation_id:
                raise ValueError("stale_observation")
            self._ready = ready
            self.state = PourState(0.0, ready.robot.upright, ready.robot.grip_verified,
                                   ready.robot.base_stopped is True)
        else:
            self.check_control(ready, "pour", "paused", "reset")
            if (self.phase, phase) not in (
                ("pour", "paused"), ("paused", "pour"), ("pour", "reset"),
                ("paused", "reset"), ("reset", "finished"),
            ):
                raise ValueError("invalid_control_transfer")
            if phase == "finished":
                self._ready = None
            else:
                validate_hold(self.state)
        self._phase = phase
        self._control_epoch += 1

    def stop(self) -> None:
        # Stopping revokes the handoff. It never releases the bottle or commands a return.
        self._phase = "stopped"
        self._control_epoch += 1
        self._ready = None
        self._observation_id = None
