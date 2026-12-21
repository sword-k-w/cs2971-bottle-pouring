"""Bridge a scoped device view to the existing task-level RobotSession protocol."""

from dataclasses import dataclass, field

from robot.interfaces import RobotView
from robot.supervision import SupervisionPolicy

from ..types import Mode, SessionPhase


@dataclass(frozen=True)
class StageSession:
    view: RobotView
    policy: SupervisionPolicy = field(default_factory=SupervisionPolicy)

    @property
    def session_id(self) -> str:
        return self.view.session_id

    @property
    def mode(self) -> Mode:
        return self.view.mode

    @property
    def phase(self) -> SessionPhase:
        return self.view.phase

    @property
    def handoff_id(self) -> str | None:
        return self.view.handoff_id

    @property
    def observation_id(self) -> str | None:
        return self.view.observation_id

    def publish_observation(
        self, observation_id: str, *, phase: SessionPhase, handoff_id: str | None,
    ) -> None:
        """The runtime has already published this frame. Only confirm its source."""
        if (not observation_id or phase != self.phase or handoff_id != self.handoff_id
                or not self.view.confirms_observation(observation_id)):
            raise ValueError("observation_source_mismatch")

    def stop(self) -> None:
        self.view.stop()
