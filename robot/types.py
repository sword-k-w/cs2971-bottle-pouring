"""Common identifiers, geometry and action provenance. No task or SDK imports."""

from dataclasses import dataclass
from math import hypot, isclose
from typing import Literal

from ._checks import finite, index, text, vector

Arm = Literal["left", "right"]
Mode = Literal["mock", "live"]
SessionPhase = Literal["grasp", "pour", "paused", "reset", "finished", "stopped"]
MotionState = Literal["IDLE", "VALIDATING", "EXECUTING", "STOPPING", "FAULT"]
Vector3 = tuple[float, float, float]
JointPositions = tuple[float, float, float, float, float, float]


@dataclass(frozen=True)
class Pose:
    """Pinch center and rotation from tool coordinates to chassis_base_link."""

    position_m: Vector3
    quaternion_xyzw: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        vector(self.position_m, 3, "position_m")
        vector(self.quaternion_xyzw, 4, "quaternion_xyzw")
        if not isclose(hypot(*self.quaternion_xyzw), 1.0, abs_tol=1e-6):
            raise ValueError("Expected a unit quaternion")


@dataclass(frozen=True)
class ActionContext:
    """One runtime-issued request. The backend must verify issuance and freshness."""

    session_id: str
    phase: SessionPhase
    handoff_id: str | None
    epoch: int
    observation_id: str
    capture_seq: int
    request_id: str
    deadline: float  # Absolute deadline on the host monotonic clock.

    def __post_init__(self) -> None:
        text(self.session_id, "session_id")
        text(self.observation_id, "observation_id")
        text(self.request_id, "request_id")
        index(self.epoch, "epoch")
        index(self.capture_seq, "capture_seq")
        finite(self.deadline, "deadline")
        if self.phase == "grasp":
            if self.handoff_id is not None:
                raise ValueError("Grasp precedes handoff")
        elif self.phase in ("pour", "reset"):
            if self.handoff_id is None:
                raise ValueError("Missing handoff_id")
            text(self.handoff_id, "handoff_id")
        else:
            raise ValueError("This phase cannot issue motion requests")
