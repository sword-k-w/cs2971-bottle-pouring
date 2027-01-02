"""Per-session authority and single-use requests. No SDK or task dependencies."""

from collections.abc import Callable
from dataclasses import dataclass
from threading import RLock
from time import monotonic
from uuid import uuid4

from ._checks import finite, index, text
from .errors import RobotError
from .results import Device, Failure
from .types import ActionContext, Arm, MotionState, SessionPhase


@dataclass(frozen=True)
class Grant:
    session_id: str
    phase: SessionPhase
    handoff_id: str | None
    arm: Arm | None
    epoch: int


_NEXT: dict[SessionPhase, tuple[SessionPhase, ...]] = {
    "grasp": ("pour",),
    "pour": ("paused", "reset"),
    "paused": ("pour", "reset"),
    "reset": ("finished",),
    "finished": (),
    "stopped": (),
}


def budget(seconds: float) -> None:
    finite(seconds, "timeout_s")
    if seconds <= 0:
        raise ValueError("Expected a positive timeout_s")


class ControlManager:
    """Owner-side coordination. The backend shares lock for atomic state updates.

    Only hold lock for bookkeeping and snapshot swaps, never across blocking I/O.
    A grant is a capability for this process. IDs alone cannot recreate one.
    """

    def __init__(self, session_id: str, *, clock: Callable[[], float] = monotonic) -> None:
        text(session_id, "session_id")
        self.lock = RLock()
        self._clock = clock
        self._grant = Grant(session_id, "grasp", None, None, 1)
        self._issued: dict[str, ActionContext] = {}
        self._capture_seq = 0
        self._latest: str | None = None
        self._capture_epoch: int | None = None
        self._valid_frame = False
        self._active: ActionContext | None = None
        self._device: Device | None = None
        self._state: MotionState = "IDLE"

    @property
    def grant(self) -> Grant:
        with self.lock:
            return self._grant

    @property
    def motion_state(self) -> MotionState:
        with self.lock:
            return self._state

    @property
    def observation_id(self) -> str | None:
        with self.lock:
            return self._latest

    @property
    def active(self) -> ActionContext | None:
        with self.lock:
            return self._active

    @property
    def active_device(self) -> Device | None:
        with self.lock:
            return self._device

    def require(self, grant: Grant) -> None:
        with self.lock:
            if grant is not self._grant or grant.phase in ("finished", "stopped"):
                raise RobotError("inactive_grant")

    def _invalidate(self) -> None:
        self._valid_frame = False
        self._issued.clear()

    def transfer(
        self, grant: Grant, phase: SessionPhase, *, handoff_id: str | None = None,
        arm: Arm | None = None, observation_id: str | None = None,
    ) -> Grant:
        """Switch after the owner has verified the hold. Bind a handoff only once."""
        with self.lock:
            self.require(grant)
            if self._state != "IDLE" or phase not in _NEXT[grant.phase]:
                raise RobotError("invalid_control_transfer")
            if grant.phase == "grasp":
                if arm not in ("left", "right") or not handoff_id or not handoff_id.strip():
                    raise RobotError("missing_handoff")
                if not self._valid_frame or observation_id != self._latest:
                    raise RobotError("stale_observation")
            else:
                if any(v is not None for v in (arm, handoff_id, observation_id)):
                    raise RobotError("handoff_already_bound")
                if phase != "finished":
                    handoff_id, arm = grant.handoff_id, grant.arm
            self._invalidate()
            self._grant = Grant(grant.session_id, phase, handoff_id, arm, grant.epoch + 1)
            return self._grant

    def confirms_observation(self, grant: Grant, observation_id: str) -> bool:
        """Check capture provenance independently of permission to plan a motion."""
        with self.lock:
            self.require(grant)
            return self._capture_epoch == grant.epoch and self._latest == observation_id

    def finish_diagnostic(self) -> None:
        """Close an idle equipment check before any task handoff."""
        with self.lock:
            grant = self._grant
            if grant.phase != "grasp" or self._state != "IDLE" or self._active is not None:
                raise RobotError("diagnostic_not_idle")
            self._invalidate()
            self._grant = Grant(grant.session_id, "finished", None, None, grant.epoch + 1)

    def publish(self, grant: Grant) -> tuple[str, int]:
        """Publish a uniquely identified mock capture only after all data is ready."""
        with self.lock:
            self.require(grant)
            if self._state != "IDLE":
                raise RobotError("busy")
            self._invalidate()
            self._capture_seq += 1
            self._latest = uuid4().hex
            self._capture_epoch = grant.epoch
            self._valid_frame = True
            return self._latest, self._capture_seq

    def issue(
        self, grant: Grant, *, observation_id: str, timeout_s: float, capture_seq: int | None = None,
    ) -> ActionContext:
        with self.lock:
            self.require(grant)
            budget(timeout_s)
            if capture_seq is not None:
                index(capture_seq, "capture_seq")
            if grant.phase == "paused":
                raise RobotError("read_only_phase")
            if (not self._valid_frame or observation_id != self._latest
                    or capture_seq not in (None, self._capture_seq)):
                raise RobotError("stale_observation")
            ctx = ActionContext(grant.session_id, grant.phase, grant.handoff_id, grant.epoch,
                                observation_id, self._capture_seq, uuid4().hex, self._clock() + timeout_s)
            self._issued[ctx.request_id] = ctx
            return ctx

    def check(
        self, grant: Grant, ctx: ActionContext, device: Device | None, *, duration_s: float = 0,
        submit: bool = False,
    ) -> Failure | None:
        """Preflight by default. Submission consumes the request.

        A console sequence reserves with no device selected until the first POST.
        """
        with self.lock:
            if grant is not self._grant or grant.phase not in ("grasp", "pour", "reset"):
                return Failure("inactive_grant", "Phase no longer controls this robot")
            if self._state != "IDLE":
                return Failure("busy", "Another action is in progress")
            if self._issued.get(ctx.request_id) is not ctx:
                return Failure("invalid_request", "Unknown, stale or consumed action context")
            if submit:
                del self._issued[ctx.request_id]
            if grant.phase == "pour" and device != f"{grant.arm}_arm":
                return Failure("wrong_device", "Only the holding arm may move")
            if self._clock() + duration_s >= ctx.deadline:
                return Failure("deadline", "Insufficient time for this action")
            if submit:
                self._active = ctx
                self._device = device
                self._state = "VALIDATING"
            return None

    def dispatch(self, ctx: ActionContext) -> None:
        with self.lock:
            if self._active is not ctx or self._state != "VALIDATING":
                raise RobotError("inactive_request")
            self._invalidate()
            self._state = "EXECUTING"

    def select_console_device(self, ctx: ActionContext, device: Device) -> None:
        """Keep the same reservation across lift, arm and gripper console jobs."""
        allowed = ("lift", "left_arm", "right_arm", "left_gripper", "right_gripper")
        with self.lock:
            if (self._active is not ctx or self._state != "EXECUTING"
                    or (self._device is not None and self._device not in allowed)
                    or ctx.phase not in ("grasp", "reset") or device not in allowed):
                raise RobotError("inactive_console_sequence")
            self._device = device

    def complete(self, ctx: ActionContext) -> None:
        with self.lock:
            if self._active is ctx:
                self._active = None
                self._device = None
                self._state = "IDLE"

    def revoke(self) -> None:
        """Revoke before collecting stop feedback. Late completions cannot restore authority."""
        with self.lock:
            old = self._grant
            if old.phase in ("stopped", "finished"):
                return
            self._invalidate()
            self._latest = None
            self._capture_epoch = None
            self._grant = Grant(old.session_id, "stopped", None, None, old.epoch + 1)
            self._active = None
            self._device = None
            self._state = "STOPPING"

    def stopped(self, *, confirmed: bool, outcome_unknown: bool = False) -> None:
        with self.lock:
            if self._state == "STOPPING":
                self._state = "IDLE" if confirmed and not outcome_unknown else "FAULT"
