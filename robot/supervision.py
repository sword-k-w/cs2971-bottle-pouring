"""Session ownership and independent supervision for an injected device adapter."""

from __future__ import annotations

from collections.abc import Callable, Collection
from concurrent.futures import Future
from dataclasses import dataclass
from threading import TIMEOUT_MAX, Event, Lock, Thread
from time import monotonic
from types import TracebackType
from typing import Protocol, TypeVar, get_args
from uuid import uuid4

from ._checks import text
from .control import ControlManager, budget
from .errors import ConnectionLost, RobotError, RobotTimeout, StopUnconfirmed
from .feedback import RobotFeedback
from .results import Device, DeviceStop, Failure, StopResult
from .stopping import collect_stop
from .types import ActionContext, Arm, MotionState, SessionPhase

_T = TypeVar("_T")

# Optional split for the visual assembly: while a chassis action executes,
# rounds only read the status report and odometry and reuse the last accepted
# readings for the stationary devices. A full round runs at least every
# _FULL_ROUND_INTERVAL_S, well below feedback_timeout_s, so the expiry chain
# over the oldest device sample never trips.
_BASE_ROUND_DEVICES = ("start", "odom")
_FULL_ROUND_INTERVAL_S = 2.0


class SessionBackend(Protocol):
    """One connection. Calls must honor timeouts and support concurrent stop and monitoring."""

    def connect(self, session_id: str, timeout_s: float) -> None: ...
    def feedback(self, timeout_s: float,
                 devices: Collection[str] | None = None) -> RobotFeedback: ...
    def acquire(self, timeout_s: float) -> None:
        """Return only on exclusive acquisition. Roll back partial acquisitions on failure."""
        ...
    def heartbeat(self, timeout_s: float) -> None:
        """Raise on any failure to verify current ownership. Never take over."""
        ...
    def stop_device(self, device: Device, timeout_s: float) -> DeviceStop:
        """Use an independent stop path. Confirmation requires measured feedback."""
        ...
    def release(self, timeout_s: float) -> None: ...
    def close(self, timeout_s: float) -> None:
        """Also safe after partial connection. Report incomplete cleanup."""
        ...


@dataclass(frozen=True)
class SupervisionLimits:
    """Seconds on a monotonic clock. Values must come from the deployment or test."""

    heartbeat_s: float
    lease_timeout_s: float
    sample_s: float
    feedback_timeout_s: float
    stop_timeout_s: float
    io_timeout_s: float

    def __post_init__(self) -> None:
        for value in (self.heartbeat_s, self.lease_timeout_s, self.sample_s,
                      self.feedback_timeout_s, self.stop_timeout_s, self.io_timeout_s):
            budget(value)
            if value > TIMEOUT_MAX:
                raise ValueError("timeout_too_large")
        if self.heartbeat_s >= self.lease_timeout_s or self.sample_s >= self.feedback_timeout_s:
            raise ValueError("Monitoring intervals must be shorter than expiry times")


@dataclass(frozen=True)
class SupervisionPolicy:
    """Acceptance rules for one site. Unknown readings never block unless strict.

    With ``measured_only``, only measured bad states block: measured navigation
    or unexpected measured motion, a measured hold at the start, and a measured
    loss of contact during a hold. Unknown standstill, unknown contact and
    unknown health pass — the site keeps human operators present with an
    emergency stop, which this policy relies on and never replaces.
    """

    measured_only: bool = False
    # Optional in-memory site check on each fresh sample. Must not perform I/O.
    check_load: Callable[[RobotFeedback], None] | None = None
    # A verified transport checkpoint starts loaded. All normal tasks start empty.
    check_initial_load: Callable[[RobotFeedback], None] | None = None

    def verify_initial_load(self, state: RobotFeedback) -> None:
        if self.check_initial_load is not None:
            self.check_initial_load(state)
            if self.check_load is not None:
                self.check_load(state)
        elif not self.accepts_empty(state):
            raise RobotError("unverified_initial_state")

    def accepts_health(self, state: RobotFeedback) -> bool:
        if state.health != "UNKNOWN" or not self.measured_only:
            return state.health == "OK"
        devices = (*state.arms.values(), *state.grippers.values(), state.base, state.lift, state.head)
        return all(d.health != "FAULT" for d in devices)

    def accepts_idle(self, state: RobotFeedback) -> bool:
        if not self.measured_only:
            return state.strictly_stationary
        devices = (*state.arms.values(), *state.grippers.values(), state.base, state.lift, state.head)
        return state.base.is_navigating is not True and not any(d.is_moving is True for d in devices)

    def accepts_empty(self, state: RobotFeedback) -> bool:
        if not self.measured_only:
            return state.empty_grippers
        return all(g.contact != "CANDIDATE" for g in state.grippers.values())

    def accepts_contact(self, state: RobotFeedback, arm: Arm) -> bool:
        contact = state.grippers[arm].contact
        return contact != "NONE" if self.measured_only else contact == "CANDIDATE"


@dataclass(frozen=True)
class SessionStatus:
    """Local supervision state for display. Reading it never calls the driver."""

    phase: SessionPhase
    motion: MotionState
    device: Device | None
    request_id: str | None
    connected: bool
    lease_active: bool
    heartbeat_age_s: float | None


class SupervisedSession:
    """Owner-side component for a staged runtime. Enter read-only, explicitly acquire once."""

    def __init__(
        self, backend: SessionBackend, limits: SupervisionLimits, *,
        policy: SupervisionPolicy = SupervisionPolicy(),
        clock: Callable[[], float] = monotonic,
        split_base_reads: bool = False,
    ) -> None:
        self.session_id = uuid4().hex
        self._backend = backend
        self._limits = limits
        self._policy = policy
        self._clock = clock
        self._split = split_base_reads
        self._last_full_round = 0.0
        self._control = ControlManager(self.session_id, clock=clock)
        self._opened = False
        self._connected = False
        self._last_pulse: float | None = None
        self._closed = False
        self._attempted = False
        self._leased = False
        # A route or manual pour can lend the console while retaining the stage reservation.
        self._lease_gap: ActionContext | None = None
        self._heartbeat_lock = Lock()
        self._ready = False
        self._lease_until = self._feedback_until = 0.0
        self._feedback: RobotFeedback | None = None
        self._rejected_hold: tuple[RobotFeedback, Arm] | None = None
        # Serialize acquisition through acceptance. The watchdog and stop path never wait on this lock.
        self._feedback_lock = Lock()
        self._quit = Event()
        self._workers: list[Thread] = []
        self._stopping = False
        self._step: Event | None = None
        self._stopped = Event()
        self._result: StopResult | None = None
        self.cleanup_errors: list[Exception] = []

    @property
    def motion_state(self) -> MotionState:
        return self._control.motion_state

    @property
    def status(self) -> SessionStatus:
        with self._control.lock:
            now = self._clock()
            active = self._control.active
            return SessionStatus(
                self._control.grant.phase, self.motion_state, self._control.active_device,
                active.request_id if active else None,
                self._connected and not self._closed,
                self._leased and self._lease_gap is None and not self._quit.is_set() and now < self._lease_until,
                None if self._last_pulse is None else max(0.0, now - self._last_pulse),
            )

    @property
    def accepted_feedback(self) -> RobotFeedback:
        """Last round accepted by supervision, without polling or waiting for SDK I/O."""
        with self._control.lock:
            self.check()
            if self._feedback is None:
                raise RobotError("missing_feedback")
            return self._feedback

    @property
    def rejected_hold(self) -> tuple[RobotFeedback, Arm] | None:
        """Diagnostic only. Keep rejected samples separate from accepted feedback."""
        with self._control.lock:
            return self._rejected_hold

    def _record_hold_failure(self, state: RobotFeedback) -> None:
        grant = self._control.grant
        if self._rejected_hold is None and grant.phase in ("pour", "paused") and grant.arm is not None:
            self._rejected_hold = (state, grant.arm)

    @property
    def stop_result(self) -> StopResult | None:
        with self._control.lock:
            return self._result

    def wait_for_stop(self, timeout_s: float) -> StopResult | None:
        """Observe background faults without requesting a stop or blocking device workers."""
        budget(timeout_s)
        if not self._stopped.wait(min(timeout_s, TIMEOUT_MAX)):
            return None
        return self.stop_result

    def __enter__(self) -> SupervisedSession:  # noqa: PYI034 - Python 3.10, no typing.Self
        if self._opened or self._closed:
            raise RobotError("session_already_used")
        self._opened = True
        try:
            self._backend.connect(self.session_id, self._limits.io_timeout_s)
            self._connected = True
            self.preflight()
        except BaseException:
            self._cleanup()
            raise
        return self

    def preflight(self) -> RobotFeedback:
        if not self._opened or self._closed or self._ready:
            raise RobotError("not_in_preflight")
        state = self._backend.feedback(self._limits.io_timeout_s)
        self._accept(state)
        if not self._policy.accepts_idle(state):
            raise RobotError("unverified_initial_state")
        self._policy.verify_initial_load(state)
        return state

    def acquire(self) -> ControlManager:
        """Called once by the owner thread. Share this manager with all staged views."""
        if not self._opened or self._closed or self._attempted:
            raise RobotError("invalid_acquisition")
        self._attempted = True
        self._backend.acquire(self._limits.io_timeout_s)
        self._leased = True
        try:
            self._pulse()
            self.preflight()
            if fault := self._fault():
                raise ConnectionLost(fault)
            self._ready = True
            for name, interval, check in (
                ("lease", self._limits.heartbeat_s, self._pulse),
                ("feedback", self._limits.sample_s, self._sample),
                ("watchdog", min(self._limits.heartbeat_s, self._limits.sample_s), self.check),
            ):
                worker = Thread(target=self._monitor, args=(name, interval, check), daemon=True,
                                name=f"robot-{name}")
                worker.start()
                self._workers.append(worker)
        except BaseException:
            self._stop("initialization_failed", fault=True)
            self._cleanup()
            raise
        return self._control

    def console_handoff(self, ctx: ActionContext, *, acquire: bool, change: Callable[[], None]) -> None:
        """Serialize lease changes with heartbeat, never with feedback, expiry or stop."""
        with self._heartbeat_lock:
            with self._control.lock:
                self.check()
                device = self._control.active_device
                route = ctx.phase in ("grasp", "reset") and device == "base"
                pour = ctx.phase == "pour" and device == f"{self._control.grant.arm}_arm"
                if (self._control.active is not ctx or not (route or pour)
                        or self.motion_state != "EXECUTING" or self._step is not None
                        or self._lease_gap is not (ctx if acquire else None)):
                    raise RobotError("invalid_console_handoff")
                if not acquire:
                    # Even a lost release reply invalidates local write authority.
                    self._lease_gap = ctx
                    self._last_pulse = None
            change()
            self.check()
            if acquire:
                # Establish a fresh deadline with the new token before allowing motion.
                self._send_pulse(resuming=ctx)

    def _pulse(self) -> None:
        with self._heartbeat_lock:
            if self._lease_gap is None and not self._quit.is_set():
                self._send_pulse()

    def _send_pulse(self, *, resuming: ActionContext | None = None) -> None:
        started = self._clock()
        self._backend.heartbeat(min(self._limits.io_timeout_s, self._limits.lease_timeout_s))
        with self._control.lock:
            now = self._clock()
            until = started + self._limits.lease_timeout_s
            if now >= until or (self._ready and resuming is None and now >= self._lease_until):
                raise ConnectionLost("lease_expired")
            if resuming is not None:
                self.check()
                if self._control.active is not resuming:
                    raise RobotError("action_interrupted")
                self._lease_gap = None
            self._lease_until = until
            self._last_pulse = now

    def _round_devices(self) -> Collection[str] | None:
        """Split chassis rounds when enabled: status and odometry only during a
        base action, with a full round at least every _FULL_ROUND_INTERVAL_S."""
        if not self._split:
            return None
        with self._control.lock:
            base_driving = (self._control.motion_state == "EXECUTING"
                            and self._control.active_device == "base")
        if not base_driving:
            return None
        if self._clock() - self._last_full_round >= _FULL_ROUND_INTERVAL_S:
            self._last_full_round = self._clock()
            return None
        return _BASE_ROUND_DEVICES

    def sample(self, timeout_s: float) -> RobotFeedback:
        """Read one accepted sample synchronously, alongside the monitor threads."""
        budget(timeout_s)
        if not self._opened or self._closed:
            raise RobotError("not_in_session")
        end = self._clock() + timeout_s
        if not self._feedback_lock.acquire(timeout=min(timeout_s, TIMEOUT_MAX)):
            raise RobotTimeout("feedback_timeout")
        try:
            remaining = end - self._clock()
            if remaining <= 0:
                raise RobotTimeout("feedback_timeout")
            return self._accept(self._backend.feedback(
                min(remaining, self._limits.io_timeout_s), devices=self._round_devices()))
        finally:
            self._feedback_lock.release()

    def _accept(self, state: RobotFeedback) -> RobotFeedback:
        devices = {
            "left_arm": state.arms["left"], "right_arm": state.arms["right"],
            "left_gripper": state.grippers["left"], "right_gripper": state.grippers["right"],
            "base": state.base, "lift": state.lift, "head": state.head,
        }
        stamps = [state.sampled_at_s, *(device.sampled_at_s for device in devices.values())]
        with self._control.lock:
            now = self._clock()
            until = min(stamps) + self._limits.feedback_timeout_s
            if state.session_id != self.session_id or not self._policy.accepts_health(state):
                raise RobotError("unverified_feedback")
            if self._feedback is not None and state.sample_seq <= self._feedback.sample_seq:
                raise RobotError("replayed_feedback")
            if max(stamps) > now or now >= until or (self._ready and now >= self._feedback_until):
                raise ConnectionLost("feedback_expired")
            if self._ready:
                moving = self._control.active_device if self.motion_state == "EXECUTING" else None
                if self._policy.measured_only:
                    if state.base.is_navigating is True or any(
                        d.is_moving is True and name != moving for name, d in devices.items()
                    ):
                        self._record_hold_failure(state)
                        raise RobotError("unverified_motion")
                elif state.base.is_navigating is not False or any(
                    d.is_moving is None or (d.is_moving and name != moving) for name, d in devices.items()
                ):
                    self._record_hold_failure(state)
                    raise RobotError("unverified_motion")
                grant = self._control.grant
                if (grant.phase in ("paused", "pour") and grant.arm is not None
                        and not self._policy.accepts_contact(state, grant.arm)):
                    self._record_hold_failure(state)
                    raise RobotError("hold_lost")
                if self._policy.check_load is not None:
                    try:
                        self._policy.check_load(state)
                    except RobotError:
                        self._record_hold_failure(state)
                        raise
            self._feedback, self._feedback_until = state, until
            return state

    def _sample(self) -> None:
        with self._feedback_lock:
            self._accept(self._backend.feedback(
                min(self._limits.io_timeout_s, self._limits.feedback_timeout_s),
                devices=self._round_devices()))

    def _monitor(self, name: str, interval: float, check: Callable[[], None]) -> None:
        while not self._quit.wait(interval):
            try:
                check()
            except Exception as exc:  # noqa: BLE001 - any driver failure revokes the lease
                with self._control.lock:
                    if not self._quit.is_set() and self._control.grant.phase != "finished":
                        reason = exc.args[0] if isinstance(exc, RobotError) and exc.args else None
                        self._begin_stop(reason if isinstance(reason, str) and reason.strip()
                                         else name + "_failed", fault=True)
                return

    def _fault(self) -> str | None:
        now = self._clock()
        if self._lease_gap is None and now >= self._lease_until:
            return "lease_expired"
        if now >= self._feedback_until:
            return "feedback_expired"
        active = self._control.active
        if active is not None and now >= active.deadline:
            return "action_timeout"
        return None

    def check(self) -> None:
        """Check freshness from both the watchdog and the command admission path."""
        with self._control.lock:
            if not self._ready or self._quit.is_set() or self._control.grant.phase == "finished":
                raise RobotError("inactive_session")
            if fault := self._fault():
                self._begin_stop(fault, fault=True)
                if fault == "action_timeout":
                    raise RobotTimeout(fault)
                raise ConnectionLost(fault)

    def run_step(self, ctx: ActionContext, enqueue: Callable[[], Future[_T]]) -> _T:
        """Run one approved segment. Only nonblocking submission is serialized with revocation.

        The owner first reserves the request with ControlManager.check(submit=True).
        It completes the request after checking the final measured result. Never pass
        a synchronous SDK call as enqueue or let the driver queue subsequent segments.
        """
        control = self._control
        done = Event()
        with control.lock:
            self.check()
            if control.active is not ctx or self._step is not None:
                raise RobotError("inactive_or_busy_request")
            if control.motion_state == "VALIDATING":
                control.dispatch(ctx)
            try:
                pending = enqueue()
                pending.add_done_callback(lambda _: done.set())
                self._step = done
            except BaseException:
                self._begin_stop("submission_failed", fault=True)
                raise
        try:
            if not done.wait(max(0.0, ctx.deadline - self._clock())):
                raise RobotTimeout("action_timeout")
            with control.lock:
                if self._quit.is_set() or control.active is not ctx:
                    raise RobotError("action_interrupted")
                self.check()
            return pending.result(timeout=0)
        except BaseException as exc:
            with control.lock:
                if not self._stopping:
                    self._begin_stop("action_timeout" if isinstance(exc, RobotTimeout)
                                     else "action_failed", fault=True)
            raise
        finally:
            with control.lock:
                self._step = None

    def stop(self, *, reason: str) -> StopResult:
        return self._stop(reason, fault=False)

    def _begin_stop(self, reason: str, *, fault: bool) -> None:
        """Called with the control lock held. The first caller owns the stop reason."""
        if self._stopping:
            return
        control = self._control
        if not self._leased or control.grant.phase == "finished":
            raise RobotError("inactive_session")
        active = control.active
        self._stopping = True
        control.revoke()
        self._quit.set()
        if self._step is not None:
            self._step.set()
        if self._lease_gap is not None:
            # Never issue a stop under a different operator's lease.
            self._stop_unavailable(reason, active)
            return
        try:
            Thread(target=self._collect, args=(reason, active, fault), daemon=True,
                   name="robot-stop").start()
        except RuntimeError:
            self._stop_unavailable(reason, active)

    def _stop_unavailable(self, reason: str, active: ActionContext | None) -> None:
        message = ("No confirmed console lease during handoff" if self._lease_gap is not None
                   else "Stop worker could not collect evidence")
        failure = Failure("stop_unavailable", message)
        evidence = dict.fromkeys(get_args(Device), DeviceStop(False, None, failure))
        self._result = StopResult(self.session_id, reason, evidence, active.request_id if active else None)
        self._control.stopped(confirmed=False)
        self._stopped.set()

    def _collect(self, reason: str, active: ActionContext | None, fault: bool) -> None:
        try:
            result = collect_stop(
                self._backend.stop_device, session_id=self.session_id, reason=reason,
                request_id=active.request_id if active else None, timeout_s=self._limits.stop_timeout_s,
            )
        except Exception:  # noqa: BLE001 - always unblock concurrent stop callers
            with self._control.lock:
                self._stop_unavailable(reason, active)
            return
        with self._control.lock:
            self._result = result
            self._control.stopped(confirmed=result.confirmed, outcome_unknown=fault)
            self._stopped.set()

    def _stop(self, reason: str, *, fault: bool) -> StopResult:
        text(reason, "reason")
        with self._control.lock:
            self._begin_stop(reason, fault=fault)
        self._stopped.wait()
        assert self._result is not None
        return self._result

    def _cleanup(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._quit.set()
        deadline = monotonic() + self._limits.io_timeout_s
        for worker in self._workers:
            worker.join(max(0.0, deadline - monotonic()))
            if worker.is_alive():
                self.cleanup_errors.append(RobotError(f"{worker.name}_still_running"))
        for operation in ([self._backend.release] if self._leased else []) + [self._backend.close]:
            try:
                operation(self._limits.io_timeout_s)
            except Exception as exc:  # noqa: BLE001 - attempt every cleanup operation
                self.cleanup_errors.append(exc)
        self._leased = False

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            if self._leased and self._control.grant.phase != "finished":
                self._stop("session_exit", fault=exc is not None)
        finally:
            self._cleanup()
        if exc is None:
            if self._result is not None and not self._result.confirmed:
                raise StopUnconfirmed("stop_unconfirmed")
            if self.cleanup_errors:
                raise self.cleanup_errors[0]
