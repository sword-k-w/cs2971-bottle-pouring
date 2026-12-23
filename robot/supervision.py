"""Session ownership and independent supervision for an injected device adapter."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
import logging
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
from .types import ActionContext, Arm, MotionState

_T = TypeVar("_T")
_TRACE = logging.getLogger(__name__)


class SessionBackend(Protocol):
    """One connection. Calls must honor timeouts and support concurrent stop and monitoring."""

    def connect(self, session_id: str, timeout_s: float) -> None: ...
    def feedback(self, timeout_s: float) -> RobotFeedback: ...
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


class ManualHoldMonitor(Protocol):
    """Check an operator-supplied grip on each grasp sample, including before acquisition."""

    arm: Arm

    def check(self, state: RobotFeedback) -> None:
        """Raise on an invalid grip. Must not perform I/O or wait under the control lock."""
        ...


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
    # Only for a supervised test that starts with an already grasped object.
    manual_hold: ManualHoldMonitor | None = None


class SupervisedSession:
    """Owner-side component for a staged runtime. Enter read-only, explicitly acquire once."""

    def __init__(
        self, backend: SessionBackend, limits: SupervisionLimits, *,
        policy: SupervisionPolicy = SupervisionPolicy(),
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self.session_id = uuid4().hex
        self._backend = backend
        self._limits = limits
        self._policy = policy
        self._clock = clock
        self._control = ControlManager(self.session_id, clock=clock)
        self._opened = False
        self._closed = False
        self._attempted = False
        self._leased = False
        self._ready = False
        self._lease_until = self._feedback_until = 0.0
        self._feedback: RobotFeedback | None = None
        # Serialize acquisition through acceptance. The watchdog and stop path never wait on this lock.
        self._feedback_lock = Lock()
        self._rejected_sample: RobotFeedback | None = None
        self._quit = Event()
        self._workers: list[Thread] = []
        self._stopping = False
        self._step: Event | None = None
        self._navigation: ActionContext | None = None
        self._stopped = Event()
        self._result: StopResult | None = None
        self.cleanup_errors: list[Exception] = []

    @property
    def motion_state(self) -> MotionState:
        return self._control.motion_state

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
        if self._initial_unverified(state):
            raise RobotError("unverified_initial_state")
        return state

    def _initial_unverified(self, state: RobotFeedback) -> bool:
        if not self._policy.measured_only:
            return not state.stationary or not state.empty_grippers
        devices = (*state.arms.values(), *state.grippers.values(), state.base, state.lift, state.head)
        return (state.base.is_navigating is True
                or any(d.is_moving is True for d in devices)
                or (self._policy.manual_hold is None
                    and any(g.contact == "CANDIDATE" for g in state.grippers.values())))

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

    def _pulse(self) -> None:
        started = self._clock()
        self._backend.heartbeat(min(self._limits.io_timeout_s, self._limits.lease_timeout_s))
        with self._control.lock:
            now = self._clock()
            until = started + self._limits.lease_timeout_s
            if now >= until or (self._ready and now >= self._lease_until):
                raise ConnectionLost("lease_expired")
            self._lease_until = until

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
            return self._accept(self._backend.feedback(min(remaining, self._limits.io_timeout_s)))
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
            if state.session_id != self.session_id or state.health != "OK":
                raise RobotError("unverified_feedback")
            if self._feedback is not None and state.sample_seq <= self._feedback.sample_seq:
                raise RobotError("replayed_feedback")
            if max(stamps) > now or now >= until or (self._ready and now >= self._feedback_until):
                raise ConnectionLost("feedback_expired")
            hold = self._policy.manual_hold
            if hold is not None and self._control.grant.phase == "grasp":
                if (state.base.is_moving is not False or state.base.is_navigating is not False
                        or state.grippers[hold.arm].contact == "NONE"):
                    raise RobotError("unverified_manual_hold")
                hold.check(state)
            if self._ready:
                moving = self._control.active_device if self.motion_state == "EXECUTING" else None
                navigating = (moving == "base" and self._navigation is not None
                              and self._control.active is self._navigation)
                if self._policy.measured_only:
                    if (state.base.is_navigating is True and not navigating) or any(
                        d.is_moving is True and name != moving for name, d in devices.items()
                    ):
                        raise RobotError("unverified_motion")
                elif (state.base.is_navigating is None
                      or (state.base.is_navigating and not navigating)) or any(
                    d.is_moving is None or (d.is_moving and name != moving) for name, d in devices.items()
                ):
                    raise RobotError("unverified_motion")
                grant = self._control.grant
                if grant.phase in ("paused", "pour") and grant.arm is not None:
                    contact = state.grippers[grant.arm].contact
                    lost = contact == "NONE" if self._policy.measured_only else contact != "CANDIDATE"
                    if lost:
                        raise RobotError("hold_lost")
            self._feedback, self._feedback_until = state, until
            return state

    def _sample(self) -> None:
        with self._feedback_lock:
            state = self._backend.feedback(min(self._limits.io_timeout_s, self._limits.feedback_timeout_s))
            try:
                self._accept(state)
            except RobotError:
                # Only the feedback worker uses this sample. Never publish it as accepted.
                self._rejected_sample = state
                raise

    def _monitor(self, name: str, interval: float, check: Callable[[], None]) -> None:
        while not self._quit.wait(interval):
            try:
                check()
            except Exception as exc:  # noqa: BLE001 - any driver failure revokes the lease
                with self._control.lock:
                    if self._quit.is_set() or self._control.grant.phase == "finished":
                        return  # check() already reported expiry, or another stop won.
                    detail = exc.args[0] if isinstance(exc, RobotError) and exc.args else None
                    reason = detail if isinstance(detail, str) and detail.strip() else name + "_failed"
                    device = self._control.active_device
                    self._begin_stop(reason, fault=True)
                # Start the stop before doing any log I/O. Preserve SDK exceptions
                # even when the public stop reason is just feedback_failed/lease_failed.
                _TRACE.debug("[监督中断] 设备=%s 原因=%s 异常=%s 详情=%s",
                             device, reason, type(exc).__name__, exc)
                state = self._rejected_sample if name == "feedback" else None
                if state is not None:
                    _TRACE.debug(
                        "[异常反馈] 序号=%d 健康=%s is_moving=%s is_navigating=%s "
                        "left=%.3f rad (%s) right=%.3f rad (%s)",
                        state.sample_seq, state.health, state.base.is_moving, state.base.is_navigating,
                        state.grippers["left"].opening_rad, state.grippers["left"].contact,
                        state.grippers["right"].opening_rad, state.grippers["right"].contact,
                    )
                return

    def _fault(self) -> str | None:
        now = self._clock()
        if now >= self._lease_until:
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
            fault = self._fault()
            if not fault:
                return
            device = self._control.active_device
            active = self._control.active
            feedback_until, lease_until = self._feedback_until, self._lease_until
            self._begin_stop(fault, fault=True)
        # The watchdog and command thread both call check(). Whichever detected
        # expiry revoked the request already, so _monitor will not log it again.
        exc = RobotTimeout(fault) if fault == "action_timeout" else ConnectionLost(fault)
        now = self._clock()
        _TRACE.debug("[监督中断] 设备=%s 原因=%s 异常=%s 反馈剩余=%.3fs 控制权剩余=%.3fs 动作剩余=%s",
                     device, fault, type(exc).__name__, feedback_until - now,
                     lease_until - now, f"{active.deadline - now:.3f}s" if active else "无")
        raise exc

    def run_step(self, ctx: ActionContext, enqueue: Callable[[], Future[_T]], *,
                 navigation: bool = False) -> _T:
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
            if navigation and control.active_device == "base":
                self._navigation = ctx
            try:
                pending = enqueue()
                pending.add_done_callback(lambda _: done.set())
                self._step = done
            except BaseException:
                self._navigation = None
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
                self._navigation = None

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
        try:
            Thread(target=self._collect, args=(reason, active, fault), daemon=True,
                   name="robot-stop").start()
        except RuntimeError:
            self._stop_unavailable(reason, active)

    def _stop_unavailable(self, reason: str, active: ActionContext | None) -> None:
        failure = Failure("stop_unavailable", "Stop worker could not collect evidence")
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
