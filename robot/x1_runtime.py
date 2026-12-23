"""Staged runtime device layer over a supervised X1 connection.

``X1Runtime`` implements the public [StagedRuntime](interfaces.py) protocols
against one ``X1Connection`` plus [SupervisedSession](supervision.py), so
business modules drive the real robot through the same interfaces they use
against the mock. Everything here is offline-verified with a fake connection;
no SDK is imported or executed.

- One action is one blocking SDK command under ``SupervisedSession.run_step``.
  Trajectories move point by point: each joint target is commanded, then the
  measured arrival is verified against the commanded joints before the next
  point. Cartesian paths use an injected inverse-kinematics callable.
- Results follow the measured-only policy: a command that returned successfully
  and whose arrival was verified succeeds even when standstill stays unknown.
  Failures already start the session stop; they surface as ``UNKNOWN`` results
  carrying the driver error.
- Observations sample accepted feedback and read each frame separately; a
  required frame that cannot be read fails the capture instead of fabricating
  one.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import degrees, isfinite
from time import monotonic, sleep
from types import TracebackType
from typing import Generic, Literal, TypeVar, cast

from ._checks import finite, text, vector
from .base_velocity import VelocityBase, VelocityGuard
from .control import ControlManager, Grant, budget
from .errors import ObservationError, RobotError, RobotTimeout, StopUnconfirmed
from .feedback import (
    ArmState,
    BaseState,
    DeviceState,
    GripperState,
    HeadState,
    LiftState,
    Observation,
    RobotFeedback,
)
from .interfaces import ArmRobot, Robot, RobotView
from .results import (
    Device,
    ExecutionResult,
    Failure,
    StopResult,
    TrajectoryResult,
    ValidationResult,
)
from .stopping import collect_stop
from .supervision import SupervisedSession, SupervisionLimits, SupervisionPolicy
from .trajectory import CartesianPoint, JointPoint, JointTrajectory, Trajectory
from .types import ActionContext, Arm, JointPositions, MotionState, Pose, SessionPhase, Vector3
from .x1_backend import X1Backend, X1Connection
from .x1_offline import AdapterLimits, PinchPose

_T = TypeVar("_T", bound=DeviceState)
_JOINT_TRACE = logging.getLogger("robot.joints")
InverseKinematics = Callable[[Arm, Pose, JointPositions], JointPositions]


@dataclass(frozen=True)
class X1RuntimeConfig:
    """Site values for one live runtime. Fill in real numbers on site."""

    calibration_id: str
    arrival_tolerance_rad: float
    closed_opening_rad: float

    def __post_init__(self) -> None:
        text(self.calibration_id, "calibration_id")
        for name, value in (("arrival_tolerance_rad", self.arrival_tolerance_rad),
                            ("closed_opening_rad", self.closed_opening_rad)):
            if type(value) not in (float, int) or not isfinite(value) or value < 0:
                raise ValueError(f"Expected nonnegative {name}")


class X1Runtime:
    """Own one live supervised session. Modules only see the view per transition."""

    mode: Literal["live"] = "live"

    def __init__(
        self, connection: X1Connection, *, pinch_pose: PinchPose, ik: InverseKinematics,
        adapter_limits: AdapterLimits, supervision_limits: SupervisionLimits,
        policy: SupervisionPolicy, config: X1RuntimeConfig,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self._connection = connection
        self._clock = clock
        self._config = config
        self._ik = ik
        self._limits = supervision_limits
        self._adapter_limits = adapter_limits
        self._backend = X1Backend(connection, pinch_pose, adapter_limits, clock=clock)
        self._session = SupervisedSession(self._backend, supervision_limits, policy=policy,
                                          clock=clock)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="x1-step")
        self._control: ControlManager | None = None

    def __enter__(self) -> X1Runtime:  # noqa: PYI034 - Python 3.10, no typing.Self
        self._session.__enter__()
        self._control = self._session.acquire()  # cleans up on failure
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        try:
            self._session.__exit__(exc_type, exc, traceback)
        finally:
            self._pool.shutdown(wait=True)

    @property
    def _control_manager(self) -> ControlManager:
        if self._control is None:
            raise RobotError("not_entered")
        return self._control

    @property
    def motion_state(self) -> MotionState:
        return self._session.motion_state

    @property
    def session_id(self) -> str:
        return self._session.session_id

    @property
    def handoff_id(self) -> str | None:
        return self._control_manager.grant.handoff_id

    @property
    def phase(self) -> SessionPhase:
        return self._control_manager.grant.phase

    def stop(self, *, reason: str) -> StopResult:
        return self._session.stop(reason=reason)

    def wait_for_stop(self, timeout_s: float) -> StopResult | None:
        """Observe background faults without requesting a stop."""
        return self._session.wait_for_stop(timeout_s)

    def grasp(self) -> Robot:
        grant = self._control_manager.grant
        if grant.phase != "grasp":
            raise RobotError("grasp_control_required")
        return _Robot(self, grant)

    def _verify_hold(self, arm: Arm) -> None:
        state = self._session.sample(self._limits.io_timeout_s)
        devices = (*state.arms.values(), *state.grippers.values(), state.base, state.lift, state.head)
        if (arm not in ("left", "right") or state.grippers[arm].contact == "NONE"
                or state.base.is_navigating is True or any(d.is_moving is True for d in devices)):
            raise RobotError("unverified_hold")

    def handoff(self, *, arm: Arm, handoff_id: str, observation_id: str) -> ArmRobot:
        """The owner verified the report; unknown contact passes under the policy."""
        self._verify_hold(arm)
        with self._control_manager.lock:
            grant = self._control_manager.transfer(self._control_manager.grant, "pour",
                                                   handoff_id=handoff_id, arm=arm,
                                                   observation_id=observation_id)
            return _ArmRobot(self, grant)

    def _transfer_hold(self, phase: SessionPhase) -> Grant:
        grant = self._control_manager.grant
        if grant.arm is None:
            raise RobotError("missing_handoff")
        self._verify_hold(grant.arm)
        with self._control_manager.lock:
            return self._control_manager.transfer(grant, phase)

    def pause(self) -> RobotView:
        return _View(self, self._transfer_hold("paused"))

    def resume(self) -> ArmRobot:
        return _ArmRobot(self, self._transfer_hold("pour"))

    def reset(self) -> Robot:
        return _Robot(self, self._transfer_hold("reset"))

    def finish(self) -> None:
        """Called by the owner after the module confirms a successful reset."""
        state = self._session.sample(self._limits.io_timeout_s)
        with self._control_manager.lock:
            grant = self._control_manager.grant
            if grant.phase != "reset" or grant.arm is None:
                raise RobotError("reset_required")
            if state.grippers[grant.arm].contact == "CANDIDATE":
                raise RobotError("release_unconfirmed")
            self._control_manager.transfer(grant, "finished")

    def _sample(self, grant: Grant, timeout_s: float) -> RobotFeedback:
        budget(timeout_s)
        started = self._clock()
        with self._control_manager.lock:
            self._control_manager.require(grant)
        state = self._session.sample(timeout_s)
        if self._clock() - started > timeout_s:
            raise RobotTimeout("state_timeout")
        return state

    def _observe(
        self, grant: Grant, required: Collection[str], optional: Collection[str], timeout_s: float,
    ) -> Observation:
        budget(timeout_s)
        started = self._clock()
        if isinstance(required, str) or isinstance(optional, str) or set(required) & set(optional):
            raise ObservationError("invalid_sources")
        with self._control_manager.lock:
            self._control_manager.require(grant)
        state = self._session.sample(timeout_s)
        frames = {}
        warnings = []
        for source in sorted(set(required) | set(optional)):
            remaining = timeout_s - (self._clock() - started)
            if remaining <= 0:
                raise RobotTimeout("capture_timeout")
            try:
                frame = self._connection.read_frame(source, remaining)
                if frame.source != source:
                    raise ValueError("frame_source_mismatch")
                frames[source] = frame
            except Exception:  # noqa: BLE001 - one failed frame cannot suppress the capture
                if source in required:
                    raise ObservationError(f"missing_required_source:{source}") from None
                warnings.append(f"missing:{source}")
        if self._clock() - started > timeout_s:
            raise RobotTimeout("capture_timeout")
        with self._control_manager.lock:
            obs_id, seq = self._control_manager.publish(grant)
        return Observation(self._session.session_id, obs_id, seq, state.sampled_at_s,
                           state, frames, self._config.calibration_id, tuple(sorted(warnings)))

    def _execute(
        self, grant: Grant, context: ActionContext, device: Device,
        run: Callable[[], tuple[RobotFeedback, _T]], duration_s: float = 0, *, navigation: bool = False,
    ) -> ExecutionResult[_T]:
        control = self._control_manager
        started = self._clock()
        rid = context.request_id
        with control.lock:
            error = control.check(grant, context, device, duration_s=duration_s, submit=True)
            if error:
                return ExecutionResult[_T](rid, "REJECTED", None, 0, error)
        try:
            _, device_state = self._session.run_step(context, lambda: self._pool.submit(run),
                                                      navigation=navigation)
        except RobotTimeout:
            return ExecutionResult[_T](
                rid, "UNKNOWN", None, self._clock() - started,
                Failure("deadline", "Completion not verified in time"), None)
        except RobotError as exc:
            return ExecutionResult[_T](
                rid, "UNKNOWN", None, self._clock() - started,
                Failure(exc.args[0] if exc.args else "action_failed", str(exc)), None)
        with control.lock:
            control.complete(context)
        return ExecutionResult[_T](rid, "SUCCEEDED", device_state, self._clock() - started)

    def _run_joint_segment(
        self, side: Arm, target: JointPositions, context: ActionContext,
    ) -> RobotFeedback:
        remaining = context.deadline - self._clock()
        if remaining <= 0:
            raise RobotTimeout("deadline")
        self._connection.move_joint(side, target, min(remaining, self._limits.io_timeout_s))
        # Real arms settle after the command; poll measured joints until the
        # target is reached or the request deadline expires.
        while True:
            remaining = context.deadline - self._clock()
            if remaining <= 0:
                raise RobotTimeout("deadline")
            state = self._session.sample(min(remaining, self._limits.io_timeout_s))
            reached = state.arms[side].positions_rad
            if _JOINT_TRACE.isEnabledFor(logging.DEBUG):
                errors = [degrees(q - goal) for q, goal in zip(reached, target)]
                worst = max(range(len(errors)), key=lambda i: abs(errors[i]))
                _JOINT_TRACE.debug(
                    "[反馈] %s 实测°=[%s] [误差]°=[%s] 最大=J%d %.3f° 容差=%.3f° 剩余=%.3fs",
                    side, ", ".join(f"{degrees(q):.3f}" for q in reached),
                    ", ".join(f"{e:+.3f}" for e in errors), worst + 1, abs(errors[worst]),
                    degrees(self._config.arrival_tolerance_rad), context.deadline - self._clock(),
                )
            if all(abs(a - b) <= self._config.arrival_tolerance_rad
                   for a, b in zip(reached, target)):
                return state
            sleep(0.2)

    def _run_trajectory(
        self, grant: Grant, context: ActionContext, trajectory: Trajectory,
    ) -> tuple[RobotFeedback, int]:
        state = self._session.sample(self._limits.io_timeout_s)
        current = state.arms[trajectory.arm].positions_rad
        last = 0
        points = cast(tuple[JointPoint | CartesianPoint, ...], trajectory.points)
        for index, point in enumerate(points[1:], start=1):
            if isinstance(point, JointPoint):
                target = point.positions_rad
            else:
                target = self._ik(trajectory.arm, point.pose, current)
                if not isinstance(target, tuple) or len(target) != 6 or \
                        any(type(v) not in (float, int) for v in target):
                    raise RobotError("invalid_ik")
            for value, lower, upper in zip(target, self._adapter_limits.joint_lower,
                                           self._adapter_limits.joint_upper):
                if not (lower <= value <= upper):
                    raise RobotError("invalid_ik")
            state = self._run_joint_segment(trajectory.arm, target, context)
            current = state.arms[trajectory.arm].positions_rad
            last = index
        return state, last


class _View:
    mode: Literal["live"] = "live"

    def __init__(self, runtime: X1Runtime, grant: Grant) -> None:
        self._runtime = runtime
        self._grant = grant
        self.arm = _Sides(self, lambda state: state.arms)
        self.gripper = _Sides(self, lambda state: state.grippers)
        self.lift = _Reader(self, lambda state: state.lift)
        self.base = _Reader(self, lambda state: state.base)
        self.head = _Reader(self, lambda state: state.head)

    @property
    def session_id(self) -> str:
        return self._grant.session_id

    @property
    def phase(self) -> SessionPhase:
        return self._grant.phase

    @property
    def handoff_id(self) -> str | None:
        return self._grant.handoff_id

    @property
    def observation_id(self) -> str | None:
        with self._runtime._control_manager.lock:
            self._runtime._control_manager.require(self._grant)
            return self._runtime._control_manager.observation_id

    def confirms_observation(self, observation_id: str) -> bool:
        return self._runtime._control_manager.confirms_observation(self._grant, observation_id)

    def get_state(self, *, timeout_s: float) -> RobotFeedback:
        return self._runtime._sample(self._grant, timeout_s)

    def get_observation(
        self, *, required: Collection[str], optional: Collection[str] = (), timeout_s: float,
    ) -> Observation:
        return self._runtime._observe(self._grant, required, optional, timeout_s)

    def stop(self) -> None:
        with self._runtime._control_manager.lock:
            if self._runtime.phase != "stopped":
                self._runtime._control_manager.require(self._grant)
        if not self._runtime.stop(reason="module_stop").confirmed:
            raise StopUnconfirmed("stop_unconfirmed")


class _ArmRobot(_View):
    arm: _Arm

    def __init__(self, runtime: X1Runtime, grant: Grant) -> None:
        super().__init__(runtime, grant)
        self.arm = _Arm(self, lambda state: state.arms)

    def create_action_context(
        self, *, observation_id: str, timeout_s: float, capture_seq: int | None = None,
    ) -> ActionContext:
        return self._runtime._control_manager.issue(
            self._grant, observation_id=observation_id, timeout_s=timeout_s, capture_seq=capture_seq,
        )


class _Robot(_ArmRobot):
    gripper: _Gripper
    lift: _Lift
    head: _Head
    base: _Base

    def __init__(self, runtime: X1Runtime, grant: Grant) -> None:
        super().__init__(runtime, grant)
        self.gripper = _Gripper(self, lambda state: state.grippers)
        self.lift = _Lift(self, lambda state: state.lift)
        self.base = _Base(self, lambda state: state.base)
        self.head = _Head(self, lambda state: state.head)


class _Reader(Generic[_T]):
    def __init__(self, view: _View, select: Callable[[RobotFeedback], _T]) -> None:
        self._view, self._select = view, select

    def get_state(self) -> _T:
        return self._select(self._view.get_state(timeout_s=1))


class _Sides(Generic[_T]):
    def __init__(self, view: _View, select: Callable[[RobotFeedback], Mapping[Arm, _T]]) -> None:
        self._view, self._select = view, select

    def get_state(self, arm: Arm) -> _T:
        return self._select(self._view.get_state(timeout_s=1))[arm]


class _Arm(_Sides[ArmState]):
    def _device(self, arm: Arm) -> Device:
        return "left_arm" if arm == "left" else "right_arm"

    def move_joints(
        self, arm: Arm, target: JointPositions, *, speed_rad_s: float, context: ActionContext,
        monitor: Callable[[RobotFeedback], None],
    ) -> ExecutionResult[ArmState]:
        runtime = self._view._runtime
        vector(target, 6, "target")
        finite(speed_rad_s, "speed_rad_s")
        limits = runtime._adapter_limits
        if (arm not in ("left", "right") or speed_rad_s <= 0
                or any(not lo <= q <= hi for q, lo, hi in
                       zip(target, limits.joint_lower, limits.joint_upper, strict=True))):
            raise RobotError("invalid_joint_target")

        def budget_s() -> float:
            runtime._session.check()
            remaining = context.deadline - runtime._clock()
            if remaining <= 0:
                raise RobotTimeout("deadline")
            return min(remaining, runtime._limits.io_timeout_s)

        def run() -> tuple[RobotFeedback, ArmState]:
            before = runtime._session.sample(budget_s())
            monitor(before)
            start = before.arms[arm]
            if start.is_moving is True:
                raise RobotError("arm_not_stopped")
            duration = max(abs(q - t) for q, t in zip(start.positions_rad, target)) / speed_rad_s
            if runtime._clock() + duration >= context.deadline:
                raise RobotTimeout("deadline")
            job = runtime._connection.start_joint_job(arm, target, speed_rad_s, budget_s())
            consecutive = 0
            while True:
                done = runtime._connection.joint_job_done(job, budget_s())
                state = runtime._session.sample(budget_s())
                monitor(state)
                measured = state.arms[arm]
                errors = tuple(q - t for q, t in zip(measured.positions_rad, target, strict=True))
                tolerance = runtime._config.arrival_tolerance_rad
                _JOINT_TRACE.debug(
                    "[反馈] %s 实测°=[%s] [误差]°=[%s] 容差=%.3f° 剩余=%.3fs",
                    arm, ", ".join(f"{degrees(q):.3f}" for q in measured.positions_rad),
                    ", ".join(f"{degrees(e):+.3f}" for e in errors),
                    degrees(tolerance), context.deadline - runtime._clock(),
                )
                if done and measured.is_moving is not True and max(map(abs, errors)) <= tolerance:
                    consecutive += 1
                    if consecutive == 2:
                        return state, measured
                else:
                    consecutive = 0
                sleep(0.2)

        return runtime._execute(self._view._grant, context, self._device(arm), run)

    def validate_trajectory(self, trajectory: Trajectory, *, context: ActionContext) -> ValidationResult:
        with self._view._runtime._control_manager.lock:
            error = self._view._runtime._control_manager.check(
                self._view._grant, context, self._device(trajectory.arm),
                duration_s=trajectory.points[-1].time_s,
            )
            if error:
                return ValidationResult(False, error)
        try:
            state = self._view._runtime._session.sample(self._view._runtime._limits.io_timeout_s)
            current = state.arms[trajectory.arm].positions_rad
            if isinstance(trajectory, JointTrajectory):
                start = trajectory.points[0].positions_rad
            else:
                start = self._view._runtime._ik(trajectory.arm, trajectory.points[0].pose, current)
            if any(abs(a - b) > self._view._runtime._config.arrival_tolerance_rad
                   for a, b in zip(start, current)):
                raise ValueError("start_mismatch")
        except (ValueError, RobotError) as exc:
            return ValidationResult(False, Failure("invalid_path", str(exc)), 0)
        return ValidationResult(True)

    def execute_trajectory(self, trajectory: Trajectory, *, context: ActionContext) -> TrajectoryResult:
        progress: list[int] = []

        def run() -> tuple[RobotFeedback, ArmState]:
            state, last = self._view._runtime._run_trajectory(self._view._grant, context, trajectory)
            progress.append(last)
            return state, state.arms[trajectory.arm]

        result = self._view._runtime._execute(self._view._grant, context,
                                              self._device(trajectory.arm), run,
                                              trajectory.points[-1].time_s)
        last = len(trajectory.points) - 1 if result.status == "SUCCEEDED" else \
            (progress[0] if progress else None)
        return TrajectoryResult(result.request_id, result.status, result.state, result.elapsed_s,
                                result.error, result.stop_confirmed, last)


class _Gripper(_Sides[GripperState]):
    def _move(self, arm: Arm, opening: float, ctx: ActionContext) -> ExecutionResult[GripperState]:
        def run() -> tuple[RobotFeedback, GripperState]:
            remaining = ctx.deadline - self._view._runtime._clock()
            if remaining <= 0:
                raise RobotTimeout("deadline")
            self._view._runtime._connection.set_gripper(arm, opening, remaining)
            state = self._view._runtime._session.sample(min(remaining,
                                                            self._view._runtime._limits.io_timeout_s))
            if abs(state.grippers[arm].opening_rad - opening) > \
                    self._view._runtime._config.arrival_tolerance_rad:
                raise RobotError("unverified_gripper")
            return state, state.grippers[arm]

        return self._view._runtime._execute(self._view._grant, ctx,
                                            "left_gripper" if arm == "left" else "right_gripper",
                                            run)

    def open(self, arm: Arm, opening_rad: float, *, context: ActionContext) -> ExecutionResult[GripperState]:
        finite(opening_rad, "opening_rad")
        return self._move(arm, opening_rad, context)

    def close(self, arm: Arm, *, context: ActionContext) -> ExecutionResult[GripperState]:
        return self._move(arm, self._view._runtime._config.closed_opening_rad, context)


class _Lift(_Reader[LiftState]):
    def move_to(self, height_m: float, *, context: ActionContext) -> ExecutionResult[LiftState]:
        finite(height_m, "height_m")

        def run() -> tuple[RobotFeedback, LiftState]:
            remaining = context.deadline - self._view._runtime._clock()
            if remaining <= 0:
                raise RobotTimeout("deadline")
            self._view._runtime._connection.set_lift(height_m, remaining)
            state = self._view._runtime._session.sample(min(remaining,
                                                            self._view._runtime._limits.io_timeout_s))
            if abs(state.lift.height_m - height_m) > self._view._runtime._adapter_limits.lift_tolerance_m:
                raise RobotError("unverified_lift")
            return state, state.lift

        return self._view._runtime._execute(self._view._grant, context, "lift", run)


class _Head(_Reader[HeadState]):
    def move_to(self, *, yaw_rad: float, pitch_rad: float, context: ActionContext) -> ExecutionResult[HeadState]:
        finite(yaw_rad, "yaw_rad")
        finite(pitch_rad, "pitch_rad")

        def run() -> tuple[RobotFeedback, HeadState]:
            remaining = context.deadline - self._view._runtime._clock()
            if remaining <= 0:
                raise RobotTimeout("deadline")
            self._view._runtime._connection.set_head(yaw_rad, pitch_rad, remaining)
            state = self._view._runtime._session.sample(min(remaining,
                                                            self._view._runtime._limits.io_timeout_s))
            if (abs(state.head.yaw_rad - yaw_rad) > self._view._runtime._config.arrival_tolerance_rad
                    or abs(state.head.pitch_rad - pitch_rad)
                    > self._view._runtime._config.arrival_tolerance_rad):
                raise RobotError("unverified_head")
            return state, state.head

        return self._view._runtime._execute(self._view._grant, context, "head", run)


class _Base(_Reader[BaseState]):
    def follow_velocity(
        self, *, context: ActionContext, validate: Callable[[RobotFeedback], None],
        follow: Callable[[VelocityBase, VelocityGuard], None],
    ) -> ExecutionResult[BaseState]:
        """Run one map route with SDK feedback and writes on the current supervised lease."""
        runtime = self._view._runtime
        session = runtime._session

        def sample() -> RobotFeedback:
            session.check()
            remaining = context.deadline - runtime._clock()
            if remaining <= 0:
                raise RobotTimeout("route_timeout")
            state = session.sample(min(remaining, runtime._limits.io_timeout_s))
            if (state.base.velocity_ready is not True or state.base.is_navigating is not False
                    or state.base.is_moving is None):
                raise RobotError("unverified_velocity_feedback")
            validate(state)
            return state

        def motion():
            base = sample().base
            return base.is_moving, base.is_navigating

        def run() -> tuple[RobotFeedback, BaseState]:
            factory = getattr(runtime._connection, "velocity_base", None)
            if factory is None:
                raise RobotError("sdk_velocity_unavailable")
            if sample().base.is_moving:
                raise RobotError("base_not_stopped")
            with VelocityGuard(stop=lambda: session.stop(reason="velocity_timeout"),
                               read_motion=motion, clock=runtime._clock) as guard:
                def check():
                    session.check()
                    guard.check()

                base = factory("sdk", check=check)
                follow(base, guard)
            state = sample()
            if state.base.is_moving:
                raise RobotError("route_stop_unconfirmed")
            return state, state.base

        return runtime._execute(self._view._grant, context, "base", run)

    def follow_route(
        self, points: tuple[Vector3, ...], *, context: ActionContext,
        arrived: Callable[[RobotFeedback], bool],
    ) -> ExecutionResult[BaseState]:
        runtime = self._view._runtime

        def run() -> tuple[RobotFeedback, BaseState]:
            def budget_s() -> float:
                runtime._session.check()
                remaining = context.deadline - runtime._clock()
                if remaining <= 0:
                    raise RobotTimeout("route_timeout")
                return min(remaining, runtime._limits.io_timeout_s)

            before = runtime._session.sample(budget_s())
            if (before.base.odometry is None or before.base.is_moving is not False
                    or before.base.is_navigating is not False):
                raise RobotError("unverified_base")
            # Recheck the caller's grip and route constraints on the dispatch sample.
            if arrived(before):
                raise RobotError("route_start_at_goal")
            runtime._connection.start_route(points, budget_s())
            consecutive = 0
            while True:
                state = runtime._session.sample(budget_s())
                base = state.base
                if base.is_navigating is None or base.is_moving is None or base.odometry is None:
                    raise RobotError("missing_route_feedback")
                if arrived(state) and not base.is_navigating and not base.is_moving:
                    consecutive += 1
                    if consecutive == 2:
                        return state, base
                else:
                    consecutive = 0
                sleep(0.1)

        return runtime._execute(self._view._grant, context, "base", run, navigation=True)

    def _move(self, distance: float, angle: float, ctx: ActionContext) -> ExecutionResult[BaseState]:
        def run() -> tuple[RobotFeedback, BaseState]:
            remaining = ctx.deadline - self._view._runtime._clock()
            if remaining <= 0:
                raise RobotTimeout("deadline")
            state = self._view._runtime._session.sample(min(remaining,
                                                            self._view._runtime._limits.io_timeout_s))
            if state.base.odometry is None or state.base.is_navigating is True \
                    or state.base.is_moving is True:
                raise RobotError("unverified_base")
            self._view._runtime._connection.move_base(distance, angle, remaining)
            return state, self._view._runtime._session.sample(
                min(remaining, self._view._runtime._limits.io_timeout_s)).base

        return self._view._runtime._execute(self._view._grant, ctx, "base", run)

    def move(self, distance_m: float, *, context: ActionContext) -> ExecutionResult[BaseState]:
        return self._move(distance_m, 0, context)

    def rotate(self, angle_rad: float, *, context: ActionContext) -> ExecutionResult[BaseState]:
        return self._move(0, angle_rad, context)

    def stop(self) -> StopResult:
        with self._view._runtime._control_manager.lock:
            self._view._runtime._control_manager.require(self._view._grant)
            active = self._view._runtime._control_manager.active \
                if self._view._runtime._control_manager.active_device == "base" else None
        result = collect_stop(
            self._view._runtime._backend.stop_device, session_id=self._view._runtime._session.session_id,
            reason="base_stop", request_id=active.request_id if active else None,
            timeout_s=self._view._runtime._limits.stop_timeout_s, scope="base",
        )
        if not result.confirmed:
            self._view._runtime.stop(reason="base_stop_unconfirmed")
        elif active is not None:
            with self._view._runtime._control_manager.lock:
                self._view._runtime._control_manager.complete(active)
        return result
