"""Synchronous endpoint simulator. Never connects to an SDK or sleeps for a trajectory."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import replace
from math import cos, sin
from time import monotonic
from typing import Generic, Literal, TypeVar, get_args
from uuid import uuid4

from ._checks import finite, text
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
    SensorFrame,
)
from .fixtures import sample_feedback, sample_frames
from .interfaces import ArmRobot, Robot, RobotView
from .results import (
    Device,
    DeviceStop,
    ExecutionResult,
    Failure,
    StopResult,
    TrajectoryResult,
    ValidationResult,
)
from .trajectory import JointPoint, JointTrajectory, Trajectory
from .types import ActionContext, Arm, JointPositions, MotionState, SessionPhase, Vector3

_T = TypeVar("_T", bound=DeviceState)


class MockRobot:
    """Own one simulated session. Give modules only the view returned by each transition."""

    mode: Literal["mock"] = "mock"

    def __init__(
        self, initial: RobotFeedback | None = None, *,
        frames: Mapping[str, SensorFrame] | None = None,
        clock: Callable[[], float] = monotonic,
        on_dispatch: Callable[[ActionContext], None] | None = None,
        unconfirmed: Collection[Device] = (),
    ) -> None:
        self._state = initial or sample_feedback(uuid4().hex)
        self._clock = clock
        self._control = ControlManager(self._state.session_id, clock=clock)
        self._frames = dict(frames) if frames is not None else sample_frames()
        if any(k != v.source for k, v in self._frames.items()):
            raise ValueError("Frame source mismatch")
        self._unconfirmed = frozenset(unconfirmed)
        if not self._unconfirmed.issubset(get_args(Device)):
            raise ValueError("Unknown device")
        self._on_dispatch = on_dispatch
        self._stop: StopResult | None = None

    @property
    def motion_state(self) -> MotionState:
        return self._control.motion_state

    @property
    def session_id(self) -> str:
        return self._control.grant.session_id

    @property
    def handoff_id(self) -> str | None:
        return self._control.grant.handoff_id

    @property
    def phase(self) -> SessionPhase:
        return self._control.grant.phase

    def grasp(self) -> Robot:
        grant = self._control.grant
        if grant.phase != "grasp":
            raise RobotError("grasp_control_required")
        return _Robot(self, grant)

    def _verify_hold(self, arm: Arm) -> None:
        s = self._state
        if (arm not in ("left", "right") or s.health != "OK"
                or s.grippers[arm].contact != "CANDIDATE"
                or not s.stationary
                or s.arms[arm].tcp_pose.quaternion_xyzw[:2] != (0, 0)):
            raise RobotError("unverified_mock_hold")

    def handoff(self, *, arm: Arm, handoff_id: str, observation_id: str) -> ArmRobot:
        """Owner has verified the report. The fixture's bottle axis is local +Z."""
        with self._control.lock:
            self._verify_hold(arm)
            grant = self._control.transfer(self._control.grant, "pour", handoff_id=handoff_id,
                                           arm=arm, observation_id=observation_id)
            return _ArmRobot(self, grant)

    def _transfer_hold(self, phase: SessionPhase) -> Grant:
        with self._control.lock:
            grant = self._control.grant
            if grant.arm is None:
                raise RobotError("missing_handoff")
            self._verify_hold(grant.arm)
            return self._control.transfer(grant, phase)

    def pause(self) -> RobotView:
        return _View(self, self._transfer_hold("paused"))

    def resume(self) -> ArmRobot:
        return _ArmRobot(self, self._transfer_hold("pour"))

    def reset(self) -> Robot:
        return _Robot(self, self._transfer_hold("reset"))

    def finish(self) -> None:
        """Called by the owner after the module confirms successful reset."""
        with self._control.lock:
            grant = self._control.grant
            if grant.phase != "reset" or grant.arm is None:
                raise RobotError("reset_required")
            if self._state.grippers[grant.arm].contact != "NONE":
                raise RobotError("mock_release_unconfirmed")
            self._control.transfer(grant, "finished")

    def _sample(self, grant: Grant, timeout_s: float) -> RobotFeedback:
        budget(timeout_s)
        start = self._clock()
        with self._control.lock:
            self._control.require(grant)
            now = self._clock()
            if now - start >= timeout_s:
                raise RobotTimeout("state_timeout")
            s = self._state
            self._state = replace(
                s, sample_seq=s.sample_seq + 1, sampled_at_s=now,
                arms={k: replace(v, sampled_at_s=now) for k, v in s.arms.items()},
                grippers={k: replace(v, sampled_at_s=now) for k, v in s.grippers.items()},
                base=replace(s.base, sampled_at_s=now), lift=replace(s.lift, sampled_at_s=now),
                head=replace(s.head, sampled_at_s=now),
            )
            if self.motion_state == "EXECUTING":
                return self._moving_sample(self._state)
            return self._state

    def _moving_sample(self, state: RobotFeedback) -> RobotFeedback:
        """Do not expose the pending target or report an active device as stopped."""
        device = self._control.active_device
        if device == "base":
            return replace(state, base=replace(state.base, is_moving=True))
        if device == "head":
            return replace(state, head=replace(state.head, is_moving=True))
        if device == "lift":
            return replace(state, lift=replace(state.lift, is_moving=True))
        side: Arm = "left" if device in ("left_arm", "left_gripper") else "right"
        if device in ("left_arm", "right_arm"):
            arm = replace(state.arms[side], is_moving=True)
            return replace(state, arms={**state.arms, side: arm})
        gripper = replace(state.grippers[side], is_moving=True)
        return replace(state, grippers={**state.grippers, side: gripper})

    def _observe(
        self, grant: Grant, required: Collection[str], optional: Collection[str], timeout_s: float,
    ) -> Observation:
        budget(timeout_s)
        start = self._clock()
        if isinstance(required, str) or isinstance(optional, str) or set(required) & set(optional):
            raise ObservationError("invalid_sources")
        if not set(required).issubset(self._frames):
            raise ObservationError("missing_required_source")
        with self._control.lock:
            state = self._sample(grant, timeout_s)
            frames = {k: replace(self._frames[k], timestamp_s=state.sampled_at_s,
                                 time_source="host_receive", clock_id="mock")
                      for k in sorted(set(required) | set(optional)) if k in self._frames}
            warnings = tuple(f"missing:{k}" for k in sorted(set(optional) - frames.keys()))
            if self._clock() - start >= timeout_s:
                raise RobotTimeout("capture_timeout")
            obs_id, seq = self._control.publish(grant)
            return Observation(grant.session_id, obs_id, seq, state.sampled_at_s,
                               state, frames, "mock-v1", warnings)

    def _evidence(self, device: Device) -> DeviceStop:
        if device in self._unconfirmed:
            return DeviceStop(True, None, Failure("no_feedback", "Scripted missing stop feedback"))
        return DeviceStop(True, True)

    def stop(self, *, reason: str) -> StopResult:
        return self._stop_all(reason, outcome_unknown=False)

    def _stop_all(self, reason: str, *, outcome_unknown: bool) -> StopResult:
        text(reason, "reason")
        with self._control.lock:
            if self._stop is None:
                if self.phase == "finished":
                    raise RobotError("session_finished")
                active = self._control.active
                self._control.revoke()
                self._stop = StopResult(
                    self._state.session_id, reason, {d: self._evidence(d) for d in get_args(Device)},
                    active.request_id if active else None,
                )
                self._control.stopped(confirmed=self._stop.confirmed, outcome_unknown=outcome_unknown)
            return self._stop

    def _stop_base(self, grant: Grant) -> StopResult:
        with self._control.lock:
            self._control.require(grant)
            active = self._control.active if self._control.active_device == "base" else None
            result = StopResult(grant.session_id, "base_stop", {"base": self._evidence("base")},
                                active.request_id if active else None, "base")
            if not result.confirmed:
                self.stop(reason="base_stop_unconfirmed")
            elif active is not None:
                self._control.complete(active)
            return result

    def _execute(
        self, grant: Grant, context: ActionContext, device: Device,
        plan: Callable[[RobotFeedback], tuple[RobotFeedback, _T]], duration_s: float = 0,
    ) -> ExecutionResult[_T]:
        """Compute the candidate state privately. Publish only after confirmed completion."""
        control = self._control
        start = self._clock()
        rid = context.request_id
        with control.lock:
            error = control.check(grant, context, device, duration_s=duration_s, submit=True)
            if error:
                return ExecutionResult(rid, "REJECTED", None, 0, error)
            try:
                if self._state.health != "OK":
                    raise ValueError("unhealthy_robot")
                if not self._state.stationary:
                    raise ValueError("unverified_start")
                candidate, feedback = plan(self._state)
                if feedback.is_moving is not False:
                    raise ValueError("unverified_start")
                if self._clock() + duration_s >= context.deadline:
                    raise ValueError("deadline")
            except (ValueError, KeyError, OverflowError) as exc:
                control.complete(context)
                return ExecutionResult(rid, "REJECTED", None, 0, Failure("invalid_action", str(exc)))
            except Exception:
                control.complete(context)
                raise
            control.dispatch(context)

        dispatch_failed = False
        # Test hook can model a concurrent command, stop, or missing acknowledgement.
        try:
            if self._on_dispatch is not None:
                self._on_dispatch(context)
        except Exception:  # noqa: BLE001 - any exception after dispatch leaves the outcome unknown
            dispatch_failed = True
            self._stop_all("dispatch_failed", outcome_unknown=True)

        with control.lock:
            now = self._clock()
            elapsed = now - start
            if control.active is not context:
                confirmed = self._stop is None or self._stop.confirmed
                unknown = not confirmed or dispatch_failed
                return ExecutionResult(rid, "UNKNOWN" if unknown else "INTERRUPTED", None,
                                       elapsed, Failure("stopped", "Action interrupted"),
                                       True if confirmed else None)
            if now + duration_s >= context.deadline:
                stop = self._stop_all("deadline", outcome_unknown=True)
                return ExecutionResult(rid, "UNKNOWN", None, elapsed,
                                       Failure("deadline", "Completion not verified in time"),
                                       True if stop.confirmed else None)
            result = ExecutionResult(rid, "SUCCEEDED", replace(feedback, sampled_at_s=now), elapsed)
            self._state = replace(candidate, sample_seq=self._state.sample_seq, sampled_at_s=now)
            control.complete(context)
            return result


class _View:
    mode: Literal["mock"] = "mock"

    def __init__(self, runtime: MockRobot, grant: Grant) -> None:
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
        with self._runtime._control.lock:
            self._runtime._control.require(self._grant)
            return self._runtime._control.observation_id

    def confirms_observation(self, observation_id: str) -> bool:
        return self._runtime._control.confirms_observation(self._grant, observation_id)

    def get_state(self, *, timeout_s: float) -> RobotFeedback:
        return self._runtime._sample(self._grant, timeout_s)

    def get_observation(
        self, *, required: Collection[str], optional: Collection[str] = (), timeout_s: float,
    ) -> Observation:
        return self._runtime._observe(self._grant, required, optional, timeout_s)

    def stop(self) -> None:
        with self._runtime._control.lock:
            if self._runtime.phase != "stopped":
                self._runtime._control.require(self._grant)
            if not self._runtime.stop(reason="module_stop").confirmed:
                raise StopUnconfirmed("stop_unconfirmed")


class _ArmRobot(_View):
    arm: _Arm

    def __init__(self, runtime: MockRobot, grant: Grant) -> None:
        super().__init__(runtime, grant)
        self.arm = _Arm(self, lambda state: state.arms)

    def create_action_context(
        self, *, observation_id: str, timeout_s: float, capture_seq: int | None = None,
    ) -> ActionContext:
        return self._runtime._control.issue(self._grant, observation_id=observation_id,
                                            timeout_s=timeout_s, capture_seq=capture_seq)


class _Robot(_ArmRobot):
    gripper: _Gripper
    lift: _Lift
    head: _Head
    base: _Base

    def __init__(self, runtime: MockRobot, grant: Grant) -> None:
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
    def move_joints(
        self, arm: Arm, target: JointPositions, *, speed_rad_s: float, context: ActionContext,
        monitor: Callable[[RobotFeedback], None],
    ) -> ExecutionResult[ArmState]:
        finite(speed_rad_s, "speed_rad_s")
        if speed_rad_s <= 0:
            raise ValueError("Expected positive joint speed")
        before = self._view.get_state(timeout_s=1)
        monitor(before)
        start = before.arms[arm].positions_rad
        duration = max(abs(q - g) for q, g in zip(start, target, strict=True)) / speed_rad_s
        path = JointTrajectory(arm, (JointPoint(0, start), JointPoint(max(duration, 1e-6), target)))
        result = self.execute_trajectory(path, context=context)
        if result.status == "SUCCEEDED":
            monitor(self._view.get_state(timeout_s=1))
        return result

    @staticmethod
    def _target(state: RobotFeedback, path: Trajectory) -> ArmState:
        current = state.arms[path.arm]
        if state.health != "OK" or not state.stationary:
            raise ValueError("unverified_start")
        if isinstance(path, JointTrajectory):
            if path.points[0].positions_rad != current.positions_rad:
                raise ValueError("start_mismatch")
            return replace(current, positions_rad=path.points[-1].positions_rad)
        if path.points[0].pose != current.tcp_pose:
            raise ValueError("start_mismatch")
        return replace(current, tcp_pose=path.points[-1].pose)

    def validate_trajectory(self, trajectory: Trajectory, *, context: ActionContext) -> ValidationResult:
        runtime = self._view._runtime
        with runtime._control.lock:
            error = runtime._control.check(
                self._view._grant, context, "left_arm" if trajectory.arm == "left" else "right_arm",
                duration_s=trajectory.points[-1].time_s,
            )
            if error:
                return ValidationResult(False, error)
            try:
                self._target(runtime._state, trajectory)
            except ValueError as exc:
                return ValidationResult(False, Failure("invalid_path", str(exc)), 0)
            return ValidationResult(True)

    def execute_trajectory(self, trajectory: Trajectory, *, context: ActionContext) -> TrajectoryResult:
        def plan(s: RobotFeedback) -> tuple[RobotFeedback, ArmState]:
            target = self._target(s, trajectory)
            return replace(s, arms={**s.arms, trajectory.arm: target}), target

        result = self._view._runtime._execute(
            self._view._grant, context, "left_arm" if trajectory.arm == "left" else "right_arm",
            plan, trajectory.points[-1].time_s,
        )
        last = len(trajectory.points) - 1 if result.status == "SUCCEEDED" else None
        return TrajectoryResult(result.request_id, result.status, result.state, result.elapsed_s,
                                result.error, result.stop_confirmed, last)


class _Gripper(_Sides[GripperState]):
    def _move(self, arm: Arm, opening: float | None, ctx: ActionContext) -> ExecutionResult[GripperState]:
        def plan(s: RobotFeedback) -> tuple[RobotFeedback, GripperState]:
            if arm not in ("left", "right"):
                raise ValueError("invalid_arm")
            if opening is None:
                if self._view.phase == "grasp" and not s.empty_grippers:
                    raise ValueError("empty_grippers_required")
                target = replace(s.grippers[arm], opening_rad=0.2, contact="CANDIDATE", stop_reason="mock_contact")
            else:
                finite(opening, "opening_rad")
                if opening < 0:
                    raise ValueError("negative_opening")
                target = replace(s.grippers[arm], opening_rad=opening, contact="NONE", stop_reason="target")
            return replace(s, grippers={**s.grippers, arm: target}), target

        return self._view._runtime._execute(self._view._grant, ctx,
                                            "left_gripper" if arm == "left" else "right_gripper", plan)

    def open(self, arm: Arm, opening_rad: float, *, context: ActionContext) -> ExecutionResult[GripperState]:
        if opening_rad is None:
            raise ValueError("Missing opening_rad")
        return self._move(arm, opening_rad, context)

    def close(self, arm: Arm, *, context: ActionContext) -> ExecutionResult[GripperState]:
        return self._move(arm, None, context)


class _Lift(_Reader[LiftState]):
    def move_to(self, height_m: float, *, context: ActionContext) -> ExecutionResult[LiftState]:
        def plan(s: RobotFeedback) -> tuple[RobotFeedback, LiftState]:
            target = replace(s.lift, height_m=height_m)
            # Both arms ride on the lift. Joint angles remain fixed during this move.
            dz = height_m - s.lift.height_m
            arms = {}
            for side, arm in s.arms.items():
                x, y, z = arm.tcp_pose.position_m
                pose = replace(arm.tcp_pose, position_m=(x, y, z + dz))
                arms[side] = replace(arm, tcp_pose=pose)
            return replace(s, lift=target, arms=arms), target

        return self._view._runtime._execute(self._view._grant, context, "lift", plan)


class _Head(_Reader[HeadState]):
    def move_to(self, *, yaw_rad: float, pitch_rad: float, context: ActionContext) -> ExecutionResult[HeadState]:
        def plan(s: RobotFeedback) -> tuple[RobotFeedback, HeadState]:
            target = replace(s.head, yaw_rad=yaw_rad, pitch_rad=pitch_rad)
            return replace(s, head=target), target

        return self._view._runtime._execute(self._view._grant, context, "head", plan)


class _Base(_Reader[BaseState]):
    def follow_route(
        self, points: tuple[Vector3, ...], *, context: ActionContext,
        arrived: Callable[[RobotFeedback], bool],
    ) -> ExecutionResult[BaseState]:
        def plan(state: RobotFeedback) -> tuple[RobotFeedback, BaseState]:
            if not points or state.base.odometry is None:
                raise ValueError("missing_route_or_odometry")
            x, y, yaw = state.base.odometry
            c, s = cos(yaw), sin(yaw)
            for dx, dy, turn in points:
                pose = (x + c*dx - s*dy, y + s*dx + c*dy, yaw + turn)
                base = replace(state.base, odometry=pose)
                state = replace(state, base=base)
                reached = arrived(state)
            if not reached:
                raise ValueError("route_goal_unconfirmed")
            return state, base

        return self._view._runtime._execute(self._view._grant, context, "base", plan)

    def _move(self, distance: float, angle: float, ctx: ActionContext) -> ExecutionResult[BaseState]:
        def plan(s: RobotFeedback) -> tuple[RobotFeedback, BaseState]:
            finite(distance, "distance_m")
            finite(angle, "angle_rad")
            if s.base.odometry is None or s.base.is_navigating is not False:
                raise ValueError("unverified_base")
            x, y, yaw = s.base.odometry
            target = replace(s.base, odometry=(x + distance * cos(yaw), y + distance * sin(yaw), yaw + angle))
            return replace(s, base=target), target

        return self._view._runtime._execute(self._view._grant, ctx, "base", plan)

    def move(self, distance_m: float, *, context: ActionContext) -> ExecutionResult[BaseState]:
        return self._move(distance_m, 0, context)

    def rotate(self, angle_rad: float, *, context: ActionContext) -> ExecutionResult[BaseState]:
        return self._move(0, angle_rad, context)

    def stop(self) -> StopResult:
        return self._view._runtime._stop_base(self._view._grant)
