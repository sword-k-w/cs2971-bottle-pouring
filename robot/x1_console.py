"""Stage-scoped arm and lift jobs over the lease already owned by X1Runtime."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from http.client import IncompleteRead
from math import radians
from socket import gaierror
from threading import get_ident
from time import monotonic
from typing import Any, Literal

from ._checks import finite, vector
from .control import budget
from .errors import ConsoleJointConflict, ConsolePose502, RobotError
from .interfaces import ArmRobot, Robot
from .results import Device
from .types import ActionContext, Arm, JointPositions
from .x1_backend import ArmConsoleConnection, MovePoseConnection, VisionConnection
from .x1_runtime import _ArmRobot, _Robot

_Job = Literal["joints", "home", "lift"]
_Submission = dict[str, Any] | ConsoleJointConflict | ConnectionRefusedError | gaierror


class _ConsoleJobs:
    """Reserve one supervised action across asynchronous submissions and polling.

    The caller keeps its own job deadlines and progress loop. The runtime
    watchdog also bounds the entire reservation if the caller stops polling.
    """

    def __init__(self, devices: _ArmRobot, *, timeout_s: float, device: Device | None) -> None:
        budget(timeout_s)
        self._device = device
        self._view = devices
        self._runtime = devices._runtime
        connection = self._runtime._connection
        if not isinstance(connection, ArmConsoleConnection):
            raise RobotError("arm_console_unavailable")
        self._connection = connection
        self._control = self._runtime._control_manager
        self._timeout = timeout_s
        self._io = min(1.0, self._runtime._limits.io_timeout_s)
        self._owner: int | None = None
        self._ctx: ActionContext | None = None
        self._last_id: object = None
        self._pending: _Job | None = None
        self._expected_id: object = None

    def _check(self, *, read_only: bool = False) -> None:
        with self._control.lock:
            self._control.require(self._view._grant)
            self._runtime._session.check()
            if not read_only and self._ctx is not None and self._owner != get_ident():
                raise RobotError("console_busy")

    @contextmanager
    def control(self) -> Iterator[None]:
        """Borrow the stage grant. Only the outer session owns the lease."""
        self._check()
        obs = self._view.get_observation(required=(), timeout_s=self._runtime._limits.io_timeout_s)
        with self._control.lock:
            ctx = self._view.create_action_context(observation_id=obs.observation_id,
                                                   timeout_s=self._timeout)
            error = self._control.check(self._view._grant, ctx, self._device, submit=True)
            if error:
                raise RobotError(error.code)
            self._owner, self._ctx = get_ident(), ctx
        try:
            yield
            self._check()
            if self._pending:
                raise RobotError("console_job_incomplete")
        except BaseException:
            self._runtime.stop(reason="console_sequence_failed")
            raise
        finally:
            with self._control.lock:
                self._runtime._pending_lift = None
                self._owner, self._ctx = None, None
                self._control.complete(ctx)

    def _move_connection(self) -> MovePoseConnection:
        if not isinstance(self._connection, MovePoseConnection):
            raise RobotError("move_pose_console_unavailable")
        return self._connection

    def status(self, *, lift: bool = False, timeout_s: float = 1.0) -> dict[str, Any]:
        self._check()
        budget(timeout_s)
        timeout = min(timeout_s, self._io)
        status = (self._move_connection().lift_status(timeout) if lift
                  else self._connection.arm_status(timeout))
        self._check()
        if status.get("mine") is not True:
            raise RobotError("console_lease_lost")
        job = status.get("job") or {}
        job_id = job.get("id")
        if self._pending:
            # An acknowledgement may omit the ID. Bind only a new job, then
            # never let a replacement job's progress release this reservation.
            if not self._expected_id:
                self._expected_id = job_id
            kind = "lift" if self._pending == "lift" else "joints"
            if (not job_id or job_id == self._last_id or job_id != self._expected_id
                    or job.get("kind") != kind):
                raise RobotError("console_job_replaced")
            # Only the pour pose can switch arms on progress alone. move_pose
            # also checks the measured height while still inside control().
            if self._pending == "joints" and self._device is None:
                progress = job.get("progress")
                done = (job.get("state") in ("running", "succeeded")
                        and type(progress) in (float, int) and progress == 1.0)
            else:
                done = job.get("state") == "succeeded"
            if done and not job.get("error"):
                if self._pending == "lift":
                    self._runtime._pending_lift = None
                self._pending = None
        if not self._pending:
            self._last_id = job_id
        return status

    def _arm_device(self, side: Arm, target: JointPositions) -> Device:
        vector(target, 6, "target")
        limits = self._runtime._adapter_limits
        if side not in ("left", "right") or any(
            not lo <= q <= hi for q, lo, hi in zip(target, limits.joint_lower, limits.joint_upper)
        ):
            raise RobotError("invalid_console_target")
        return "left_arm" if side == "left" else "right_arm"

    def _submit(self, job: _Job, device: Device,
                send: Callable[[float], dict[str, Any]]) -> object:
        self._check()
        ctx = self._ctx
        if ctx is None or self._pending:
            raise RobotError("console_not_ready")

        def submit() -> _Submission:
            remaining = self._runtime._action_remaining(ctx)
            try:
                return send(min(remaining, self._io))
            except ConsoleJointConflict as exc:
                # A refused request is not an ambiguous command failure. Let
                # the caller decide whether its specific handover can retry.
                return exc
            except (ConnectionRefusedError, gaierror) as exc:
                if self._device is None:
                    raise
                # A J6-only request failed before connecting. Keep its action
                # reserved while the caller revalidates the original start.
                return exc
            except (TimeoutError, ConnectionError, IncompleteRead):
                if self._device is None:
                    raise
                # Keep the reservation pending until a new job is verified.
                # Never replay a POST whose acknowledgement could be lost.
                return {}

        def enqueue() -> Future[_Submission]:
            if self._device is None:
                self._control.select_console_device(ctx, device)
                if job == "lift":
                    self._runtime._pending_lift = ctx.request_id
            elif self._device != device or job != "joints":
                raise RobotError("wrong_device")
            return self._runtime._pool.submit(submit)

        reply = self._runtime._session.run_step(ctx, enqueue)
        if isinstance(reply, (ConsoleJointConflict, ConnectionRefusedError, gaierror)):
            raise reply
        self._pending = job
        task = reply.get("job")
        job_id = task.get("id") if isinstance(task, dict) else task
        self._expected_id = reply.get("job_id") or job_id or reply.get("id")
        return self._expected_id


class X1ArmConsole(_ConsoleJobs):
    """Multi-device console sequences are limited to grasp and reset."""

    def __init__(self, devices: Robot, *, timeout_s: float) -> None:
        if not isinstance(devices, _Robot) or devices.phase not in ("grasp", "reset"):
            raise RobotError("console_requires_grasp_or_reset")
        super().__init__(devices, timeout_s=timeout_s, device=None)

    def joints(self, side: Arm, target: JointPositions, speed: float) -> object:
        finite(speed, "speed")
        if speed <= 0:
            raise RobotError("invalid_console_target")
        return self._submit("joints", self._arm_device(side, target),
                            lambda timeout: self._connection.submit_joints(side, target, speed, timeout))

    def joint_home(self, side: Arm) -> object:
        device = self._arm_device(side, (0.0,) * 6)
        return self._submit("home", device,
                            lambda timeout: self._move_connection().submit_joint_home(side, timeout))

    def lift(self, height_m: float) -> object:
        finite(height_m, "height_m")
        if not 0.0 <= height_m <= 0.78:
            raise RobotError("invalid_console_target")
        return self._submit("lift", "lift",
                            lambda timeout: self._move_connection().submit_lift(height_m, timeout))


class X1J6Console(_ConsoleJobs):
    """Only the holding wrist may change under a pour grant."""

    def __init__(self, devices: ArmRobot, *, timeout_s: float) -> None:
        if not isinstance(devices, _ArmRobot) or devices.phase != "pour":
            raise RobotError("console_requires_pour")
        arm = devices._grant.arm
        if arm not in ("left", "right"):
            raise RobotError("missing_holding_arm")
        self.arm: Arm = arm
        self._sample: tuple[ActionContext, float, tuple[float, ...]] | None = None
        super().__init__(devices, timeout_s=timeout_s, device="left_arm" if arm == "left" else "right_arm")

    def status(self, *, lift: bool = False, timeout_s: float = 1.0) -> dict[str, Any]:
        if lift:
            raise RobotError("wrong_device")
        status = super().status(timeout_s=timeout_s)
        # Freeze a copy before exposing the mutable HTTP response. Never accept
        # a different J1–J5, even if the caller bypasses the degree-based API.
        self._sample = None
        if self._ctx is not None and not self._pending and not status.get("arm_poll_paused"):
            key = self.arm + "_joints"
            reading = (status.get("readings") or {}).get(key) or {}
            stamp: Any = (status.get("reading_times") or {}).get(key)
            now: Any = status.get("time")
            if (type(stamp) in (int, float) and type(now) in (int, float)
                    and 0 <= now - stamp <= 2 and not (status.get("errors") or {}).get(key)
                    and reading.get("position") is not None):
                q = tuple(reading["position"])
                vector(q, 6, "joints")
                if reading.get("name"):
                    by_name = dict(zip(reading["name"], q, strict=True))
                    q = tuple(by_name[f"{self.arm}_arm_joint{i}"] for i in range(1, 7))
                self._sample = (self._ctx, monotonic() + min(.5, 2 - (now - stamp)), q[:5])
        return status

    def joints(self, side: Arm, target: JointPositions, speed: float) -> object:
        self._check()
        finite(speed, "speed")
        device = self._arm_device(side, target)
        sample = self._sample
        if (side != self.arm or not radians(5) <= speed <= radians(20)
                or sample is None or sample[0] is not self._ctx or monotonic() > sample[1]
                or target[:5] != sample[2]):
            raise RobotError("pour_requires_j6_only")
        self._sample = None
        return self._submit("joints", device,
                            lambda timeout: self._connection.submit_joints(side, target, speed, timeout))


class X1VisionConsole(_ConsoleJobs):
    """One reservation per visual sequence. LivePick/LiveDriver verify each job.

    Camera and feedback reads may overlap the approach monitor. Only the
    reservation owner may submit, and only the holding arm may approach.
    """

    def __init__(self, devices: ArmRobot, *, timeout_s: float = 900.,
                 approach_arm: Arm | None = None) -> None:
        if not isinstance(devices, _ArmRobot):
            raise RobotError("requires_x1_stage")
        device: Device | None = None
        if devices.phase == "pour" and devices._grant.arm in ("left", "right"):
            device = "left_arm" if devices._grant.arm == "left" else "right_arm"
        elif devices.phase not in ("grasp", "reset") or not isinstance(devices, _Robot):
            raise RobotError("invalid_vision_phase")
        elif devices.phase == "grasp" and approach_arm is not None:
            # The final alignment now precedes handoff. Keep the same single-arm
            # reservation as a pour-stage alignment, without gripper access.
            if approach_arm not in ("left", "right"):
                raise RobotError("invalid_pose_side")
            device = "left_arm" if approach_arm == "left" else "right_arm"
        super().__init__(devices, timeout_s=timeout_s, device=device)
        if not isinstance(self._connection, VisionConnection):
            raise RobotError("vision_console_unavailable")
        self._vision: VisionConnection = self._connection

    def read(self, page: str, timeout_s: float) -> dict[str, Any]:
        self._check(read_only=True)
        budget(timeout_s)
        pages = {"arms": self._vision.arm_status, "lift-head": self._vision.lift_status,
                 "chassis": self._vision.chassis_status}
        if page not in pages:
            raise RobotError("invalid_vision_page")
        result = pages[page](min(self._io, timeout_s))
        self._check(read_only=True)
        if result.get("mine") is not True:
            raise RobotError("console_lease_lost")
        return result

    def arm_joint_states(self, side: str, timeout_s: float) -> Any:
        self._check()
        budget(timeout_s)
        if side not in ("left", "right") or self._device not in (None, side+"_arm"):
            raise RobotError("unauthorized_vision_action")
        reply = self._vision.arm_joint_states(side, min(self._io, timeout_s))
        self._check()
        return reply

    def camera(self, method: str, timeout_s: float) -> dict[str, Any]:
        self._check()
        budget(timeout_s)
        reply = self._vision.camera_reply(method, min(self._io, timeout_s))
        self._check()
        return reply

    def _write(self, device: Device, send: Callable[[float], dict[str, Any]]) -> dict[str, Any]:
        self._check()
        ctx = self._ctx
        if ctx is None or (self._device is not None and device != self._device):
            raise RobotError("unauthorized_vision_action")

        def submit() -> dict[str, Any] | ConsolePose502:
            try:
                return send(min(self._io, self._runtime._action_remaining(ctx)))
            except ConsolePose502 as exc:
                # Keep the same reservation for read-only reconciliation. Other
                # failures still escape the worker and stop the supervised step.
                return exc

        def enqueue() -> Future[dict[str, Any] | ConsolePose502]:
            if self._device is None:
                self._control.select_console_device(ctx, device)
            return self._runtime._pool.submit(submit)

        reply = self._runtime._session.run_step(ctx, enqueue)
        if isinstance(reply, ConsolePose502):
            raise reply
        return reply

    def pose(self, side: Arm, xyz: tuple[float, ...], rpy: tuple[float, ...]) -> dict[str, Any]:
        vector(xyz, 3, "xyz")
        vector(rpy, 3, "rpy")
        if side not in ("left", "right"):
            raise RobotError("invalid_pose_side")
        return self._write("left_arm" if side == "left" else "right_arm",
                           lambda t: self._vision.submit_pose(side, xyz, rpy, t))

    def grip(self, side: Arm, target: float, speed: float) -> dict[str, Any]:
        finite(target, "target")
        finite(speed, "speed")
        limits = self._runtime._adapter_limits
        if (side not in ("left", "right") or not max(0., limits.gripper_min_rad) <= target <= limits.gripper_max_rad
                or not 0 < speed <= .30 * limits.gripper_max_rad):
            raise RobotError("invalid_gripper_target")
        return self._write("left_gripper" if side == "left" else "right_gripper",
                           lambda t: self._vision.submit_gripper(side, target, speed, t))

    def home(self, side: Arm) -> dict[str, Any]:
        if self._view.phase != "reset":
            raise RobotError("home_requires_reset")
        return self._write(self._arm_device(side, (0.,) * 6),
                           lambda t: self._vision.submit_joint_home(side, t))
