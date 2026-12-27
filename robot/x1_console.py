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
from .errors import ConsoleJointConflict, RobotError
from .interfaces import ArmRobot, Robot
from .results import Device
from .types import ActionContext, Arm, JointPositions
from .x1_backend import ArmConsoleConnection, MovePoseConnection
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

    def _check(self) -> None:
        with self._control.lock:
            self._control.require(self._view._grant)
            self._runtime._session.check()
            if self._ctx is not None and self._owner != get_ident():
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
            stamp = (status.get("reading_times") or {}).get(key)
            now = status.get("time")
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
