"""Stage-scoped arm jobs over the lease already owned by X1Runtime."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from threading import get_ident
from typing import Any

from ._checks import finite, vector
from .control import budget
from .errors import ConsoleJointConflict, RobotError
from .interfaces import Robot
from .types import ActionContext, Arm, JointPositions
from .x1_backend import ArmConsoleConnection
from .x1_runtime import _Robot


class X1ArmConsole:
    """Reserve one supervised action across asynchronous submissions and polling.

    The caller keeps its own job deadlines and progress loop. The runtime
    watchdog also bounds the entire reservation if the caller stops polling.
    """

    def __init__(self, devices: Robot, *, timeout_s: float) -> None:
        budget(timeout_s)
        if not isinstance(devices, _Robot) or devices.phase not in ("grasp", "reset"):
            raise RobotError("console_requires_grasp_or_reset")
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
        self._pending = False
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
            error = self._control.check(self._view._grant, ctx, None, submit=True)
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

    def status(self) -> dict[str, Any]:
        self._check()
        status = self._connection.arm_status(self._io)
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
            if (not job_id or job_id == self._last_id or job_id != self._expected_id
                    or job.get("kind") != "joints"):
                raise RobotError("console_job_replaced")
            progress = job.get("progress")
            if (job.get("state") in ("running", "succeeded") and not job.get("error")
                    and type(progress) in (float, int) and progress == 1.0):
                self._pending = False
        if not self._pending:
            self._last_id = job_id
        return status

    def joints(self, side: Arm, target: JointPositions, speed: float) -> object:
        self._check()
        ctx = self._ctx
        if ctx is None or self._pending:
            raise RobotError("console_not_ready")
        vector(target, 6, "target")
        finite(speed, "speed")
        limits = self._runtime._adapter_limits
        if side not in ("left", "right") or speed <= 0 or any(
            not lo <= q <= hi for q, lo, hi in zip(target, limits.joint_lower, limits.joint_upper)
        ):
            raise RobotError("invalid_console_target")

        def submit() -> dict[str, Any] | ConsoleJointConflict:
            remaining = self._runtime._action_remaining(ctx)
            try:
                return self._connection.submit_joints(side, target, speed, min(remaining, self._io))
            except ConsoleJointConflict as exc:
                # A refused request is not an ambiguous command failure. Let
                # the caller decide whether its specific handover can retry.
                return exc

        def enqueue() -> Future[dict[str, Any] | ConsoleJointConflict]:
            self._control.select_arm(ctx, side)
            return self._runtime._pool.submit(submit)

        reply = self._runtime._session.run_step(ctx, enqueue)
        if isinstance(reply, ConsoleJointConflict):
            raise reply
        self._pending = True
        self._expected_id = reply.get("job_id") or (reply.get("job") or {}).get("id") or reply.get("id")
        return self._expected_id
