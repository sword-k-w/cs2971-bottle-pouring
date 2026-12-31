"""Nonblocking J6-only moves for one confirmed grasp, over the 8088 console."""

from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from http.client import IncompleteRead
from math import degrees, radians
from socket import gaierror
from threading import Lock
from time import monotonic, sleep
from typing import TYPE_CHECKING

from robot.errors import RobotError, RobotTimeout, TransientReadError
from robot.j6_limits import J6_RETURN_TOL_DEG, warn_pulse_drift, within_j6_return
from robot.types import Arm
from robot.x1_offline import REFERENCE_JOINT_LOWER, REFERENCE_JOINT_UPPER

from grab_and_move.console_feedback import (RETRY_DELAYS, SITE_WARNINGS, CarryMonitor, finite_number, fresh_stamp,
                                            healthy, pose_observer)
from grab_and_move.pour_console import ConsoleHTTPError, JointJobConflict, PourConsole
from grab_and_move.prepare_pour import joint_degrees, joint_radians

if TYPE_CHECKING:
    from grab_and_move.pivot_control import ApproachResult


_LOG = logging.getLogger(__name__)
_NOT_CONNECTED = (ConnectionRefusedError, gaierror)
_TRANSPORT = (ConnectionError, TimeoutError, IncompleteRead, gaierror, ConsoleHTTPError)
_READ_FAILURES = _TRANSPORT + (TransientReadError,)
_TOL_DEG = .5
_J6_LIMITS = degrees(REFERENCE_JOINT_LOWER[5]), degrees(REFERENCE_JOINT_UPPER[5])


@dataclass(frozen=True)
class J6Result:
    start_deg: float
    target_deg: float
    actual_deg: float
    speed_deg_s: float
    elapsed_s: float
    job_id: str | int | None
    # Absolute joint angle farthest from ready among observed samples.
    peak_deg: float | None = None


def _check_joint(i, q, goal, *, returning=False):
    allowed = within_j6_return(q - goal) if returning else abs(q - goal) <= _TOL_DEG
    if not finite_number(goal) or not allowed:
        tolerance = J6_RETURN_TOL_DEG if returning else _TOL_DEG
        raise RobotError(f"J{i} 实测 {q:.3f}°，预期 {goal:.3f}°，容差 {tolerance}°")


def _check_pose(actual, expected, *, pulse_home=False):
    for i, (q, goal) in enumerate(zip(actual, expected, strict=True), 1):
        _check_joint(i, q, goal, returning=i == 6 and pulse_home)


def _check_limits(q):
    if any(not lo <= radians(x) <= hi for x, lo, hi in zip(q, REFERENCE_JOINT_LOWER, REFERENCE_JOINT_UPPER)):
        raise RobotError("实测关节角超出参考限位")


def _retry_io(operation, retryable=_READ_FAILURES):
    # Each console request opens a fresh HTTP connection. Keep the same lease.
    for attempt in range(len(RETRY_DELAYS) + 1):
        try:
            return operation()
        except retryable as exc:
            if isinstance(exc, ConsoleHTTPError) and exc.status not in (502, 503, 504):
                raise
            if attempt == len(RETRY_DELAYS):
                raise
            delay = RETRY_DELAYS[attempt]
            _LOG.warning("J6 控制台通信中断，%g 秒后重连，%s", delay, exc)
            sleep(delay)


class J6Controller:
    """Bind one holding arm at rest. All public angles are joint angles in degrees."""

    def __init__(self, console: PourConsole | str, arm: Arm = "left", *,
                 approach: ApproachResult | None = None, verified_warnings=frozenset(),
                 carry: CarryMonitor | None = None):
        if arm not in ("left", "right") or (approach is not None and approach.pose.frame != arm+"_zero"):
            raise ValueError("持瓶侧无效，GPT 粗调结果与持瓶侧不符")
        self._warnings = frozenset(verified_warnings)
        if not self._warnings <= SITE_WARNINGS:
            raise ValueError("只能确认现场已核实的常驻误报")
        self._console = PourConsole(console) if isinstance(console, str) else console
        if getattr(self._console, "holding_arm", arm) != arm:
            raise RobotError("J6 请求侧与本次交接的持瓶侧不一致")
        self._arm = arm
        self._carry = carry
        self._observe = pose_observer(arm, _LOG, carry=carry)
        self._lock = Lock()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pour-j6")
        self._active: Future[J6Result] | None = None
        self._valid = True
        self._required = ("health", arm + "_joints", arm + "_grip")
        status = _retry_io(lambda: self._console.ready(required=self._required))
        # The integrated trip monitors the absolute grip range across phases.
        self._opening = status["readings"][arm + "_grip"]["position"] if carry is None else None
        self._ready = self._at_rest(status, before_control=True)
        self._last_id = (status.get("job") or {}).get("id")
        self._limits = _J6_LIMITS
        if approach is not None:
            preview = approach.preview
            if (preview.problem or not finite_number(preview.start_j6_deg) or not finite_number(preview.end_j6_deg)
                    or abs(approach.joints_deg[5] - preview.start_j6_deg) > 1e-6):
                raise RobotError("无有效的 J6 粗调预览")
            _check_pose(self._ready, approach.joints_deg)
            self._ready = approach.joints_deg
            sweep = getattr(approach, "sweep", None)
            end = sweep.end_j6_deg if sweep is not None else preview.end_j6_deg
            if not finite_number(end) or (end - self.ready_deg) * (preview.end_j6_deg - self.ready_deg) <= 0:
                raise RobotError("J6 运动范围与粗调方向不符")
            lo, hi = sorted((self.ready_deg, end))
            if not _J6_LIMITS[0] <= lo < hi <= _J6_LIMITS[1]:
                raise RobotError("预览路径超出 J6 关节限位")
            self._limits = lo, hi
        self._last_deg = self.ready_deg
        self._pulse_outbound = False
        self._pulse_returned = False

    @property
    def carry_monitor(self) -> CarryMonitor | None:
        return self._carry

    @property
    def ready_deg(self) -> float:
        """Measured J6 at the end of approach, or on binding without an approach."""
        return self._ready[5]

    def rotate_j6(self, delta_deg: float, speed_deg_s: float) -> Future[J6Result]:
        """Move by a signed increment from the latest measurement."""
        return self._schedule(delta_deg, speed_deg_s, relative=True)

    def rotate_j6_to(self, target_deg: float, speed_deg_s: float, *,
                     pulse_outbound: bool = False) -> Future[J6Result]:
        """Move to an absolute J6 angle. Only paired pulses defer outbound J6 accuracy."""
        return self._schedule(target_deg, speed_deg_s, relative=False, pulse_outbound=pulse_outbound)

    def return_to_ready(self, speed_deg_s: float) -> Future[J6Result]:
        """Return J6 to this grasp's starting angle."""
        return self.rotate_j6_to(self.ready_deg, speed_deg_s)

    def _monitor(self, status, *, before_control=False, stage="console_poll"):
        try:
            self._observe(status)
            healthy(status, warnings=self._warnings, before_control=before_control)
        except TransientReadError:
            raise  # Preserve the existing read retry policy.
        except RobotError as exc:
            raise RobotError(f"{exc} {self._diagnosis(status, stage)}") from exc
        if not before_control and status.get("mine") is not True:
            raise RobotError("控制台控制权已丢失")
        if self._opening is not None:
            drift = abs(status["readings"][self._arm + "_grip"]["position"] - self._opening)
            if drift > .04:
                raise RobotError(f"持瓶侧夹爪开度变化超过 0.04 rad baseline={self._opening:.8g} "
                                 f"drift={drift:.8g} {self._diagnosis(status, stage)}")

    def _diagnosis(self, status, stage):
        readings = status.get("readings") or {}
        health = readings.get("health") or {}
        motion = health.get("motion") or {}
        contact = (health.get("execution") or {}).get("is_holding_object")
        opening = (readings.get(self._arm + "_grip") or {}).get("position")
        joint = "unknown"
        if not status.get("arm_poll_paused"):
            try:
                joint = f"{joint_degrees(status, self._arm)[5]:.4f}°"
            except (RobotError, KeyError, TypeError, ValueError, IndexError):
                pass  # Never mask the monitor failure with missing joint data.
        return (f"stage={stage} arm={self._arm} J6={joint} opening_rad={opening} "
                f"contact={contact} moving={motion.get('is_moving')} "
                f"navigating={motion.get('is_navigating')} drive_enabled={(status.get('drive') or {}).get('enabled')}")

    def _stationary(self, status):
        readings = status["readings"]
        health = readings["health"]
        speeds = readings[self._arm + "_joints"].get("velocity")
        if not isinstance(speeds, (list, tuple)) or len(speeds) != 6 or not all(map(finite_number, speeds)):
            raise RobotError("关节速度反馈无效")
        return (health["motion"].get("is_moving") is False
                and health["execution"].get("arm_state_" + self._arm) == "idle"
                and max(map(abs, speeds)) < .05)

    def _at_rest(self, status, *, before_control=False):
        self._monitor(status, before_control=before_control,
                      stage="console_bind" if before_control else "console_before_motion")
        job = status.get("job") or {}
        if ((job and (job.get("state") != "succeeded" or job.get("error")))
                or status.get("arm_poll_paused") or not self._stationary(status)):
            raise RobotError("控制台任务未成功或机械臂未停稳")
        if job:
            finished = job.get("finished")
            if not finite_number(finished) or min(fresh_stamp(status, k) for k in self._required) <= finished:
                raise RobotError("缺少上一任务完成后的持瓶与关节反馈")
        q = joint_degrees(status, self._arm)
        _check_limits(q)
        return q

    def _range_error(self, target):
        lo, hi = self._limits
        return ValueError(f"J6 目标 {target:g}° 超出允许区间 [{lo:g}, {hi:g}]°")

    def _schedule(self, angle, speed, *, relative, pulse_outbound=False):
        if not finite_number(angle) or not finite_number(speed) or not 5 <= speed <= 20:
            raise ValueError("角度须为有限数值，角速度须在 5–20°/s")
        with self._lock:
            if self._active is not None and not self._active.done():
                raise RobotError("J6 正在执行另一个动作")
            if not self._valid:
                raise RobotError("本次 J6 控制已失效，请核实持瓶和姿态后重新绑定")
            lo, hi = self._limits
            if not relative and not lo <= angle <= hi:
                raise self._range_error(angle)
            self._active = self._worker.submit(self._move, angle, speed, relative, pulse_outbound)
            return self._active

    def _start_pose(self, pulse_action):
        status = _retry_io(lambda: self._console.ready(required=(*self._required, "mode")))
        q = self._at_rest(status)
        if (status.get("job") or {}).get("id") != self._last_id:
            raise RobotError("两次调用之间出现其他控制台任务")
        if pulse_action:
            warn_pulse_drift(q, self._ready, stage="before_" + pulse_action)
            _check_joint(6, q[5], self._last_deg, returning=self._pulse_returned)
        else:
            _check_pose(q, (*self._ready[:5], self._last_deg), pulse_home=self._pulse_returned)
        return status, q

    def _move(self, angle, speed, relative, pulse_outbound):
        # The same worker owns acquisition, dispatch, supervision and release.
        self._valid = False
        lo, hi = self._limits
        with ExitStack() as stack:
            # Never reacquire an ambiguous lease or restart a motion on release failure.
            _retry_io(lambda: stack.enter_context(self._console.control()), _NOT_CONNECTED)
            returning = self._pulse_outbound and not relative and angle == self.ready_deg
            pulse_action = "return" if returning else "tilt" if pulse_outbound else None
            status, q = self._start_pose(pulse_action)
            target = q[5] + angle if relative else angle
            if pulse_outbound:
                _check_joint(6, q[5], self.ready_deg, returning=self._pulse_returned)
                if relative or abs(target - self.ready_deg) <= _TOL_DEG:
                    raise RobotError("无效的试倒起点或目标")
            result = self._execute(status, q, target, speed, pulse_action) if lo <= target <= hi else None
        if result is None:
            self._valid = True
            raise self._range_error(target)
        self._pulse_outbound = pulse_outbound
        self._pulse_returned = returning
        self._last_deg = self.ready_deg if returning else result.actual_deg
        if result.job_id is not None:
            self._last_id = result.job_id
        self._valid = True
        return result

    def _submit(self, before, q, target, speed, deadline, pulse_action):
        # The absolute J6 target is fixed once, even when the original request
        # was relative. A refused submission may be reissued after revalidation.
        for attempt in range(len(RETRY_DELAYS) + 1):
            if monotonic() >= deadline:
                raise RobotTimeout("J6 重连超时")
            positions = (*joint_radians(before, self._arm)[:5], radians(target))
            try:
                return self._console.joints(self._arm, positions, radians(speed))
            except (ConnectionRefusedError, gaierror, JointJobConflict) as exc:
                if attempt == len(RETRY_DELAYS):
                    raise
                delay = RETRY_DELAYS[attempt]
                _LOG.warning("J6 请求未受理，%g 秒后重连并复核后重发，%s", delay, exc)
                sleep(delay)
                before, measured = self._start_pose(pulse_action)
                _check_pose(measured, q)
            except _TRANSPORT as exc:
                if isinstance(exc, ConsoleHTTPError) and exc.status not in (502, 503, 504):
                    raise
                # A lost response may hide a successful POST. Use the same
                # new-job binding as an acknowledgement without a job ID.
                _LOG.warning("J6 回执中断，重连核对控制台任务，%s", exc)
                return None

    def _poll(self):
        status = self._console.status()
        self._monitor(status)
        if not status.get("arm_poll_paused"):
            # Let the existing read retry handle stale feedback on the same job.
            fresh_stamp(status, self._arm + "_joints")
        return status

    def _execute(self, before, q, target, speed, pulse_action):
        delta = abs(target - q[5])
        if delta < 1e-9:
            return J6Result(q[5], target, q[5], speed, 0., None)
        started = monotonic()
        deadline = started + delta / speed + 10.
        goal = (*q[:5], target)
        key = self._arm + "_joints"
        peak = q[5]
        job_id = self._submit(before, q, target, speed, deadline, pulse_action)
        while True:
            sleep(.2)
            status = _retry_io(self._poll)
            if monotonic() >= deadline:
                raise RobotTimeout("J6 任务或到位复核超时")
            job = status.get("job") or {}
            job_id = job_id or job.get("id")
            if (not job_id or job_id == self._last_id or job.get("id") != job_id
                    or job.get("kind") != "joints"):
                raise RobotError("J6 任务无法确认或已被替换")
            state = job.get("state")
            if state not in ("pending", "running", "succeeded") or job.get("error"):
                raise RobotError(f"J6 任务 {state} {job.get('error') or ''}")
            if not status.get("arm_poll_paused"):
                if status["reading_times"][key] > before["time"]:
                    sample = joint_degrees(status, self._arm)[5]
                    lo, hi = self._limits
                    leaving_home = self._pulse_returned and within_j6_return(sample - self.ready_deg)
                    if (pulse_action == "tilt" and not lo - _TOL_DEG <= sample <= hi + _TOL_DEG
                            and not (leaving_home and _J6_LIMITS[0] <= sample <= _J6_LIMITS[1])):
                        raise RobotError("J6 实测超出已核验的倾倒范围")
                    if abs(sample - self.ready_deg) > abs(peak - self.ready_deg):
                        peak = sample
            if state != "succeeded" or status.get("arm_poll_paused"):
                continue
            finished = job.get("finished")
            if not finite_number(finished) or finished < before["time"]:
                raise RobotError("J6 任务结束时间无效")
            if min(fresh_stamp(status, k) for k in self._required) <= finished or not self._stationary(status):
                continue
            actual = joint_degrees(status, self._arm)
            if pulse_action:
                _check_limits(actual)
                stage = "after_" + pulse_action
                warn_pulse_drift(actual, self._ready, stage=stage)
                if goal[:5] != self._ready[:5]:
                    warn_pulse_drift(actual, goal, stage=stage + "_command")
                if pulse_action == "return":
                    _check_joint(6, actual[5], target, returning=True)
            else:
                _check_pose(actual, goal)
                _check_pose(actual[:5], self._ready[:5])
            return J6Result(q[5], target, actual[5], speed, monotonic() - started, job_id, peak)
