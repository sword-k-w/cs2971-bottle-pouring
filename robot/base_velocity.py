"""Two experimental, lease-bound X1 base transports. No automatic selection or fallback.

The owner supplies a supervised session, an independent stop path and a check
that raises on loss of authority, unsafe state or expiry. Neither a zero command
nor a successful HTTP/RPC response establishes that the chassis has stopped.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass
import logging
from math import atan2, hypot, isfinite
from threading import Condition, Event, Thread
from time import monotonic

from .errors import (MapStreamTimeout, MapStreamUnavailable, RobotError, StateReadError,
                     StopUnconfirmed, TransientReadError)


@dataclass(frozen=True)
class MapPose:
    x_m: float
    y_m: float
    yaw_rad: float
    stamp_ns: int


def _parse_pose(data, now_s, last_stamp):
    try:
        header, pose = data["header"], data["pose"]
        stamp = header["stamp"]
        sec, ns = stamp["sec"], stamp["nanosec"]
        x, y = (pose["position"][axis] for axis in "xy")
        a, b, c, d = (pose["orientation"][axis] for axis in "xyzw")
    except (KeyError, TypeError) as exc:
        raise StateReadError("invalid_pose_message") from exc
    if (header.get("frame_id") != "map" or type(sec) is not int or sec <= 0
            or type(ns) is not int or not 0 <= ns < 10**9
            or not all(type(v) in (int, float) and isfinite(v) for v in (x, y, a, b, c, d, now_s))
            or not .98 <= hypot(a, b, c, d) <= 1.02):
        raise StateReadError("invalid_map_pose")
    stamp_ns = sec*10**9 + ns
    if now_s-stamp_ns/1e9 < -.05:
        raise StateReadError("stale_map_pose")
    if stamp_ns <= last_stamp or now_s-stamp_ns/1e9 > .20:
        raise MapStreamUnavailable("stale_map_pose")
    return MapPose(x, y, atan2(2*(d*c+a*b), d*d+a*a-b*b-c*c), stamp_ns)


class VelocityUpdateTimeout(RobotError):
    """The velocity deadline expired. This alone does not confirm a stop."""


class VelocityGuard:
    """单独线程监测控制循环。失效后锁定本次操作并独立请求停车。"""

    def __init__(self, *, stop: Callable, read_motion: Callable, clock=monotonic):
        self._stop = stop
        self._read_motion = read_motion
        self._clock = clock
        self.quit = Event()
        self.fault = None
        self.deadline = float("inf")
        self.worker = Thread(target=self._watch, daemon=True)

    def check(self):
        if self.quit.is_set():
            raise RobotError(self.fault or "速度监测已退出")
        if self.fault or self._clock() >= self.deadline:
            raise VelocityUpdateTimeout(self.fault or "速度控制周期超时")

    def arm(self, timeout_s: float):
        self.check()
        self.deadline = self._clock() + timeout_s

    def disarm(self):
        self.check()
        self.deadline = float("inf")

    def _watch(self):
        while not self.quit.wait(.01):
            if self._clock() >= self.deadline:
                self.fault = "速度更新中断，已请求停车"
                try:
                    self._stop()
                except Exception:
                    self.fault = "独立停车请求失败，立即现场急停"
                    logging.exception(self.fault)
                return

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *exc):
        self.quit.set()
        self.worker.join()
        if self.fault:
            raise StopUnconfirmed(self.fault)

    def health(self):
        self.check()
        moving, navigating = self._read_motion()
        if type(moving) is not bool or navigating is not False:
            raise RobotError("运动状态未知或底盘已有导航任务")
        self.check()
        return moving


class VelocityBase(ABC):
    """Single writer, enclosed by the supervisor. One fresh pose per nonzero write."""

    def __init__(self, request: Callable, check: Callable[[], None], *, clock=monotonic):
        self._request = request  # bound console request(path, body or None, timeout_s)
        self._check = check
        self._clock = clock
        self._enabled = False
        self._last_stamp = 0
        self._valid_until = None

    def _call(self, path, body=None, *, timeout_s=.20):
        result = self._request(path, body, timeout_s)
        if not isinstance(result, Mapping) or result.get("error") or result.get("ok") is False:
            raise RobotError("console_request_failed")
        return result

    def _status(self):
        s = self._call("status")
        drive = s.get("drive") or {}
        if (s.get("mine") is not True or s.get("connected") is not True
                or s.get("estopped") is not False or s.get("fault") or s.get("recovery_only")
                or s.get("telemetry_paused") or (s.get("job") or {}).get("state") in ("pending", "running")
                or drive.get("enabled") is not (self._enabled and self.console_drive)
                or (not (self._enabled and self.console_drive) and drive.get("active") is not False)):
            raise RobotError("base_control_unavailable")
        return s

    @contextmanager
    def velocity_mode(self):
        """The caller owns the control lease throughout setup and cleanup."""
        if self._enabled:
            raise RobotError("velocity_mode_busy")
        self._check()
        self._status()
        self._check()
        try:
            self._enable()
            self._enabled = True
            self._status()
            self.stop_base()
            yield self
        finally:
            self._valid_until = None
            try:
                if self._enabled:
                    self._send(0., 0.)
                    self._disable()
                else:
                    # An ambiguous enable must never be followed by a velocity write.
                    self._call("stop", {})
            except Exception as exc:
                try:
                    self._call("stop", {})
                except Exception as fallback:
                    raise StopUnconfirmed("independent_stop_failed") from fallback
                raise StopUnconfirmed("velocity_shutdown_unconfirmed") from exc
            finally:
                self._enabled = False

    def get_map_pose(self) -> MapPose:
        self._valid_until = None
        self._check()
        start = self._clock()
        try:
            raw = self._read()
        except Exception as exc:
            if isinstance(exc, TimeoutError) or "DEADLINE_EXCEEDED" in str(exc):
                raise MapStreamTimeout("GetPoseStream 超时，地图位姿流中断，请检查定位") from exc
            if isinstance(exc, ConnectionError) or "StatusCode.UNAVAILABLE" in str(exc):
                raise TransientReadError("GetPoseStream 连接不可用") from exc
            raise
        now = self._status().get("time")
        pose = _parse_pose(raw, now, self._last_stamp)
        deadline = min(start+.20, self._clock()+.20-max(0., now-pose.stamp_ns/1e9))
        if self._clock() >= deadline:
            raise StateReadError("slow_map_feedback")
        self._last_stamp = pose.stamp_ns
        self._valid_until = deadline
        return pose

    def set_base_velocity(self, v: float, w: float) -> None:
        deadline, self._valid_until = self._valid_until, None
        if not self._enabled:
            raise RobotError("velocity_mode_inactive")
        if (not all(type(x) in (int, float) and isfinite(x) for x in (v, w))
                or not 0 <= v <= .10 or abs(w) > .20):
            raise RobotError("velocity_limit")
        self._check()
        if (v or w) and (deadline is None or self._clock() >= deadline):
            raise StateReadError("velocity_without_fresh_pose")
        self._send(v, w)

    def stop_base(self) -> None:
        self._valid_until = None
        if not self._enabled:
            raise RobotError("velocity_mode_inactive")
        self._send(0., 0.)

    console_drive: bool

    @abstractmethod
    def _read(self): ...

    @abstractmethod
    def _enable(self): ...

    @abstractmethod
    def _send(self, v, w): ...

    @abstractmethod
    def _disable(self): ...


class ConsoleVelocityBase(VelocityBase):
    """HTTP only. [VERIFY] PoseStream sample encoding and combined x/yaw support."""

    console_drive = True

    def _read(self):
        return self._call("rpc", {"key": "ChassisController/GetPoseStream", "data": {}})

    def _enable(self):
        # Mode switches occur at rest. Keep the short deadline for actual writes.
        self._call("drive/enable", {}, timeout_s=3.)

    def _send(self, v, w):
        self._call("drive", {"x": v, "yaw": w})

    def _disable(self):
        self._call("drive/disable", {}, timeout_s=3.)


class LatestPoseStream:
    """One SDK reader per route channel. No motion or console calls on this thread.

    The SDK returns a generator, so closing its gRPC channel (not generator.close
    from a concurrent thread) interrupts a blocked next(). The transport owns
    shutdown: signal, close channel, then join.
    """

    def __init__(self, chassis):
        self._chassis = chassis
        self._condition = Condition()
        self._worker = None
        self._closed = False
        self._latest = None
        self._error = None
        self._discard_before = 0.

    def _receive(self):
        try:
            # An RPC deadline would expire the entire subscription. Bound each
            # consumer wait independently, including the wait for the first frame.
            with closing(self._chassis.get_pose_stream(timeout=None)) as stream:
                for message in stream:
                    received = monotonic()
                    with self._condition:
                        if self._closed:
                            return
                        if received <= self._discard_before:
                            continue
                        self._latest = (received, message)
                        self._condition.notify()
            raise MapStreamUnavailable("empty_pose_stream")
        except Exception as exc:
            with self._condition:
                self._latest = None
                self._error = exc
                self._condition.notify()

    def read(self, timeout_s):
        deadline = monotonic() + timeout_s
        with self._condition:
            if self._closed:
                raise MapStreamUnavailable("pose_stream_closed")
            if self._worker is None:
                self._worker = Thread(target=self._receive, name="x1-map-pose", daemon=True)
                self._worker.start()
            while True:
                if self._closed:
                    raise MapStreamUnavailable("pose_stream_closed")
                if self._error is not None:
                    # Report the fault before a subsequent explicit retry can subscribe.
                    error, self._error = self._error, None
                    self._worker = None
                    raise error
                now = monotonic()
                if now >= deadline:
                    self._latest = None
                    raise TimeoutError("GetPoseStream")
                if self._latest is not None:
                    received, message = self._latest
                    self._latest = None
                    if now - received < timeout_s:
                        return message
                self._condition.wait(deadline - now)

    def discard(self):
        with self._condition:
            self._discard_before = monotonic()
            self._latest = None

    def stop(self):
        with self._condition:
            self._closed = True
            self._latest = None
            self._condition.notify_all()

    def join(self):
        if self._worker is not None:
            self._worker.join(timeout=1.)
            if self._worker.is_alive():
                raise RobotError("pose_stream_shutdown_timeout")


class SdkVelocityBase(VelocityBase):
    """gRPC chassis commands with the same console lease as X1SdkConnection."""

    console_drive = False
    pose_timeout_s = .20

    def __init__(self, request, check, *, chassis, sdk, clock=monotonic):
        super().__init__(request, check, clock=clock)
        self._chassis = chassis
        self._sdk = sdk
        self._previous = None

    def _read_message(self):
        with closing(self._chassis.get_pose_stream(timeout=self.pose_timeout_s)) as stream:
            try:
                return next(stream)
            except StopIteration as exc:
                raise MapStreamUnavailable("empty_pose_stream") from exc

    def _read(self):
        msg = self._read_message()
        p, q, stamp = msg.pose.position, msg.pose.orientation, msg.header.stamp
        return {"header": {"frame_id": msg.header.frame_id,
                           "stamp": {"sec": stamp.sec, "nanosec": stamp.nanosec}},
                "pose": {"position": {"x": p.x, "y": p.y},
                         "orientation": {k: getattr(q, k) for k in "xyzw"}}}

    def _mode(self, mode):
        param = self._sdk.ChassisControlModeParam(mode=mode)
        reply = self._chassis.set_control_mode(param, timeout=.20)
        if reply.is_success is not True or self._chassis.get_control_mode(timeout=.20).mode != mode:
            raise RobotError("chassis_mode_rejected")

    def verify_velocity_mode(self):
        """Recheck the existing lease and mode without re-enabling or acquiring either."""
        self._check()
        self._status()
        if not self._enabled or self._chassis.get_control_mode(timeout=.20).mode != self._sdk.ChassisControlMode.VELOCITY:
            raise RobotError("chassis_velocity_mode_lost")

    def _enable(self):
        # [VERIFY] Position planner must already be inactive before switching.
        self._previous = self._chassis.get_control_mode(timeout=.20).mode
        self._mode(self._sdk.ChassisControlMode.VELOCITY)

    def _send(self, v, w):
        msg = self._sdk.ChassisVelocity(vel_x=v, vel_y=0., vel_yaw=w)
        if self._chassis.set_velocity(msg, timeout=.20).is_success is not True:
            raise RobotError("velocity_rejected")

    def _disable(self):
        if self._previous is not None and self._previous != self._sdk.ChassisControlMode.VELOCITY:
            self._mode(self._previous)
        self._previous = None
