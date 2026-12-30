"""Run the standalone X1 route checks and recovery loop under a staged base grant."""

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic

from grab_and_move import ConfirmationFree, load_standard_route
from grab_and_move.console_feedback import (
    CarryMonitor,
    TelemetryUnavailable,
    holding_opening,
)
from grab_and_move.test import live_pivot, live_trip
from grab_and_move.test import live_round_trip as trip
from grab_and_move.test.pick_console import PickHTTP
from robot.errors import ConsoleReadError, RobotError
from robot.x1_route import X1Route

from .console import RuntimeConsoleAdapter
from .round_trip import Progress
from .vision import Vision


class _CarryConsole(live_trip.TripConsole):
    """Share contact history across SDK, route RPCs, lift pages and vision."""

    def __init__(self, server, held, carry):
        super().__init__(server)
        self.carry = carry
        if held is not None:
            if held.arm != carry.arm or not holding_opening(held.opening_rad, held.arm):
                raise RobotError("抓取记录的开度不满足持瓶条件")
            self.arm = held.arm
            self.baseline = held.opening_rad

    def _check_carry(self, status):
        self.carry.console(status)

    def _contact(self, value):
        self.carry.contact(value)


class _PoseConsole(_CarryConsole):
    """Use TripConsole's telemetry retries, with existing stage-scoped job submission."""

    def __init__(self, devices, server, held, carry):
        super().__init__(server, held, carry)
        self.jobs = RuntimeConsoleAdapter(devices)

    def _request_once(self, path, body, *, timeout_s):
        return self.jobs._call(path, body, timeout_s=timeout_s)

    def control(self):
        return self.jobs.control()

    def joints(self, side, target, speed):
        return self.jobs.joints(side, target, speed)

    def lift(self, height_m):
        return self.jobs.lift(height_m)

    def joint_home(self, side):
        return self.jobs.joint_home(side)


class _RouteConsole(_CarryConsole):
    """TripConsole uses a local ownership flag. Only X1SdkConnection sees the token."""

    def __init__(self, route, server, held, carry, progress, errors):
        super().__init__(server, held, carry)
        self.route = route
        self.progress = progress
        self.errors = errors
        self._token = True
        self._next_pulse = float("inf")

    def report(self, message):
        self.progress(message)

    def authorize_drive(self):
        self.route.authorize_drive()

    def _record_error(self, endpoint, started, error, timeout_s=None):
        record = {"endpoint": endpoint, "started_s": started,
                  "elapsed_ms": 1000*(monotonic()-started), "error": str(error)}
        if timeout_s is not None:
            record["timeout_ms"] = 1000*timeout_s
        if isinstance(error, ConsoleReadError):
            record.update(http_status=error.status, category=error.category)
        window = getattr(self.route.connection, "last_status_read", None)
        if window is not None:
            record.update(sdk_status_started_s=window[0], sdk_status_finished_s=window[1])
        self.errors.append(record)

    def _request_once(self, path, body, *, timeout_s):
        # TripConsole has already reserved time for braking and capped this request.
        started = monotonic()
        try:
            return self.route.request(path, body, timeout_s)
        except Exception as exc:
            endpoint = body.get("key", path) if path == "rpc" and body else path
            self._record_error(endpoint, started, exc, timeout_s)
            raise

    def check_load(self, execution):
        started = monotonic()
        try:
            super().check_load(execution)
        except TelemetryUnavailable as exc:
            # A successful arms response can still contain a stale grip sample.
            self._record_error("status?page=arms", started, exc)
            raise

    def release(self, timeout_s=5.):
        self.route.change(acquire=False, timeout_s=timeout_s)
        self._token = None
        if self.ready().get("owned") is not False:
            raise RobotError("控制权释放未确认")

    def claim(self, timeout_s=5.):
        status = self.ready()
        if (self._token or status.get("owned") is not False
                or (status.get("job") or {}).get("state") in ("pending", "running")):
            raise RobotError("控制台已被占用或有未完成任务")
        self.route.change(acquire=True, timeout_s=timeout_s)
        self._token = True
        self.ready()  # Require mine=True on a fresh snapshot before any command.

    @contextmanager
    def control(self, *, motion=True, lease_timeout_s=None):
        timeout = lease_timeout_s or (1. if motion else 5.)
        self.claim(timeout)
        try:
            yield
        finally:
            # live_compare stops and exits velocity mode before leaving this block.
            # Its fault path then independently checks the released console.
            self.release(timeout)


def _route_record(step, errors):
    keys = ("start", "ok", "feedback_errors", "recoveries", "map_interruptions",
            "read_interruptions", "precheck", "request_errors", "trial_error",
            "stopped", "released", "stop_error", "release_error", "recheck_error")
    record = {key: step[key] for key in keys if key in step}
    record.update(route=step["trial"], console_errors=errors, sample_count=len(step.get("samples", [])))
    return record


@dataclass(frozen=True)
class VisualTravel:
    server: str
    console_port: int
    vision: Vision
    carry: CarryMonitor
    progress: Progress
    route_log: Callable[[dict], None] | None = None

    @contextmanager
    def checks(self, devices, held=None, *, errors=None):
        if held is not None and held.session_id != devices.session_id:
            raise RobotError("wrong_bottle_session")
        # One reservation spans all retries. No arm jobs or phase changes during a handoff.
        with X1Route(devices).reserve(timeout_s=900.) as route:
            console = _RouteConsole(route, self.server, held, self.carry, self.progress,
                                    errors if errors is not None else [])
            console.stationary(for_drive=False)
            console.release()
            yield console
            console.claim()
            console.stationary(for_drive=False)

    def before_pick(self, devices):
        self.progress("抓瓶前检查四路相机、空爪、停稳和地图起点")
        with self.checks(devices) as console:
            http = PickHTTP(self.server, console_port=self.console_port)
            live_trip.check_pick(http, self.vision.directory)
            console.stationary(for_drive=False)
            trip.check_start(console, self.server, load_standard_route("to_tray_2").start,
                             auto_localize=True)

    def __call__(self, devices, held, route, progress):
        if (devices.phase, route) not in (("grasp", "to_tray_2"), ("reset", "return_home")):
            raise RobotError("wrong_route_stage")
        outbound = route == "to_tray_2"
        cal = self.vision._common()
        with self.checks(devices, held) as console:
            trip.check_pose(console, held=held.arm, height=cal["lift_m"] if outbound else None)
            if not outbound:
                progress("回程前检查地图起点")
                trip.check_start(console, self.server, load_standard_route(route).start,
                                 auto_localize=True)

        errors = []

        @contextmanager
        def route_session(action):
            with self.checks(devices, held, errors=errors) as console:
                yield console
                if action == "pour_pose":
                    warnings = live_pivot.precheck(
                        PickHTTP(self.server, console_port=self.console_port), cal, prepared=True,
                        side=held.arm, confirmation=ConfirmationFree(), carry=self.carry,
                    )
                    if not warnings <= self.vision.verified_warnings:
                        raise RobotError("未经核实的组件告警")

        labels = {"prepare": "prepare_move", "finish": "finish_move", "pour_pose": "prepare_pour_pose"}
        log = {"steps": []}
        try:
            trip.run(_PoseConsole(devices, self.server, held, self.carry), self.server, log,
                     steps=trip.OUTBOUND if outbound else trip.RETURN, held=held.arm, auto_localize=True,
                     route_session=route_session, carry=self.carry, verified_warnings=self.vision.verified_warnings,
                     progress=lambda action: progress(labels.get(action, action)))
        finally:
            # Serialize only after the route has left velocity mode, even on failure.
            if self.route_log:
                for step in log["steps"]:
                    if step["trial"] == route:
                        self.route_log(_route_record(step, errors))
