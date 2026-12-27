"""Run the standalone X1 route checks and recovery loop under a staged base grant."""

from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic

from grab_and_move import ConfirmationFree, finish_move, load_standard_route, prepare_move, prepare_pour_pose
from grab_and_move.console_feedback import CarryMonitor, holding_opening
from grab_and_move.test import live_compare, live_pivot, live_round_trip as trip, live_trip
from grab_and_move.test.pick_console import PickHTTP
from robot.errors import RobotError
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

    def __init__(self, route, server, held, carry, progress):
        super().__init__(server, held, carry)
        self.route = route
        self.progress = progress
        self._token = True
        self._next_pulse = float("inf")

    def report(self, message):
        self.progress(message)

    def authorize_drive(self):
        self.route.authorize_drive()

    def _request_once(self, path, body, *, timeout_s):
        return self.route.request(path, body, timeout_s)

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


@dataclass(frozen=True)
class VisualTravel:
    server: str
    console_port: int
    vision: Vision
    carry: CarryMonitor
    progress: Progress

    @contextmanager
    def checks(self, devices, held=None):
        if held is not None and held.session_id != devices.session_id:
            raise RobotError("wrong_bottle_session")
        # One reservation spans all retries. No arm jobs or phase changes during a handoff.
        with X1Route(devices).reserve(timeout_s=900.) as route:
            console = _RouteConsole(route, self.server, held, self.carry, self.progress)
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

        jobs = _PoseConsole(devices, self.server, held, self.carry)
        progress("prepare_move")
        prepare_move(jobs, held, carry=self.carry)
        with self.checks(devices, held) as console:
            trip.check_pose(console, held=held.arm, height=.50, targets=trip.HOME_DEG)
            progress(route)
            step = dict(trial=route, start=monotonic(), samples=[], stages=[], backend="sdk",
                        server=self.server)
            live_compare.execute(console, self.server, step, auto_localize=True)
            if not step.get("stopped") or not step.get("released"):
                raise RobotError("未确认底盘停稳与控制权释放")
            trip.check_pose(console, held=held.arm, height=.50)

        progress("finish_move")
        finish_move(jobs, held, carry=self.carry)
        with self.checks(devices, held) as console:
            trip.check_pose(console, held=held.arm, height=.40)
        if outbound:
            progress("prepare_pour_pose")
            prepare_pour_pose(jobs, held, wait_for_success=True, carry=self.carry)
            with self.checks(devices, held) as console:
                trip.check_pose(console, held=held.arm, height=.40, targets=trip.pour_targets(held),
                                verified_warnings=self.vision.verified_warnings)
                warnings = live_pivot.precheck(PickHTTP(self.server, console_port=self.console_port),
                                               cal, prepared=True, side=held.arm, confirmation=ConfirmationFree(),
                                               carry=self.carry)
                if not warnings <= self.vision.verified_warnings:
                    raise RobotError("未经核实的组件告警")
