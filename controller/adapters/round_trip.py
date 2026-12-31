"""Compose the two tray trips using only the current stage's device grant."""

from collections.abc import Callable
from dataclasses import dataclass

from grab_and_move import (
    HeldBottle,
    Route,
    finish_move,
    move_base,
    prepare_move,
    prepare_pour_pose,
)
from grab_and_move.console_feedback import CarryMonitor, holding_opening
from robot.errors import RobotError
from robot.interfaces import Robot

from ..interfaces import GraspFailure, HoldReport, RobotSession
from ..types import Color, PourReady, ResetResult
from ..validation import validate_binding, validate_grasp_session
from .bottle_transfer import BottleTransfer, validate_pick
from .console import RuntimeConsoleAdapter
from .stage import StageSession

Progress = Callable[[str], None]
Travel = Callable[[Robot, HeldBottle, Route, Progress], None]


def travel(devices: Robot, held: HeldBottle, route: Route, progress: Progress, *,
           carry: CarryMonitor | None = None) -> None:
    """Reuse the X1 lease. Every call must finish before the next step starts."""
    if not holding_opening(held.opening_rad, held.arm):
        raise RobotError("抓取记录的开度不满足持瓶条件")
    carry = carry or CarryMonitor(held.arm, progress)
    console = RuntimeConsoleAdapter(devices)
    progress("prepare_move")
    prepare_move(console, held, carry=carry)
    progress(route)
    move_base(devices, route, held=held, carry=carry)
    progress("finish_move")
    finish_move(console, held, carry=carry)
    if route == "to_tray_2":
        progress("prepare_pour_pose")
        prepare_pour_pose(console, held, wait_for_success=True, carry=carry)


@dataclass(frozen=True)
class RoundTrip:
    """Site callbacks must use their supplied view and raise on failed motion."""

    pick: Callable[[Robot, Color], HeldBottle]
    observe_hold: Callable[[Robot, HeldBottle], HoldReport | GraspFailure]
    place: Callable[[Robot, HeldBottle], None]
    progress: Progress
    transport: Travel = travel
    before_pick: Callable[[Robot], None] = lambda devices: None
    resume_held: Callable[[str], HeldBottle] | None = None

    def __post_init__(self) -> None:
        for name, step in vars(self).items():
            if name == "resume_held" and step is None:
                continue
            if not callable(step):
                raise TypeError(f"Missing round trip step: {name}")

    def transfer(self) -> BottleTransfer:
        return BottleTransfer(
            lambda devices: _Outbound(self, devices),
            lambda devices, ready, held: _Return(self, devices, ready, held),
        )


@dataclass
class _Outbound:
    trip: RoundTrip
    devices: Robot
    held: HeldBottle | None = None

    def grasp_and_transfer(self, color: Color, robot: RobotSession) -> HoldReport | GraspFailure:
        if self.trip.resume_held:
            self.trip.progress("续跑原持瓶任务，跳过抓瓶和移动准备")
            held = self.trip.resume_held(self.devices.session_id)
        else:
            self.trip.before_pick(self.devices)
            self.trip.progress(f"pick color={color}")
            held = self.trip.pick(self.devices, color)
        validate_grasp_session(robot, self.devices.session_id)
        position = validate_pick(held, robot.session_id, color)
        self.held = held
        self.trip.progress(f"picked position={position}")
        self.trip.transport(self.devices, held, "to_tray_2", self.trip.progress)
        validate_grasp_session(robot, held.session_id)
        before = robot.observation_id
        self.trip.progress("observe_hold")
        report = self.trip.observe_hold(self.devices, held)
        if "error" not in report and robot.observation_id == before:
            raise ValueError("stale_observation")
        return report


@dataclass(frozen=True)
class _Return:
    trip: RoundTrip
    devices: Robot
    ready: PourReady
    held: HeldBottle

    def run(self, robot: RobotSession) -> ResetResult:
        validate_binding(robot, self.ready, "reset")
        position = validate_pick(self.held, robot.session_id, self.ready.bottle.color)
        self.trip.transport(self.devices, self.held, "return_home", self.trip.progress)
        validate_binding(StageSession(self.devices), self.ready, "reset")
        self.trip.progress(f"place position={position}")
        self.trip.place(self.devices, self.held)
        return ResetResult(True)
