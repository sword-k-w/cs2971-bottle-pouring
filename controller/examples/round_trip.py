"""Endpoint rehearsal using the team's routes, slot mapping and volume policy."""

from collections.abc import Callable
from functools import partial
from time import sleep

from grab_and_move import HeldBottle, Route, load_standard_route
from grab_and_move.pick_gpt import POSITION_SIDES, BottleDetection
from grab_and_move.place import original_target
from pouring.arm_executor import ArmRobotPourExecutor
from pouring.controller import PourProfile
from pouring.integration import AdaptivePourConfig, VolumeAngleSearchConfig
from pouring.source_level import FixedStartAnglePlanner
from robot.interfaces import ArmRobot, Robot
from robot.mock import MockRobot

from ..adapters.approach import volume_pour
from ..adapters.round_trip import RoundTrip
from ..adapters.runtime_session import RuntimeSession
from ..adapters.stage import StageSession
from ..interfaces import HoldReport, VolumeReader
from ..state_machine import Operator, TaskController, TaskLog
from ..types import Color, PourReady, Scenario, Task
from .module_fixtures import HeldBottle as MockHold
from .module_fixtures import action
from .trajectory_executor import MockHoldMonitor


def samples(task: Task) -> list[dict[str, object]]:
    """Empty baseline, probe, settled reread, then one formal pulse if needed."""
    first = {"status": "ok", "volume_ml": 5.0}
    records: list[dict[str, object]] = [{"status": "below_range"}, first, first]
    if task.target_ml > 5:
        records.append({"status": "ok", "volume_ml": task.target_ml})
    return records


def _pick(devices: Robot, color: Color, *, slot: str) -> HeldBottle:
    if devices.mode != "mock":
        raise ValueError("mock_only")
    ctx = action(devices)
    detection = BottleDetection(ctx.capture_seq, color, POSITION_SIDES[slot], (1, 1), None, (1, 1), slot)
    grip = devices.gripper.close(detection.side, context=ctx)
    if grip.status != "SUCCEEDED" or not grip.state or grip.state.contact != "CANDIDATE":
        raise ValueError("mock_pick_failed")
    return HeldBottle(devices.session_id, color, detection.side, None, grip.state.opening_rad, detection)


def _transport(devices: Robot, held: HeldBottle, route: Route, progress: Callable[[str], None]) -> None:
    if devices.mode != "mock":
        raise ValueError("mock_only")
    path = load_standard_route(route, arm=held.arm)
    goals = [stage.goal.relative_to(path.start) for stage in path.stages]
    progress(f"{route} map={path.map_name} stages={len(goals)}")
    result = devices.base.follow_route(
        tuple((goal.x_m, goal.y_m, goal.yaw_rad) for goal in goals), context=action(devices),
        arrived=lambda state: state.grippers[held.arm].contact == "CANDIDATE" and state.strictly_stationary,
    )
    if result.status != "SUCCEEDED":
        raise ValueError("mock_route_failed")


def _observe(devices: Robot, held: HeldBottle) -> HoldReport:
    return MockHold(devices, held.arm).grasp_and_transfer(held.color, StageSession(devices))


def _place(devices: Robot, held: HeldBottle) -> None:
    if devices.mode != "mock":
        raise ValueError("mock_only")
    original_target(held)
    result = devices.gripper.open(held.arm, 0.8, context=action(devices))
    if result.status != "SUCCEEDED" or not result.state or result.state.contact != "NONE":
        raise ValueError("mock_place_failed")


def _prepare(devices: ArmRobot, ready: PourReady) -> ArmRobotPourExecutor:
    if devices.mode != "mock":
        raise ValueError("mock_only")
    # Zero pre-tilt fixture. The simulated arm already returns upright per pulse.
    return ArmRobotPourExecutor(devices, ready)


def build_round_trip(slot: str, reader: VolumeReader, *, log: TaskLog, scenario: Scenario,
                     operator: Operator | None, runtime: MockRobot | None = None,
                     sleep_fn: Callable[[float], None] = sleep) -> TaskController:
    if slot not in POSITION_SIDES:
        raise ValueError("unknown_mock_slot")
    transfer = RoundTrip(partial(_pick, slot=slot), _observe, _place, log.progress, _transport).transfer()
    pour = volume_pour(
        AdaptivePourConfig(retry_read_errors=False), log.progress, prepare=_prepare,
        planner=FixedStartAnglePlanner(), probe=PourProfile(20, .2, 3),
        search=VolumeAngleSearchConfig(empty_baseline_zero=True), sleep_fn=sleep_fn,
    )
    return TaskController(
        robot=RuntimeSession(runtime or MockRobot()), grasp_factory=transfer.grasp_factory,
        executor_factory=ArmRobotPourExecutor, hold_factory=MockHoldMonitor,
        reset_factory=transfer.reset_factory, pour=pour, reader=reader, log=log,
        scenario=scenario, operator=operator,
    )
