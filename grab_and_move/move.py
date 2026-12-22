"""用操控台示教的两条独立轨迹移动底盘。"""

from collections.abc import Callable
from math import radians
from pathlib import Path
from time import monotonic

from robot.errors import RobotError
from robot.feedback import RobotFeedback
from robot.interfaces import Robot

from .pick import HeldBottle
from .routes import ODOMETRY_DIR, BaseGoal, Route, angle, load_route


def move_base(devices: Robot, goal: Route, *, held: HeldBottle | None = None,
              directory: Path = ODOMETRY_DIR, timeout_s: float = 180.,
              on_sample: Callable[[RobotFeedback], None] | None = None) -> None:
    """以当前位姿为起点，回放 to_tray_2 或 return_home，并核实到位与停稳。"""
    points = load_route(goal, directory)
    session = devices.session_id
    if held is not None and held.session_id != session:
        raise RobotError("wrong_bottle_session")

    def pose(state: RobotFeedback) -> BaseGoal:
        base = state.base
        if on_sample is not None:
            on_sample(state)
        if (state.session_id != session or state.health != "OK" or base.odometry is None
                or base.is_moving is None or base.is_navigating is None):
            raise RobotError("unverified_base")
        if held is not None:
            grip = state.grippers[held.arm]
            if grip.contact != "CANDIDATE" or abs(grip.opening_rad - held.opening_rad) > 0.04:
                raise RobotError("grip_changed")
        elif any(grip.contact == "CANDIDATE" for grip in state.grippers.values()):
            raise RobotError("unexpected_gripper_contact")
        return BaseGoal(*base.odometry)

    obs = devices.get_observation(required=(), timeout_s=1.)
    start = pose(obs.state)
    if obs.state.base.is_moving or obs.state.base.is_navigating:
        raise RobotError("base_not_stopped")
    last_pose, last_change = points[0], monotonic()

    def arrived(state: RobotFeedback) -> bool:
        nonlocal last_pose, last_change
        here = pose(state).relative_to(start)
        if min(here.distance(p) for p in points) > 0.12:
            raise RobotError("route_deviation")
        if here.distance(last_pose) > 0.01 or abs(angle(here.yaw_rad - last_pose.yaw_rad)) > radians(1):
            last_pose, last_change = here, monotonic()
        elif monotonic() - last_change > 10:
            raise RobotError("route_stalled")
        return (here.distance(points[-1]) <= 0.03
                and abs(angle(here.yaw_rad - points[-1].yaw_rad)) <= radians(3)
                and not state.base.is_moving and not state.base.is_navigating)

    ctx = devices.create_action_context(observation_id=obs.observation_id,
                                        capture_seq=obs.capture_seq, timeout_s=timeout_s)
    path = tuple((p.x_m, p.y_m, p.yaw_rad) for p in points)
    result = devices.base.follow_route(path, context=ctx, arrived=arrived)
    if result.request_id != ctx.request_id or result.status != "SUCCEEDED":
        raise RobotError(result.error.code if result.error else "route_failed")
    if not arrived(devices.get_state(timeout_s=1.)):
        raise RobotError("route_goal_unconfirmed")
