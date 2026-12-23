"""默认按地图标准路线用 SDK 闭环移动。显式传入旧目录时回放里程计轨迹。"""

from collections.abc import Callable
from math import radians
from pathlib import Path
from time import monotonic

from robot.errors import RobotError
from robot.feedback import RobotFeedback
from robot.interfaces import Robot, VelocityControl

from .pick import HeldBottle
from .route_execution import follow_stages
from .routes import BaseGoal, Route, angle, load_route, load_standard_route


def move_base(devices: Robot, goal: Route, *, held: HeldBottle | None = None,
              directory: Path | None = None, timeout_s: float = 180.,
              on_sample: Callable[[RobotFeedback], None] | None = None) -> None:
    """使用现有受监督会话。地图路线须已启动定位，SDK 失败时不切换通道。"""
    route = load_standard_route(goal) if directory is None else None
    points = load_route(goal, directory) if directory is not None else []
    session = devices.session_id
    if held is not None and held.session_id != session:
        raise RobotError("wrong_bottle_session")

    def validate(state: RobotFeedback) -> None:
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

    obs = devices.get_observation(required=(), timeout_s=1.)
    validate(obs.state)
    if obs.state.base.is_moving or obs.state.base.is_navigating:
        raise RobotError("base_not_stopped")
    if route is not None:
        base = devices.base
        if not isinstance(base, VelocityControl):
            raise RobotError("sdk_velocity_unavailable")
        ctx = devices.create_action_context(observation_id=obs.observation_id,
                                            capture_seq=obs.capture_seq, timeout_s=timeout_s)
        result = base.follow_velocity(
            context=ctx, validate=validate,
            follow=lambda transport, guard: follow_stages(transport, guard, lambda _: route.stages),
        )
        if result.request_id != ctx.request_id or result.status != "SUCCEEDED":
            raise RobotError(result.error.code if result.error else "route_failed")
        return

    start = BaseGoal(*obs.state.base.odometry)
    last_pose, last_change = points[0], monotonic()

    def arrived(state: RobotFeedback) -> bool:
        nonlocal last_pose, last_change
        validate(state)
        here = BaseGoal(*state.base.odometry).relative_to(start)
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
