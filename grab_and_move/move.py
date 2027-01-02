"""默认按地图标准路线用 SDK 闭环移动。显式传入旧目录时回放里程计轨迹。"""

from collections.abc import Callable
from math import radians
from pathlib import Path
from time import monotonic

from robot.errors import RobotError
from robot.feedback import RobotFeedback
from robot.interfaces import Robot, VelocityControl

from .console_feedback import CarryMonitor, holding_opening
from .pick import HeldBottle
from .route_execution import follow_stages
from .routes import BaseGoal, Route, angle, load_route, load_standard_route


def move_base(devices: Robot, goal: Route, *, held: HeldBottle | None = None,
              directory: Path | None = None, timeout_s: float = 180., carry: CarryMonitor | None = None,
              on_sample: Callable[[RobotFeedback], None] | None = None) -> None:
    """使用现有受监督会话。地图路线须已启动定位，SDK 失败时不切换通道。"""
    route = load_standard_route(goal, arm=held.arm if held else None) if directory is None else None
    points = load_route(goal, directory) if directory is not None else []
    session = devices.session_id
    if held is not None and held.session_id != session:
        raise RobotError("wrong_bottle_session")

    if carry is not None and (held is None or carry.arm != held.arm):
        raise RobotError("wrong_carry_arm")
    if held is not None:
        if not holding_opening(held.opening_rad, held.arm):
            raise RobotError("grip_changed")
        carry = carry or CarryMonitor(held.arm)

    def validate(state: RobotFeedback) -> None:
        base = state.base
        if on_sample is not None:
            on_sample(state)
        if (state.session_id != session or state.health != "OK" or base.odometry is None
                or None in base.route_motion):
            raise RobotError("unverified_base")
        if carry is not None:
            try:
                carry.feedback(state)
            except RobotError as exc:
                raise RobotError(f"grip_changed: {exc}") from exc
        elif any(grip.contact == "CANDIDATE" for grip in state.grippers.values()):
            raise RobotError("unexpected_gripper_contact")

    obs = devices.get_observation(required=(), timeout_s=1.)
    validate(obs.state)
    if any(obs.state.base.route_motion):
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
                and state.base.route_motion == (False, False))

    ctx = devices.create_action_context(observation_id=obs.observation_id,
                                        capture_seq=obs.capture_seq, timeout_s=timeout_s)
    path = tuple((p.x_m, p.y_m, p.yaw_rad) for p in points)
    result = devices.base.follow_route(path, context=ctx, arrived=arrived)
    if result.request_id != ctx.request_id or result.status != "SUCCEEDED":
        raise RobotError(result.error.code if result.error else "route_failed")
    if not arrived(devices.get_state(timeout_s=1.)):
        raise RobotError("route_goal_unconfirmed")
